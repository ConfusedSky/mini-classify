# API surface sketch — search backend over the collection

Status: **proposal**, calls and parameters only — no server, no route, no
handler. One part has since been built: the query path this document said the
REPL and the server must share is `src/query.py` (2026-08-19), described under
**where the code goes**. Everything above that section is still a sketch.

The consumer is **`model-browser`** (`~/Documents/model-browser`) — and
specifically its Bun/Hono server on 127.0.0.1:3177, not the browser tab. This
is a loopback service call between two servers: the Hono side already walks the
library, reads zips, and renders its own three.js thumbnails, so it needs
neither listings nor images from here. It needs two things this side has and it
does not: **which models match a phrase**, and **how to orient one**.

It already has *name* search — the `file-search` capability's deep search,
rooted at a directory, returning root-relative names with a cap and a
truncation flag. Semantic search is a sibling of that, not a replacement, and
the shapes below deliberately echo it so results can render through the same
path.

Both sides address the same library: this cache is anchored at
`/run/media/masa/STLLibrary/DM Stash` (`collection_root` in `run-params.json`),
which is the tree model-browser browses. See **path space** for where the two
addressing schemes stop agreeing.

Scoring semantics are the REPL's, unchanged: templated-vs-raw text, view
pooling, robust-z, the z < 2.0 weak-query rule.

The server is one long-lived process because that is the whole point: the
embedding matrix and SigLIP load once and stay warm.

## Process parameters (startup, not per call)

The cache-identity block is `cachedir.add_cache_args` verbatim — the server
reads a cache and must agree with the classifier on what it is, same as every
other tool, and defaults come from the last run's `run-params.json`.

| param | default | note |
|---|---|---|
| `input` | last classify run | STL directory; the search scope's root |
| `--cache-dir` | `embed-cache` | |
| `--views` / `--elevations` / `--render-size` | 4 / 20 / 512 | cache identity |
| `--model` | `DEFAULT_MODEL` | cache identity |
| `--compile` / `--up-axis` | off / auto | cache identity |
| `--rescan` | off | re-walk instead of the cached file list |
| `--no-volume` | off | index from pose-cache.json instead of from the volume |
| `--pool` | `softmax` | default only; every call may override |
| `--host` / `--port` | `127.0.0.1` / `8077` | loopback: the caller is a local service, not a page |

**`--no-volume` is the one parameter that changes what an answer means.** A
file identity is `rel|mtime|size`, so pose-cache.json enumerates the collection
and every embedding key is rebuilt from it with no filesystem access at all:
the server indexes from the cache's own records and never looks at the STL
library. It exists for shipping the server where the full-resolution library
does not go. It is **opt-in and never a fallback** — without it an unmounted
volume is refused, deliberately, rather than degraded into an index nobody
asked for (`collection.VolumeUnavailable`). Two things read differently under
it, both below: a scope that matches nothing is a **404** rather than an
`unindexed` 200 (§scope), and `POST /reload {"rescan": true}` is a **400**
(§`POST /reload`). `GET /status`'s `volume` is what tells the two modes apart —
`required: false, present: null`, meaning nobody looked, as against the
`present: false` of a server whose drive is gone.

`input` still scopes it: pose-cache.json enumerates the whole collection, and
the load keeps only the entries under the input's root-relative prefix, so a
server started on a subdirectory serves that subdirectory under either mode.
And it is **refused** against a cache built with a forced `--up-axis`: that
run's embeddings are keyed from the flag and it writes no pose entries, so
there is nothing to enumerate them from and a mixed cache would serve a
silently smaller index. Start without `--no-volume` there, or with the
`--up-axis` the cache was built under.

**The index is a snapshot, and one thing about it cannot be checked.** Nothing
prunes pose-cache.json, so it outlives the files it describes. A file
re-exported since its last classify run leaves two identities behind, and the
loader keeps the newest — one row per path. That is what a walk would have
stat'd whenever the file on disk is its latest export, which is the ordinary
case; it is not the walk's rule. Restore a file to an older export (old bytes
and old mtime both back, as a backup restore gives) and the two diverge: the
walk serves what is on disk, the manifest serves the newest identity it has,
and only a walk can know which is current. A file **deleted or renamed** cannot
be caught at all: its orphaned identity names a path that exists nowhere, and
with no disk to ask, that model stays in the index and answers queries as if it
were there. The scale is
measurable — docs/cache-rebuild.md counted 3540 pose entries against 3396
loaded models on embed-cache2 — and this is the cost the flag buys its
availability with; a normal load is what trims those rows, because only a walk
knows the file is gone. Hits already carry that caveat for their own reason
(§`hit`: two caches of one tree drift, and callers drop or grey a hit whose
file has moved), so a consumer that honours it is already correct here.

## Stack

**FastAPI + uvicorn**, decided for request validation and the OpenAPI document:
the caller is a TypeScript workspace that keeps its shared types by hand, and a
generated client is worth more than the smaller dependency Flask would have
been. Every parameter table below is a pydantic model — the tables are the
schema, not a description of one.

Two rules that follow, both load-bearing:

- **Handlers are `def`, never `async def`.** The work here is a blocking GPU
  forward plus a numpy matmul. In an `async def` handler that stalls the whole
  event loop; as a plain `def`, Starlette runs it in its threadpool, which is
  correct. This is the one foot-gun the framework choice brings and it points
  straight at this workload.
- **One worker**, no `--reload`. The matrix and SigLIP load once; a second
  worker would double the VRAM for nothing.

Neither is installed here yet (`fastapi`, `uvicorn`, and pydantic come with
it). The import-rule table in `docs/actor-refactor/interfaces.md` gets a row
for the server module: it may import torch, and nothing in `src/` may import
it back.

## Calls

### `GET /status`

No params. Cache identity (the block above), model, device, `n_models`,
`n_views`, `dim`, cache version, `missing` (walked but not in the cache),
loaded-at timestamp, **`text_budget`** — and **`collection_root`**, which the Hono server needs
to decide whether a path the user is browsing is even addressable here before
it offers a semantic-search affordance over it.

**`model` is the name the last classify run used, and may carry a view recipe**
(`google/siglip2-so400m-patch16-512+p16-384-h1`). The part before the `+` is
the checkpoint that embeds the query. The index may hold vectors written under
either name; they share one space, so it says nothing about any single hit.
Compare it as an opaque string.

**`ready` (bool) is required, and the server must answer before it is true.**
SigLIP takes real seconds to load. If the process binds the port only after
the model is resident, a probe cannot tell warming from not-running, and the
consumer's semantic affordance flickers off and on across every restart. So:
bind first, warm in the background, answer `/status` throughout with
`ready: false`, and reject `/query`, `/similar`, `/poses` and `/under` with
**503** until it flips.
A caller that sees a reply at all knows the server exists.

Bind-before-warm is load-bearing rather than polite: it is what makes warming
*observable* instead of inferred from a connection refusal, and model-browser's
`semantic-search` change depends on it — a 503 racing its probe folds back into
the warming state there rather than surfacing as a failure.

**`elapsed` (seconds since process start) rides alongside it, and is
deliberately not an ETA.** Asked whether it wanted a time-remaining estimate,
the consumer said no: an estimate would be shown to a person as a fact, and
this side cannot honestly produce one. What elapsed buys is a re-probe policy —
it separates *warming* from *wedged*, so a bounded backoff can keep checking a
load that started four seconds ago and stop re-probing (and read differently in
the UI) one that has plainly gone wrong. Neither side has to pretend to know
how long is left.

**`text_budget` (int, `null` while warming) is the bound a consumer should
apply to its own search box**, in tokens — see §`POST /query`. It is here
rather than only in the refusal body because a caller that can read the number
can stop a query that cannot be answered before it is sent; one that cannot
only learns the limit by tripping it. `null` while no seam has
reported one — normally that means still warming, since the number is read off
the model and this server will not guess it.

**`collection_root` comparison is the caller's, and prefix equality is a
trap.** model-browser has no configured root — `/api/dir` takes any absolute
path — so gating on this field is the only scoping that exists on that side.
The library is on removable media, and mount points move
(`/run/media/masa/STLLibrary` vs `…STLLibrary1`) for the same tree, so a string
prefix silently stops matching after a remount. Compare resolved real paths at
minimum; volume identity would be better.

### `POST /query`

| field | type | default | note |
|---|---|---|---|
| `text` | string | required | at most `text_budget` **tokens** (54 today); longer is a **422** |
| `path` | string | whole collection | directory or file prefix to search within — see **scope** |
| `raw` | bool | `false` | verbatim text instead of the miniature templates (`:raw`) |
| `pool` | `mean\|max\|softmax` | server default | `:pool` |
| `top` | int | — | at most this many, of whatever `min_score` let through |
| `min_score` | float | — | every model at or above (`:min`) |
| `cap` | int | 500 | hard ceiling on returned hits, whatever the bounds; at most **10000** |

**`text` is bounded in tokens, not characters, because the model is.**
SigLIP2's text tower is 64 positions wide, and going past it raises rather than
degrades. `/query` refuses an over-budget text with a **422** naming both
numbers — `query is 61 tokens; this model embeds 54 (see /status text_budget)`
— so a caller can tell *too long* from *gone*, and can bound the right unit.

The budget is **54** for both serving checkpoints: the tower's 64 positions,
minus the 9 the longest miniature template costs around a text ("a 3D render of
a {} miniature"), minus one held back for the tokenizer's own seam — a leading
space can be absorbed by the template's whitespace piece and split the word
behind it, so a text can wrap a token wider than it measures alone. One number
covers `raw` and templated alike; a raw query simply keeps ten tokens of
headroom it could have spent. It is computed from the loaded model, not written
down in the code, and **published as `text_budget` on `/status`** — read it
there rather than hardcoding 54, which is this checkpoint's number and not a
property of the surface. It is `null` until a loaded model reports one.

Characters are not a proxy: 100 CJK characters are 101 tokens, 60 emoji are 61,
500 characters of ASCII words are 97. A consumer bounding its own input at 500
*characters* therefore still sent queries this could not embed — a 100-character
CJK query is a fifth of that bound and nearly twice this budget — which is how
the limit was found (issue #5). The ratio is not even stable within one script:
`"龍"` ×100 is 101 tokens where 100 characters of spaced CJK prose are 57, so
only the tokenizer can answer and `embedder.count_tokens` is what asks it.
`text` also carries a coarse **4000-character**
ceiling, refused by the schema — a guard on the size of the body, not a
statement about the model; ordinary text always trips the token bound first.

**The two bounds compose, and absent means not in force.** `min_score` filters,
then `top` caps what survived: *the best N of everything at least this similar*.
Either alone is that sentence with the other half missing — a floor with no
count returns the whole floor set, a count with no floor returns the best N of
everything, and neither returns everything the `cap` will carry.

`top` therefore has **no default**, which is a change from the ten rows it used
to impose on a request that omitted it (2026-08-27, with the composition: the
old default was safe only while `min_score` *replaced* it, and a floor-only
caller — every one of them omits the count — would otherwise have had its floor
set silently cut to ten). A client that wants ten asks for ten; a bare
`{"text": …}` is bounded by the `cap` alone.

Returns `{scope, weak, best_z, truncated, matched, results: [hit]}`. `truncated`
is the `cap` biting and nothing else — the same flag deep name search returns,
so the UI's existing "there are more" affordance works unchanged. The cap
applies to `top` as well as to a `min_score` floor: it is a ceiling on what the
server will serialise, not a companion to one field, and a caller that sets
`top` above it gets `truncated: true` rather than a quietly larger response.
Note that a caller clamping its own count at the cap can no longer see the bit
fire at all — `top ≤ cap` makes the comparison false by construction — which is
why the count's own cut is reported separately: `matched` is how many models
cleared the floor **before** `top` cut them, so a client showing 60 of 875 has
somewhere to read the 875. Without a floor it is everything scored. It is
additive: a client that does not know the field is unaffected, and one that
does must tolerate its absence from an older index. `weak` is the z < 2.0 rule;
results are still returned — the REPL suppresses them, but the UI can show
them greyed and let a person judge, which is what the z number is for. z is
computed over the **scoped** subset, so a query inside one kit is judged
against that kit.

### `POST /similar`

Nearest neighbours in embedding space — "more like this one".

| field | type | default | note |
|---|---|---|---|
| `path` | string | required | the query model (absolute, or relative to the collection root) |
| `scope` | string | whole collection | restrict the neighbours, same rules as `/query`'s `path` |
| `k` | int | 10 | |
| `pool` | `mean\|max\|softmax` | server default | pooling across the two view stacks |

Returns `{scope, results: [hit]}`, the query model itself excluded. 404 when
`path` is not in the cache — a different answer from a scope with nothing
indexed, see below.

`pool` applies **twice**, because both sides are view stacks: the query
model's per-view embeddings are used as the text matrix, so `score` pools over
each candidate's views, and a second `pool_sims` over the query model's views
reduces what is left (implementation.md §Open decisions, decided).

Hits carry `z`, but there is **no `weak` flag**, and that is a measurement
rather than a definition: over 200 random query models from `embed-cache2`,
the best neighbour's robust z never once fell below the 2.0 cutoff (min 2.0,
median 3.3). Model-to-model cosines run 0.85–0.99 where text-query cosines run
around 0.1, so the threshold `/query` uses was fitted to a different
distribution entirely. A flag that is always `false` invites a consumer to
branch on something that cannot happen.

### `POST /poses`

The orientation half of what this surface exists for, without the search that
normally carries it. Every `hit` has a `pose` on it, so a consumer that
*searched* knows how to stand a model up — and a consumer that merely listed a
directory knew nothing, which is the gap this call closes.

| field | type | default | note |
|---|---|---|---|
| `paths` | string[] | required | real paths, absolute or root-relative; at most **1024** per request |

Returns `{"poses": {"<path>": pose | null, …}}`. **Every *distinct* requested
path is a key, echoed exactly as it was sent**, so the caller joins on the
string it already holds rather than on one this side normalised; `pose` is the
shared shape below, the same block `hit.pose` carries for the same model. A
path repeated within one batch collapses to a single entry — a JSON object
cannot carry the same key twice — so the response has one key per distinct
path, not one per element of `paths`. Two spellings of one model are two
distinct keys and are echoed as two.

**`null` is an answer here, not an error, and that is the one departure from
`/query`'s `path`.** There an unindexed or unaddressable path is a 404/400/422
because it *is* the request; here it is one member of a batch, and the
caller's library legitimately holds files no classify run has walked — a
`.3mf`, a model added yesterday, a zip entry (§scope, §path space). One of
those must not cost the other 1023 their answer, so everything this index does
not hold reads as `null` under its own key. The bound is the only refusal, and
it is **422**, pydantic's own, the same answer a malformed path already gets.
1024 is a directory listing's worth of models with room to spare; it is what
keeps the response dict bounded by the request rather than by the collection.

**No GPU and no lock.** This is a dict lookup per path against the pose cache
loaded at startup (`collection.row_of`, then the `pose_of` a hit already
calls) — no text forward, no matmul, nothing that touches the 4060. So none of
§Deliberately not decided here's GPU-lock deliberation reaches this route, and
a listing's batch can never queue behind a query.

It does share the readiness gate: **503 while warming**, in the same
`{ready, elapsed, failure}` envelope `/query` and `/similar` use. The poses
are resident before SigLIP is and this could answer sooner; it deliberately
does not, because one warming state a consumer polls and branches on once is
worth more than the seconds.

**Paths are matched as the index recorded them**, lexically. That is a
decision, not a shortcut: a realpath per path would be ~1024 × depth `lstat`s
on a volume that may be an HDD, and request cost here is independent of the
storage by construction (§scope). What always matches is the absolute `path` a
hit carries and its `rel_path`; an absolute path is also matched under
`collection_root` as recorded and as resolved, which differ when the library
is reached through a symlinked mount. A path reached through some third alias
is not this index's path, and `/status`'s `collection_root` is where the
caller checks that the two sides mean one tree.

### `POST /under`

The models this index holds under a directory, each with its pose — a folder's
contact sheet, answered without walking anything.

`/poses` closes the gap for a consumer that already knows *which* files it
wants. This closes the one before that: knowing which files there are. The
caller's own walk is what fails, and specifically it fails on this library's
shape — a peek's 64-entry budget is spent inside a first-sorted
`(Presupported)` subtree while the posed kits sit one subdirectory later, so a
folder that is fully indexed here comes back as an empty sheet there. The last
classify run already walked every file under every prefix and this side kept
the list, so the answer is a scan of the store.

| field | type | default | note |
|---|---|---|---|
| `path` | string | required | directory (or file) — absolute or root-relative, any spelling `resolve` accepts |
| `limit` | int | **required** | at most this many models, off the front of the sorted listing |

Returns `{status, models, matched, truncated, n_scanned, covers}`:

```jsonc
{
  "status": "ok",             // ok | unindexed
  "models": [
    {"path": "/run/media/masa/STLLibrary/DM Stash/Kits/Baal/Baal_Axe.stl",
     "pose": { ... }}         // the `pose` shape below; null when unresolved
  ],
  "matched": 210,             // models in scope, BEFORE the limit cut
  "truncated": true,          // matched > limit
  "n_scanned": 232,           // §scope's, same name and meaning
  "covers": ["stl"]           // §scope's, same name and meaning
}
```

**`limit` is required, which no other bound on this surface is.** `/query`'s
`top` has no default precisely so that absent can mean *not in force*; here
absent would mean a response bounded by the collection rather than by the
request, and a listing caller always knows how many tiles it is about to draw.
It is validated the way the other ints are — `< 1` is pydantic's own **422**,
and the ceiling is the one `/query`'s `cap` is bounded by, which is a
statement about what this server will serialise and not a second opinion about
how many models a folder may hold — one number, declared once as
`api.RESPONSE_CAP` rather than as a literal per route. `matched` counts the
scope **before** the cut, the same job it does on `/query`: a client showing
64 of 210 has somewhere to read the 210.
`truncated` is `matched > limit` and nothing else.

**Order is by root-relative path, component-wise**, and it is part of the
contract because the limit cuts a *prefix* of it: two requests for the same
folder must return the same 64 models, and they must be the 64 a person would
expect to see first. Row order would not do — `load_file_list` replays the
walk cache verbatim, so it is whatever that file was written holding, and the
walk's own `sorted()` is over `Path` objects, whose comparison was over whole
strings before Python 3.12 and over components since (the two disagree on
exactly `Kits/A-B` vs `Kits/A`, where `-` sorts under `/`). So the rows are
re-sorted on their path tuples (`Collection.in_rel_order`) rather than
inheriting an order that is an artifact of the interpreter and of a cache
file.

**`resolve()` is the scoper, and that is the design decision here.** It is the
same machinery `/query`'s `path` filter uses, which buys three things at once
rather than one:

* **Symlink spellings land on the same rows.** The library is on removable
  media that remounts under a different name for the same tree, and `resolve`
  compares realpaths (§scope, and the cross-spelling load `_parts` heals). A
  listing route that matched strings would answer `unindexed` for a folder
  full of indexed models after a remount, which is the failure mode this
  whole surface has already paid for twice.
* **The rejections are already three answers.** A zip virtual path is
  **422**, a path outside `collection_root` is **400**, nothing on disk is
  **404** — the same codes `/query` returns for the same three, because they
  are the same three facts and a consumer branching on them must not need a
  per-route table.
* **`unindexed` comes from the same place it does everywhere else.** A real
  directory no classify run has covered is a **200** with
  `{"status": "unindexed", "models": [], "matched": 0, "truncated": false}`,
  not a 404 and not an empty `ok`. That distinction is the reason the scope
  block exists at all (§scope): "nothing here is classified yet" and "here is
  the folder, it is empty" are different things to show a person. `status` is
  two-valued rather than the scope block's three — `partial` reads as `ok`,
  because a listing that returns 41 of the 55 files in a folder has still
  answered, and `n_scanned` beside `matched` is what lets a client that wants
  the coverage number derive it here rather than asking `/query`.

**`n_scanned` and `covers` ride along, §scope's own fields under §scope's own
names**, because a two-valued `status` on its own re-creates the ambiguity
that block was invented to remove — and re-creates it for *this* consumer,
which lists `.3mf` and `.obj` beside `.stl`. **They are not two spellings of
one fact, and conflating them is the mistake to avoid: `n_scanned` is what
differs** — `0` for a folder of `.3mf` ("nothing here is searchable at all")
against `>0` for an unclassified folder of STLs ("nothing here *yet*"), where
both answer `unindexed` and `matched: 0` — **while `covers` is why it can be
`0` at all**, the same constant list of extensions this index can ever hold
that `/status` and every scope block carry. `n_indexed` is not repeated: it is
`matched`, which this response already has under the name `/query` gave it.

`path` values are **absolute, in the collection's canonical spelling** — the
same string `hit.path` carries for the same model, built from the same
`Collection.files` entry. That is a contract between the two routes, not a
coincidence: a caller lists a folder, then hands one of those strings back to
`/poses` or `/similar`, and a listing that answered in some other spelling
would break its own join. `pose` is byte-identical to the block `/poses`
returns and `hit.pose` carries, from the same `Collection.pose_of`.

No `rel_path`, `id`, `name` or `score`: this says what is in a folder, not
what matched, and the caller already holds the folder.

**No GPU and no filesystem I/O**, the same promise `/poses` makes and for the
same reason — one `Path.resolve()` and one `exists()` on the scope path is the
entire syscall budget, proportional to that path's depth and never to the
collection or to the folder. So this is *cheaper* than the walk it replaces
rather than that walk moved across the wire, and none of §Deliberately not
decided here's GPU-lock deliberation reaches it. It shares the readiness gate:
**503 while warming**, in the `{ready, elapsed, failure}` envelope every other
route uses.

### `POST /reload`

| field | type | default | note |
|---|---|---|---|
| `rescan` | bool | `false` | re-walk the input directory |

Reloads the embedding matrix and the pose cache — for after a
`classify_stls.py` run adds models. SigLIP is reloaded only when it never
loaded: warmup is one-shot, so this route is also the retry for a failed
model load (2026-08-20), and a model already resident is never loaded twice.

`rescan: true` is **400** under `--no-volume`: the re-walk is of the input
directory, which that flag promised the process would never touch, and a flag
that cannot act is refused rather than quietly ignored. A plain reload works
there and is the one that matters — it re-reads pose-cache.json and the `.npy`
files, which is how a fresh `classify_stls.py` run reaches such a server.

Returns `{n_models, missing, volume, loaded_at, ready}`, where `volume` is
`{present, root, missing, required}` — `present` is `true` loaded, `false`
checked and gone, `null` not checked; `required` is `false` only under
`--no-volume`, which is what makes that `null` legible as "nobody looked"
rather than "still warming". `required` is read off the process's own flags,
never off a load, so it is present in **every** `volume` block — a warming
server included, which is the one state the key exists to disambiguate and the
one it was missing from until 2026-09-02. `ready` is here because a
reload can succeed while the server still is not (the collection half worked,
the model half did not). **It does not require the server to be ready**,
deliberately: it is the retry a failed startup asks for, so a server that
could not load its cache — an unmounted volume, a key-scheme mismatch —
recovers through this route rather than through a restart. A reload that
fails leaves the previous collection bound, and which status it answers
depends on what is true of the *server* (2026-08-20; it used to answer
`503 {"ready": true}`, a self-contradiction this consumer folded into its
warming state):

* server **not ready**: **503** with the same `{ready, elapsed, failure}`
  body every other unready response uses — the two facts agree;
* server **serving**: **409** with `{reloaded: false, ready: true, failure}`
  — do *not* fold this into the warming policy; queries still work, the
  reload specifically failed, and `failure` says why.

## Shared shapes

### `hit`

```jsonc
{
  "id": "Baal_Flaming_Sword_L_9f3ac1",   // identity.render_key: stem + 6 hex of the rel path
  "path": "/run/media/masa/STLLibrary/DM Stash/Kits/Baal/Baal_Flaming_Sword_L.stl",
  "rel_path": "Kits/Baal/Baal_Flaming_Sword_L.stl",   // relative to collection_root
  "name": "Kits/Baal/Baal_Flaming_Sword_L",           // display name, filler dirs stripped
  "score": 0.214,                        // pooled cosine
  "z": 3.1,                              // robust z over the scoped subset
  "pose": { ... }                        // below; null when unresolved
}
```

**`rel_path` is the join key, and a hit whose file has moved is normal.** The
consumer joins hits to its own tree snapshot by `rel_path` and stats the
misses, bounded by `top` where a count is in force and by `cap` otherwise —
a floor-only request is the consumer's default, so `cap` is the number that
actually bounds the stats — which is why `rel_path` matters more than `path`,
and why `hit` carries no mtime or size (model-browser keys thumbnails on
path+mtime and reads both itself). Two independent caches of one tree drift by
design: `id` is stem plus 6 hex of the *relative path*, so a moved file is
simply a different model to this index, and a deleted one lingers until the
next classify run. **Callers should drop or grey such hits quietly.** It is not
an error state and this side will not pre-validate it — that would mean a stat
per hit for an answer that can go stale between the check and the caller
reading it, on a volume that may not be mounted at all.

No render field. model-browser makes its own thumbnails, so pointing at this
cache's images would be dead weight — and leaving it out is what keeps this API
from having to know where renders live. Cheap to add back (the render index is
one directory listing) if a caller ever wants the pixels that produced the
embedding.

### `pose` — what a viewer needs to open the model in its front pose

```jsonc
{
  "up": [0.0, 0.0, 1.0],        // ALWAYS one of six axis vectors — see below
  "azimuth_zero": [1.0, 0.0, 0.0],  // model-space direction azimuth 0 is measured from
  "source": "geometry",         // forced | geometry | siglip | vlm
  "confidence": 0.83,           // how sure we are WHICH of the six
  "front": {                    // null when no front view is cached for this view config
    "view": 2,
    "azimuth_deg": 180.0,
    "elevation_deg": 20.0
  }
}
```

**`up` is discrete, and that is a guarantee, not an accident.** Pose resolution
picks from `pose.UP_CANDIDATES` — `(0,0,±1)`, `(0,±1,0)`, `(±1,0,0)` — and
returns the winner unchanged; `FORCED_UPS` (`--up-axis z|y`) is drawn from the
same set. Verified against the live caches: `embed-cache2`'s 2945 entries and
`embed-cache4`'s 133 hold exactly six distinct values between them, all unit
axis vectors. So the six map 1:1 onto
model-browser's `OrbitAxis`, and **a consumer must not snap defensively** as
if this were a continuous rotation — there is nothing to snap, and a snap
would hide a bug rather than absorb one. If a non-axis vector ever appears
here, that is a defect on this side, not rounding.

`confidence` therefore means "how sure are we which of the six", which is the
number a UI can gate on. It is the ensemble's margin, not a claim about a
continuous orientation.

**The 1:1 mapping is for labelling and storage. It is not a substitute for the
up rotation below.** The tempting shortcut — set the viewer's spindle to the
model's up axis, pass `azimuth_deg` straight through, skip step 1 — is wrong
for half the axes. Measured against `rotation_to_z_up` and model-browser's
spindle frames over a 24×5 az/el grid; counts are from **`embed-cache2`, the
primary cache** (2945 pose entries; 2801 of them load as matrix rows), with
the 133-entry test cache `embed-cache4`
beside it:

| `up` | cache2 | cache4 | shortcut agrees | azimuth offset if used anyway |
|---|---|---|---|---|
| `y` | 1118 | 9 | **no** | +90° |
| `z` | 1043 | 106 | yes | 0 |
| `-z` | 226 | 7 | **no** | +90° |
| `-y` | 207 | 7 | yes | 0 |
| `x` | 176 | 3 | **no** | −90° |
| `-x` | 175 | 1 | yes | 0 |

**The structural claim is the durable one: the shortcut is wrong for three of
the six axes, and `y` is one of them** — the library's single most common up.
The share of any given collection that lands on those three is whatever that
collection happens to hold: 52% of `embed-cache2` (1520/2945), 27% of
`embed-cache3`, 14% of `embed-cache4`. An earlier revision of this document led
with that last figure and called it "the failure that survives a demo", which
was a claim about a 133-model test cache rather than about the shortcut. Lead
with the axes; cite a percentage only with the cache named beside it. The offsets are exact (residual
< 1e-15), so the table also serves as a diagnostic — a model that reads 90° off
is a skipped step 1, not a bad pose.

**`azimuth_zero` exists so no consumer has to depend on that table.** It is
the model-space direction azimuth 0 is measured from — `rotation_to_z_up(up)ᵀ
· [1,0,0]` — and with it a viewer that cannot rotate meshes derives its own
offset from data rather than inheriting this side's rotation implementation.
That matters because the table is not a fact about geometry: it falls out of
one arbitrary choice inside `rotation_to_z_up`, whose antiparallel branch
resolves the `-Z` degeneracy with `Rx(π)` when infinitely many rotations would
have satisfied "take `up` to `+Z`". Rewrite that branch and the table moves,
seven models in the current cache rotate 90°, and nothing on either side
fails. **Prefer `azimuth_zero`; the table is the explanation, not the
contract.**

That choice is now pinned on this side as well
(`tests/test_pose.py::test_rotation_to_z_up_is_exact_for_the_six_candidates`,
which asserts the six matrices entry by entry — it asserted them against
Open3D's own construction until the 2026-08-31 rebuild let the table drop its
floating-point noise, docs/cache-rebuild.md §1),
because it was already load-bearing before any consumer existed: `views`
rotates the mesh by this matrix before shooting, so it decides the pixels — and
therefore the cached embeddings — for every non-`+Z` model, while the embedding
key records only the up *vector*. Changing it re-poses every non-`+Z` model
under unchanged cache keys — **1902 of `embed-cache2`'s 2945**, 65% of the
primary cache.

Two transforms, applied in this order, and the viewer needs both:

1. **Up rotation.** Rotate the mesh so `up` points at world +Z
   (`pose.rotation_to_z_up`: the axis-angle taking `up` to `[0,0,1]`). Without it the
   azimuth below means nothing — half the collection is modelled Y-up.
2. **Camera.** Orbit the Z-up model at `azimuth_deg` / `elevation_deg`, looking
   at the bounding-box centre. Elevation is above the horizon; azimuth is CCW
   about +Z from +X.

Both are bounds-relative and carry no distance (D4: camera state is
bounds-relative, never world coords; `stageModel` already pivots the model's
bounds to the origin). To be precise about the fit: model-browser's
`CameraState` is `{az, el, distR, target}`, all four required, so a pose
**constructs** a camera state rather than being one — it supplies two of the
four and the viewer chooses framing distance and target. This side describes
an orientation, not a shot. Note the world here is **Z-up**; three.js is Y-up
by convention, so the viewer either rotates into its own frame or treats
step 1's target as +Y.

The azimuth conventions already agree, checked rather than assumed:
model-browser's `camera.ts` under spindle `z` puts az=0 at +X increasing
toward +Y — CCW about +Z from +X, which is this document's convention. Under
that axis the mapping is degrees→radians and nothing else.

`front.view` is the index into this run's view list, and the angles are that
view's — `view_angles(views, elevations)[view]`, elevation-major. It is a
render-time metadata pick, not a stored transform, which is why it is `null`
whenever the pose cache has no `front_view` entry for the server's view config
(`views`/`elevations`): the viewer should fall back to azimuth 0 at the first
elevation, which is what view 0 always is.

**Code note:** ~~`view_angles` currently lives in `src/renderer.py` and needs
to move.~~ Done 2026-08-19 — `view_angles` and `rotation_to_z_up` both live in
`src/pose.py` now, pure numpy, so the server names an angle and the rotation a
pose implies without loading a rendering library. One copy of each.

### `scope` — path filtering, and telling the caller what isn't indexed

Every scoped response carries what the filter actually matched, because
"no results" and "you searched a directory nothing has been classified in"
are different answers and the UI must be able to say which. `/query` and
`/similar` carry it as the block below; `/under` is not a search and has no
`results` to explain, so it carries the same facts inline under the same names
— `n_scanned` and `covers` verbatim, `n_indexed` as the `matched` it already
reports, and a `status` deliberately collapsed to two values (see that
section). Under either shape the fields mean one thing:

```jsonc
{
  "path": "Kits/Baal",
  "status": "partial",     // indexed | partial | unindexed
  "n_indexed": 41,         // models under this path with embeddings — what was searched
  "n_scanned": 55,         // models the last classify run's walk saw under it
  "covers": ["stl"]        // the extensions this index can hold at all
}
```

- `path` accepts absolute or root-relative, directory or file.
- Not on disk at all → **404**, not a scope block.
- On disk with `n_indexed == 0` → **200**, `status: "unindexed"`, empty
  results. Not an error: the answer "that directory exists and nothing in it
  is classified yet" is a useful one, and it is the one the UI must be able to
  say instead of "nothing matched" — the same distinction deep name search
  draws between a completed search and a truncated one.
- Unscoped calls still get the block, with `path: null` and collection totals.

**Under `--no-volume` those first two collapse into one.** The 404 is the only
answer that ever needed the disk, and with no disk to ask, a scope exists iff
it prefixes something indexed — so a real directory nothing has been classified
in is a 404 there, not an `unindexed` 200. `partial` and `unindexed` are
unreachable for the same reason: `n_scanned` is the indexed set itself, there
being no walk to compare it against, so every scope that matches at all answers
`indexed`. A consumer that shows the two states differently reads
`status.volume.required` to know which mode it is talking to.

**No directory walk happens in a request.** `n_scanned` is a filter over the
*cached* file list the last classify run wrote, minus anything that had already
vanished when the server loaded it (`load_file_list` drops missing entries at
load). So it is "walked by the last classify run, and still present at
startup" — closer to the folder-now than a pure index claim, and it can shift
across a `/reload`. That is deliberate, and the reason is measured on
semantics, not speed. **Correcting an earlier revision of this document:** it
justified the choice with "~32 s for a cold walk on spinning exfat", which was
model-browser's measurement of a *different* drive. This library is ext4 on an
SSD (`/dev/sda1`, `rotational=0`) and a full walk of its 19133 entries takes
**0.07 s** warm. A per-request walk would have been affordable.

The decision stands, on better ground than the number it was argued from.
**Request cost here is independent of the storage**, so the design does not
get slower when the disk does — and the library may yet move to an HDD, which
is precisely the case worth insuring against and the insurance cost nothing.
"A walk would be affordable" is a fact about today's hardware, not about the
interface. Two further reasons, unrelated to speed: `n_scanned` is a claim
about **the index** — what the last classify run saw — so it is stable across
a session, where a fresh walk would let two identical queries disagree as the
tree changes underneath; and two processes walking one volume is a pathology
model-browser's `search-cancellation` change exists to avoid, one a Python
walk could neither join nor be cancelled by.

The I/O each answer costs, stated precisely because it is the whole argument:
the **404 is one `stat`** of the scope path; `indexed`/`partial`/`unindexed`
costs **zero I/O**; only a live on-disk count would have needed the tree, and
it is the one thing dropped. `n_on_disk`/`n_unindexed` were in an earlier draft
of this document and are gone: they claimed something about the present that
this server has no cheap way to know, and "41 of 55" can be contradicted by the
grid printed beside it, where "41 models classified here" cannot.

**`covers` exists because the two sides disagree about what a model is.**
model-browser lists `.stl`, `.3mf` and `.obj`; `classify_stls.py` walks `.stl`
only. Without this field a folder of `.3mf` reports `n_scanned == n_indexed ==
0` and reads as "nothing here yet" when the truth is "nothing here is
searchable at all" — the exact ambiguity this block exists to remove. The user
sees `.3mf` tiles in the grid; the number beside them will not count them.

### Path space — real paths only

**Scope: real filesystem paths.** model-browser also addresses zip entries by
virtual path (`foo.zip!/parts/lid.stl`), and those are out of scope for now —
`classify_stls.py` walks real `.stl` files, with `unpack_models.py` flattening
archives ahead of it, so a zip-resident model has no embedding to search. A
path containing `!/` is rejected as a malformed path (**422**, pydantic's own
answer), not modelled as a state.

A path outside `collection_root` is **400**. The Hono side can pre-empt both
against `/status` — worth doing so the semantic-search affordance never appears
over a zip listing — but the server does not depend on it.

## Where the code goes

`test_categories.py` becomes a thin client of the same code the server calls —
not a client of the server (it must keep working with the server down), and
not a second copy. Today it holds scoring logic in `show_query`'s body.

~~Proposed: a new `src/query.py` owning the pure part — the scoped matrix
slice, the pooled matmul, robust z, the weak rule, top-N/`min_score` — taking
a matrix and a text-embedding callable.~~ — **landed 2026-08-19**, and
`show_query` is the printing alone now. Two departures from the paragraph
above, both deliberate:

* **A text-embedding *matrix*, not a callable.** `score(matrix, text_T, pool)`
  takes `(dim, n_texts)` of unit rows and never learns where they came from,
  which is what keeps torch out of the module (interfaces.md, row `query`:
  `import src.query` adds 135 modules, numpy and stdlib only). The templated
  and verbatim passes are the same matmul, so the choice between them stays
  the caller's — the REPL's `:raw` toggle needs it to.
* **The scoped slice is the caller's too.** A scope is a row subset of
  `matrix`: slice before calling and z narrows with it, which is the behaviour
  a scoped search wants and the reason no path filtering lives in the module.
  `rank` is total, so a scope matching nothing returns an empty ranking with
  `best is None` rather than raising — that is the `unindexed`/empty-scope
  answer above, served without a special case in the handler.

The REPL keeps its printing and its OSC-8 links, the server keeps its JSON, and
neither owns a formula. What the two do differently is the weak verdict:
`rank` returns `weak` and the caller decides, because the REPL suppresses the
listing entirely and this surface must not.

~~Open: `done.pool_sims` is pure numpy but lives in a torch-owning module.~~ —
**closed by the same change.** `pool_sims` moved into `src/query.py` and `done`
imports it from there, so the dependency runs from the pipeline's terminal
stage toward the leaf rather than the other way: nothing has to load torch, csv
and the transport to pool an array. `tests/test_query.py` pins the contract
this section describes.

## Deliberately not decided here

- **The GPU lock.** Starlette's threadpool means handlers really do run
  concurrently, so text embedding needs a lock around the 4060. (`/poses` and `/under`
  are outside this entirely — a store lookup takes no lock, so nothing below
  bounds how fast a listing gets its poses.) (ollama and
  SigLIP cannot share the card; an HTTP surface makes that easier to violate
  than the REPL did.) Whether the lock wraps the forward or the whole handler
  is open. Less pressing than an earlier draft of this document assumed:
  model-browser's search UI separates typing — a client-side filter issuing no
  requests — from submit, so this gets one query per Enter, never one per
  keystroke.
- **Cancellation.** model-browser has a `search-cancellation` change in flight
  for name search. A semantic query is one text forward (~50 ms) plus a matmul,
  so an abandoned request costs little and latest-wins can stay client-side —
  but if the GPU lock ever queues, that stops being true. Note this reasoning
  holds *only* because no walk happens in a request (see `scope`): GPU work is
  bounded and predictable, unbounded I/O is not, and an earlier draft that
  counted a directory walk as part of a query had this argument backwards.
- **Query state in the URL.** model-browser's in-flight `search-options` change
  puts its two new search options in both localStorage and the URL, because
  they change *which results exist*. A semantic query is state of the same
  kind and will likely want the same treatment — a consumer-side decision, but
  the reason it arises is here.
- **Auth / binding.** Loopback, no auth, no CORS: the caller is the Hono
  server, not the page. If the client ever calls this directly, all three come
  back.
- **The Electron seam.** model-browser's D1 keeps the Hono app runnable on Node
  for an Electron main/sidecar. A Python service with a 4060 on it does not
  package that way; this is a dev-machine dependency, and the UI needs to
  degrade to name search when `/status` doesn't answer.
- **Whether renders are ever exposed.** Dropped from `hit` for now (above). If
  a caller wants them, the choice is a path (server-to-server, disk access) or
  a `GET /render/{id}?view=` returning bytes.
