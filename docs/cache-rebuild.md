# Debt payable only at a full cache rebuild

Everything in this repo that exists because **an old cache must keep working**.
None of it is a bug; each item bought something real — usually hours of
rendering or paid arbiter calls that would otherwise have been thrown away.
But each one is also a shim whose only job is to make yesterday's bytes
readable, and a rebuild is the one moment they can be deleted rather than
carried.

**When a rebuild is planned, work this list first**, decide which items to
take, and delete them in the same change that regenerates the cache — not
afterwards, or the shims will look load-bearing again. Most of this list was
taken on 2026-08-31, with the rebuild of `embed-cache512`: every section below
carries a **Taken 2026-08-31** note saying what went and where, or — for §2 —
why it deliberately stayed. The sections are kept rather than deleted, because
what a shim bought is the part that stops being obvious once it is gone.

Scope note: "the cache" means the whole set — `pose-cache.json`, the per-view
`.npy` embeddings, and the saved renders, for the primary collection. A
rebuild is hours of GPU time; the point of this document is that the hours buy
more than fresh numbers if the debt goes with them.

Most items here are shims to delete. **§8 is the exception and the one with a
deadline of its own** — it is quality the collection does not currently have
rather than code it no longer needs, and it is the only item with a cheaper
route than a full rebuild.

---

## 1. The rotation table keeps floating-point noise on purpose

`src/pose.py`'s `_AXIS_ROTATIONS` stores entries like
`6.123233995736766e-17` and `-0.0` where the mathematically correct values are
`0.0` and `±1.0`. They are `cos(π/2)` and `sin(π)` noise from the Open3D
construction the table replaced, kept **byte for byte** because that is what
drew every cached embedding — cleaning them would re-pose every non-`+Z`
model under unchanged cache keys.

**At a rebuild:** replace the table with exact integers, and simplify
`rotation_to_z_up` to the six exact matrices plus the Rodrigues fallback.
`tests/test_pose.py::test_rotation_to_z_up_matches_open3d_bit_for_bit` is the
test that must change with it — it asserts equality against Open3D's
construction, which is exactly the thing being dropped. Replace it with an
assertion of the exact matrices plus the rotation properties.

Do not do this piecemeal. It is item one on the recipe list (§6) and the whole
reason that list exists.

**Taken 2026-08-31** (the ev2/glm rebuild): `_AXIS_ROTATIONS` now holds exact
0 and ±1. `rotation_to_z_up` is unchanged in shape — the six exact matrices
plus the Rodrigues fallback, with the normalise-first guard, which was never
about bit-fidelity. `test_rotation_to_z_up_matches_open3d_bit_for_bit` became
`test_rotation_to_z_up_is_exact_for_the_six_candidates`: the matrices restated
as constants, every entry asserted to be exactly 0 or ±1, plus the rotation
properties (`R @ up == +Z`, orthonormal, det 1) now asserted exactly rather
than to 1e-12. The equality-with-Open3D assertion is gone, which is the point;
the new test's docstring says so, since a reader finding no Open3D comparison
would otherwise assume it was overlooked. The remaining Open3D comparison is
`test_rotation_to_z_up_falls_back_for_a_non_axis_vector`, which pins the
Rodrigues path at ~1e-14 and is unaffected. What replaces the byte-for-byte
discipline going forward is `identity.RECIPE_VERSION` (§6): the table is now
inside a key.

## 2. Key elisions that exist to keep old keys byte-identical

`identity.cache_key_from_identity` appends a token **only when non-default**,
so that keys written before each flag existed still hash the same:

| token | elided when | note |
|---|---|---|
| `\|e:` | `--elevations` is `[20.0]` | keys predating `--elevations` |
| `\|compiled` | `--compile` off | the two numeric regimes cache separately |
| `\|ev<n>` | `EMBED_CACHE_VERSION == 1` | **live at 2** since 2026-08-31 (tight per-view framing in `renderer.views`, §6). Every key written from now on carries `\|ev2`; every key that predates the bump is version-1-invisible, so the two populations coexist and never mix |

**At a rebuild:** these can become unconditional, which makes the key say what
it means instead of encoding its own history. `EMBED_CACHE_VERSION`'s elision
in particular is a trap for a future reader — the version is invisible in
every key that currently exists.

Weigh it: unconditional tokens are clearer but permanently break every cache
built before the change, including the eval caches nobody plans to rebuild.
Deciding to keep the elisions is a legitimate outcome; deciding by accident is
not.

**Taken 2026-08-31 — decided, and the answer is no.** The elisions stay, all
three. `embed-cache512` was rebuilt; `embed-cache2` and `embed-cache-test` were
not, and making any token unconditional re-keys those two wholesale — every
lookup misses, and the SigLIP-1 figures they exist to preserve become
unreproducible without re-rendering a collection nobody intends to re-render.
The trap this section names is real and is answered instead by writing the
version down: `cache-meta.json`'s `cache_key_format` string spells the optional
tokens (`[|e:...][|compiled][|evN][|rN]`), and `identity.py` carries the
changelog for each. This is the ruling every other section defers to when it
weighs invalidating a non-rebuilt cache — see §3 and §6.

## 3. Legacy shapes in the pose cache

* `Pose.from_cache` (`src/pose.py`) absorbs **bare-int `front_view` entries**
  from before front-view was keyed per view config, and a missing `margin`,
  and defaults `v` to 0.
* `pose.RENAMED_SOURCES` maps `heuristic → geometry` and
  `ensemble → siglip` — spellings retired long ago.
* `Done._score`'s `front_view` merge handles a legacy int on the write side.
* `load_pose_cache` drops entries below `POSE_CACHE_VERSION`, whose changelog
  (v2 four-view ensemble, v3 geometry attenuation, v4 512 px contact sheet)
  only matters for entries that predate v4. **A bump also wipes all four
  `arbitrated` states** (§8): the dropped entries take every `"rejected"`
  with them, and the whole gated population is re-billed at the arbiter on
  the next run. Price a v5 with §8's overnight figure in hand
  (docs/archive/tri-state-pass-2.md, 2026-08-21).

**At a rebuild:** every entry is written fresh at the current version, so all
four can go. `from_cache` becomes a plain constructor.

**Taken 2026-08-31, in full.** `Pose.from_cache` is a plain constructor (`v`
and `margin` read straight out of the dict, no defaults). Gone with it:
`pose.RENAMED_SOURCES` and its application in `load_pose_cache`,
`Done._score`'s legacy-int merge on the write side, and `pose.front_view`'s
`isinstance` guard on the read side — that last a fourth item this section did
not list, deletable because every caller of `front_view` reads entries that
came through the loader. Deleting the two defaults is safe because neither is
reachable, and the reasoning is worth keeping: an entry below the current
version never survives `load_pose_cache`, and an entry with no `margin` is a
miss at `pose_is_sufficient`, so `cache_checker.route` re-resolves it instead
of constructing a `Pose`.

The **bare-int `front_view`** needed one addition rather than a deletion.
front_view became per-config keyed *after* the v4 bump, so those entries are
stamped `v: 4`, clear the version filter, and reach the constructor, where
`dict(0)` raises and kills a run. `load_pose_cache`'s freshness test therefore
grew a third clause — dict, at version, and `front_view` absent-or-a-dict — and
the entry is dropped, which is the same rule it already applies to non-dicts
and stale versions.

Dropping costs a re-pose, so it was priced, and the price is what decided it:
53 of `embed-cache512`'s 3540 entries, in the cache being rebuilt from scratch
that same night, and 0 of `embed-cache-test`'s 2508. The alternative —
repairing the entry in place, keeping the pose and popping the unusable index —
was the ruling for part of this day, while `embed-cache3` still existed and was
nearly all bare ints; dropping it there would have re-rendered and re-billed
the arbiter across a cache nobody was rebuilding, the cost §2 refused for the
same caches. `embed-cache2/3/4` were deleted on 2026-08-31, which removed that
population and let this be a deletion rather than a relocation. Worth
remembering as a shape: a shim's cost is a fact about the caches that exist,
and it can change under you mid-change.

`POSE_CACHE_VERSION` was **not** bumped and stays at 4. A bump wipes all four
`arbitrated` states (this section's own warning) for every cache not being
rebuilt, and buys nothing for the one that is: a fresh rebuild writes
current-version entries anyway. `load_pose_cache`'s below-version drop stays —
that is the mechanism, not a shim.

## 4. `cache-meta.json` version 0

`cachedir.CACHE_VERSION` documents `0 = unstamped (every cache from before the
stamp existed)`, and `require_cache_version` exists to refuse those. The
up-token elision it guards against — deterministic poses keyed as the
`--up-axis` string — cannot occur in a fresh cache.

**At a rebuild:** the version-0 branch is dead. Keep the *stamp*; drop the
handling of its absence.

**Taken 2026-08-31.** `require_cache_version` no longer refuses an unstamped
cache: version 0 means "not stamped yet" and is stamped. Gone with it is the
definition of "populated" that decision needed — the `pose-cache.json` /
`embeds/` / `renders/` / root-level-`.npy` probe, whose careful pre-layout case
(S2) existed only so a genuinely unmigrated cache could not be stamped current.
`CACHE_VERSION` stays at 1 and its `0 =` changelog line is now a note on what 0
used to mean.

What was **not** dropped, on a close read of "the handling of its *absence*":
the refusal for a stamp naming a *different* scheme. Deleting that too would
mean the next `CACHE_VERSION` bump silently re-stamps every old cache and
misses every key — precisely the failure the guard was built for, re-armed for
whoever bumps it next. Its test now stages the mismatch by moving
`CACHE_VERSION` rather than by writing `CACHE_VERSION - 1`, since that literal
is 0 and 0 no longer means what it did. Two `tests/test_collection.py` tests
moved with this: the corrupt-stamp parametrisation now asserts the load
succeeds and re-stamps, and `test_an_old_key_scheme_is_named_with_the_right_fix`
monkeypatches the constant.

## 5. `migrate_cache_keys.py`'s old key formats

`old_base`, `old_identity`, `old_cache_key`, `old_render_key` and
`old_embed_cache_token` are preserved copies of key schemes no longer written
— absolute paths, full-nanosecond mtimes, the elided up-token, the flat
pre-`embeds/` layout.

**At a rebuild:** the tool's reason for existing goes with the caches it
migrates. Either delete it or reduce it to the root-move case (a library that
changes drives), which is the one migration a fresh cache can still need.

Note this cuts the other way too: **run the migration before rebuilding, not
after.** Anything it could still rescue is cheaper to migrate than to
re-render.

**Taken 2026-08-31: reduced to the root-move case, not deleted.** `old_base`,
`old_identity`, `old_cache_key`, `old_render_key` and `old_embed_cache_token`
are gone, and with them the absolute-path/nanosecond-mtime root migration, the
flat pre-`embeds/` layout move, and the whole up-token migration
(`plan_token_moves`, the `cache_version` 0 → 1 pass, which went with §4). What
is left re-keys poses, `embeds/*.npy` and render filenames from one collection
root to another — the case a library that grows upward or changes anchor still
needs.

The reduction also **closed the stale-promotion hazard** the framing change's
review raised, and closed it mechanically rather than with a warning. The
hazard was `old_cache_key`: it spelled sources in the pre-`ev` format, so it
would find an embedding of a framing nothing renders and file it under a name
carrying `|ev2` — stale pixels promoted to current. With it gone, both sides of
every move come from the live `cache_key_from_identity` with only the root
differing, so a `.npy` written under an older `EMBED_CACHE_VERSION` or
`RECIPE_VERSION` matches neither name, is never moved, and lands in the
unclaimed count the run prints. Renders are safe for a different reason:
`plan_renders` preserves the camera-config directory name, which carries the
`-evN` suffix. `test_an_older_recipes_embedding_is_never_promoted_into_a_current_name`
is that property as a test, because a docstring warning cannot fail.

One behaviour changed rather than shrank: the render move is now **in place**
(renders live under the cache), so `plan_renders`'s remap carries each new key
to itself as well as old→new, or a re-run would report its own output as
strays.

## 6. The render recipe is not in the cache key

The open question in `OPEN_QUESTIONS.md`: the key covers views, elevations,
render size, model and `--compile`, but not the *recipe* — `rotation_to_z_up`,
`orbit_camera`, the 1.4 radius factor, the sun direction, the material. A
change to any of them re-poses cached models silently.

**A rebuild is the cheapest moment this will ever have.** Introducing a recipe
version normally costs a full invalidation; during a rebuild that cost is
already being paid. Introduce it as version 1 = the recipe as rebuilt, with
the changelog form model-browser's `RIG_VERSION` uses (an integer says the
cache is invalid; the log says which models to look at and why).

Doing this *at* the rebuild also removes the awkwardness described in
OPEN_QUESTIONS about introducing v1 elided-from-the-key to avoid invalidating
existing entries — there are no existing entries to protect.

**Amended 2026-08-31: the framing half is now versioned, the rest is not.**
`renderer.views` fits each camera to the rotated mesh's projected vertices
instead of orbiting at `1.4 × ‖extent‖`, so `EMBED_CACHE_VERSION` went to 2 and
`cachedir.view_config` grew a matching `-evN` suffix for the `front_view`
entries that were resolved from the old pixels. That covers framing and only
framing: the FOV, the sun and fill intensities, the material and
`rotation_to_z_up` are still outside every key, and a change to any of them is
still silent. So this section's open question stands — the recipe version is
what would close it; `EMBED_CACHE_VERSION` is a hand-bumped stand-in for the
one part of the recipe that has changed so far.

**At a rebuild:** the `ev1` `.npy` files under `embeds/` and the pre-`ev`
`front_view` entries in `pose-cache.json` are the deletable residue — they are
correct embeddings of a framing nothing renders any more, and nothing reads
them once the current keys are populated. Delete them with the recipe version
that replaces the whole mechanism, not before: until then they are what a
rollback of the framing change would land back on.

**Taken 2026-08-31: `identity.RECIPE_VERSION = 1` exists, and the open question
above is closed.** It lives in `identity.py`, not `renderer.py`, per the
import-rule table in `docs/actor-refactor/interfaces.md` — cache identity is
the stdlib-side leaf, and a key-naming tool may not be made to import a
rendering library to name a key. `cache_key_from_identity` appends `|r{N}`.
The changelog is `RIG_VERSION`-shaped and names the whole recipe as rebuilt:
per-view tight fit (`renderer.tight_view_cams`, 45° FOV matching `_shoot`,
margin 1.05, seeded 200k subsample until 2026-12-22 and every vertex since;
see below), pose tiles left on the fixed 1.4×
extent-norm orbit, sun 90000 / fill 10000, `defaultLit` at 0.7 grey, and the
exact `_AXIS_ROTATIONS` from §1.

`EMBED_CACHE_VERSION` stays at 2 and untouched. The two version different
things and move independently: `ev` versions the *derivation* (bytes →
embedding — a parser swap bumps it), `r` versions the *pixels that derivation
runs on* (a light, the FOV, the rotation table). The `ev2` bump remains the
hand-made stand-in it was for the one recipe change that predates this.

**Changed 2026-12-22 without a bump.** The fit reads every vertex instead of
the subsample, and the far plane is ten orbit distances instead of Open3D's
default. Re-rendered vectors sit about as far from `embed-cache512` as main's
own re-renders do, and pilot nDCG@20 does not move
(`docs/learnings/2026-12-22-one-upload-and-an-exact-fit.md`), so `r` stays at 1
and the cache stays valid. The pose tiles moved less than main moves them in
another file order, so `POSE_CACHE_VERSION` stays as well. A cache that grows across that date mixes both
framings, mostly visible on meshes over 200k vertices, which the subsample
could crop. It also mixes shadows: Open3D's far plane had dropped some, and the
fixed one draws them (`gorillarm1.stl` moves the most, up to 3e-02). A rebuild makes them one framing; nothing else has to be
deleted for it.

**Deviation from this section's text, recorded so it reads as chosen.** §6 says
to introduce the version unconditional, because a rebuild leaves "no entries to
protect". That is true of `embed-cache512` and false of `embed-cache2` and
`embed-cache-test`, which are not being rebuilt — an unconditional `|r1` would
orphan both, which is exactly the cost §2 was ruled against on the same day for
the same caches. So `RECIPE_VERSION` ships **elided at 1**, under the same
doctrine as `|evN`, and `tests/test_identity.py::test_the_recipe_version_ships_at_1_and_is_elided`
pins both the elision and this reason. The awkwardness §6 predicted — a v1
elided to avoid invalidating existing entries — is therefore real after all,
because "existing entries" turned out to mean the caches outside the rebuild.

Not done, and left here on purpose: `cachedir.view_config` does **not** carry a
recipe token. At version 1 it would append nothing, so nothing is wrong today,
but a bump has to reach it the way `EMBED_CACHE_VERSION` does — a `front_view`
index resolved from one recipe's embeddings names the hero view of a framing
the next recipe does not render. `identity.py`'s changelog comment says this at
the constant.

## 7. Mixed render formats on disk

`cachedir.render_index` is deliberately extension-agnostic because a renders
directory may hold PNGs written before `--render-format` existed beside newer
JPEGs. A rebuild writes one format.

**At a rebuild:** the newest-wins tie-break can go. The extension-agnostic
*lookup* is probably still worth keeping — it costs nothing and the next
format change is free — so this is the smallest item here.

**Taken 2026-08-31, exactly as written.** `render_index` no longer `stat()`s
every file to sort by mtime; it is one `sorted(iterdir())`. The
extension-agnostic lookup stays. Its test stopped asserting *which* of two
files for one view wins — that would pin `sorted()`'s order as if it meant
something — and asserts instead that one is chosen and the choice is stable
across calls, which is the only property a caller can use.

---

## 8. Poses that escalated to the arbiter and never got an answer

`pose_is_sufficient` counts any entry with a non-`None` `margin` as a hit. So
a model whose ensemble margin fell below the gate, escalated, and then got no
VLM answer — because the arbiter was off, or because Vertex refused with a 429
— is cached as `source: siglip` (or `geometry`) with its low margin, and **no
later run re-escalates it**. The entry looks complete because it is: the
ensemble really did answer. What is missing is the arbitration the margin
asked for.

Measured on `embed-cache2` after the 2026-08-19 `--rescan` completed, against
the **3396 loaded models** (the pose cache holds 3540 entries; the other 144
are orphans whose files the walk no longer sees):

| source | models |
|---|---|
| `geometry` | 2110 |
| `siglip` | 1072 |
| `vlm` | **214** |

**1243 of 3396 (37%) are non-`vlm` with a margin under the 0.45 gate.**

**Read that number carefully — an earlier revision of this section read it
wrong.** `source` becomes `"vlm"` only when the arbiter *moved* the answer
(`Poser._fold`: "a confirmation keeps the label"). So 214 counts
arbitrations that *changed* a pose, not calls that succeeded, and the 1243 is
**refused ∪ confirmed**: models the arbiter declined to answer for, and models
it answered for by agreeing. Those two are indistinguishable on disk.

That cuts both ways. The damage is smaller than "1243 models never got their
arbitration" — some of them did, and were confirmed. But nothing can tell
which, so a rebuild cannot target the refused ones either, and neither can any
report. **The inability to separate those populations is itself the strongest
argument for recording a refusal on the entry**, which is the fix described
below.

This is a consequence of a deliberate rule rather than an oversight. Treating
`margin is None` as a miss is what stops one `--no-up-ensemble` pass pinning
every model to its geometry answer forever; treating a *low* margin as a miss
would instead re-escalate — and re-bill — the same ~39% of the collection on
every run, whether or not anything had changed.

**At a rebuild:** poses resolve from scratch, so every model under the gate
actually reaches the arbiter. Two things to set before starting, both from
2026-08-19:

* Run with the paced arbiter — `--arbiter-workers 4`, `--arbiter-min-interval
  1.0`, now the defaults. The un-paced 8-worker pool is what turned a quota
  refusal into a storm, because a 429 returns in milliseconds and frees a
  worker to fail again.
* Budget the calls honestly. `pose.py`'s own live-margin census says **~1227
  paid calls, not ~560** for a cold collection, at roughly $0.30 per
  full-collection run — and the 1243 measured above, on a collection that has
  since grown, is that census landing almost exactly.

**A rebuild is not the only route**, and this is the one item here that has a
cheaper one: deleting just the pose entries where `source != "vlm" and margin
< gate` makes exactly those models re-escalate on the next ordinary run, with
no re-rendering and no re-embedding. Worth preferring if the arbiter's answers
are the only thing wanted — though note it re-escalates the confirmed models
too, because nothing distinguishes them. **Superseded for this population as
of 2026-08-21**: absence now reads as `false`, so the next arbiter-on run
re-escalates exactly those entries with nothing deleted by hand (below).

**This half is now fixed too, and it no longer needs a rebuild.** As of
2026-08-19 a pose records `arbitrated` — the arbiter *ran and answered* —
which is a different fact from `source == "vlm"`, the arbiter *moved the
answer*. Since 2026-08-21 the flag is **four-state**
(`docs/archive/tri-state-pass-2.md`):

| `source` | `arbitrated` | meaning |
|---|---|---|
| `vlm` | `true` | the arbiter moved the pose |
| ensemble | `true` | it ran and confirmed the ensemble |
| ensemble | `"rejected"` | the API judged the request; never ask again |
| ensemble | `false` | the escalation the margin asked for did not happen |
| any | **absent** | no claim — **reads as `false`** |

`false` covers a transient failure (`pose.VLMUnavailable`), a cancellation,
abandonment at abort, *and* the gate firing in a run with no arbiter — that
last one is the C3 marking, so an `off` or degraded run now says so on the
entry instead of leaving it silent. `"rejected"` is the permanent side and it
is the **enumerated** one: a non-auth 4xx (`pose.VLMRejected`) or a 200 whose
body states a block verdict (`pose.REJECTED_FINISH_REASONS`). Everything else
— an unknown exception type included — records `false` and is asked again,
because three passes each found a transient failure sitting on what used to
be an open-ended permanent fallthrough. Still no `POSE_CACHE_VERSION` bump:
`to_cache` writes the string through unchanged and older readers ignore an
`arbitrated` they do not understand exactly as they ignored `false`.

**Done since 2026-08-19: `pose_is_sufficient` reads it** — and since
2026-08-21 it reads *absence* too, against this run:
`pose_is_sufficient(entry, arbiter_available, margin_threshold)`. An entry
with no claim (or a `false`) is a miss only when this run can actually
escalate it **and** its margin is under this run's gate. Three things reviews
had to add before the flips were safe to ship, all worth knowing at rebuild
time:

* the miss applies to a **later run only** — the driver's re-route of a
  just-folded answer passes `settled=True` to `route`, because re-checking
  sufficiency in the same run turned every rate-limited call into an
  unbounded re-render/re-bill loop (review, 2026-08-20);
* the transient side of the split is `pose.VLMUnavailable`, not just
  `RateLimited`: network drops, HTTP 5xx, gcloud/ADC failures, auth
  (401/403/404) and CLI timeouts all record `false`, and `settle` records
  `false` for the in-flight calls it abandons at Ctrl-C. Only a request the
  API judged on its merits records `"rejected"`;
* `arbiter_available` — a run with no arbiter (`--pose-vlm off`, a degraded
  `auto`, or the tripped `Poser` breaker) must not re-render a marked entry
  it cannot escalate. It would re-resolve the pose with no gate and erase the
  marker, and **production runs `off`** (docs/archive/tri-state-pass-2.md,
  2026-08-21).

**So this section's debt is payable without a rebuild — by one run.** Absence
reading as `false` re-opens the gated legacy population: the **first
arbiter-on run after 2026-08-21** re-renders and re-asks everything under the
gate that carries no marker, and afterwards every gated entry says explicitly
which of the four states it is in. That is the confirmed-vs-never-asked
ambiguity above (the 1243 on `embed-cache2`) closing for good, at the price of
one run rather than a rebuild.

**Budget it at full magnitude.** It is roughly the cold-enable bill the census
already names — **~1227 paid calls** on `embed-cache2` (39–44 % of ~2800
models; `src/pose.py`'s `MARGIN_THRESHOLD` comment, review U4), about $0.30
of API — but the money is the small half. Each of the ~1227 is a full
`PoseRenderTask` (3–28 s of child work), the arbiter tail is bounded by
`--arbiter-workers` (4, and never more than `WINDOW`) at a 24 s mean call — **~2 h even with perfect
overlap** — and
under `--save-renders` every pose the arbiter moves forces a redraw. **The
first arbiter-on run after this ships is an overnight job on `embed-cache2`**,
not a lunch break; plan it as one, and run it with the paced arbiter above.

**Run that backfill without `--skip-embed`.** Re-resolution replaces the whole
entry, so `front_view` is dropped: on the normal path `Done._score` recomputes
and merges it back, and under `--skip-embed` nothing does. The backfill
re-resolves the entire gated population, so `--skip-embed` would strip
`front_view` — a published API field — from all ~1227 of them (accepted edge,
docs/archive/tri-state-pass-2.md, 2026-08-21).

**The marked set is stable only to ~1e-2.** Filament's draw-history dependence
(CLAUDE.md's hard constraint) moves an ensemble margin by that much between
runs, so a model whose margin sits within ~1e-2 of `MARGIN_THRESHOLD` flips
sides of the gate from one run to the next. A `false` marker whose re-resolved
margin clears the gate is therefore erased — the entry records absent, and
absent-above-the-gate is a hit forever after. That is the one marker-loss path
in the four-state machine, and it is accepted: the ensemble is now confident,
so settling it is arguably correct, and preserving the old marker would need
the Poser to read the store, which J6 forbids. Never quote "the marked
population" as an exact count across runs.

## 9. `pose.READABLE_POSE_VERSIONS` still reads v4 poses

`POSE_CACHE_VERSION` went to 5 on 2026-12-22, when posing stopped tiling all
six ups (`pose.TileRecipe`). Some fresh picks differ from v4's, so new entries
have to say which ensemble wrote them. The loader still accepts v4 as answered.

Dropping v4 would have cost `embed-cache512` everything §3 warns about: 3,380
entries re-posed, 1,526 paid arbiter judgments gone, `front_view` recomputed,
and a new embedding for every model whose up moved. v5 is no worse than v4 on
the labels and much cheaper to compute, which is a reason to use it for new
models and not a reason to redo old ones
([the write-up](learnings/2026-12-22-only-tile-the-ups-that-can-win.md)).

What the shim costs until then: a v4 margin was measured on the old scale (two
azimuths, SigLIP min-maxed over six), so one `--up-margin` reads the two
populations slightly differently. And a checkout from before the bump drops v5
entries, so do not run one against a cache a newer one has written to.

**At a rebuild:** delete 4 from `READABLE_POSE_VERSIONS`, or the constant with
it, and `test_v4_entries_stay_answered`.

## 10. Two ways to embed a view, in one cache

A `--model` with a view recipe (`identity.VIEW_RECIPES`) writes vectors into
the same space as the checkpoint it names, and `cachedir.cached_embeds` reads
either name's `.npy` for either. That fallback exists so `embed-cache512` can
take new models through the cheaper tower without re-embedding the ones it
has. It costs up to one extra `stat` per model for each recipe listed, and it
means switching `--model` back never re-embeds what a recipe wrote.

**At a rebuild:** pick one name and write the whole collection with it. Then
every recipe the rebuilt cache does not use can leave `VIEW_RECIPES`, with its
file in `src/weights/`, once no other cache holds its vectors. If one name is
left, `same_space` and the loop in `cached_embeds` go too. A rebuild that
changes the pixels needs a refitted head first (`eval/fit_view_head.py`), and
a refitted head is a new name.

## 11. The geometry scores draw Open3D's sample points

`pose._sample_draws` and `pose._twice_areas` repeat Open3D's
`sample_points_uniformly` to the last bit: its generator, its order of draws,
its rounding. Nothing about a good up-axis score needs that. It is there so that
poses resolved before 2026-12-22 and after it are the same poses, with no
`POSE_CACHE_VERSION` bump. A rebuild that re-resolves every pose may take any
seeded sample instead, or score the triangles' areas without sampling. The
Open3D comparisons in `tests/test_pose.py` go with it.

---

## Not on this list

Things that look like rebuild debt and are not:

* **The duplicate tie-break** (`OPEN_QUESTIONS.md`). Which of two identical
  models wins a tied query is a scoring decision; rebuilding changes nothing
  about it.
* **`read_binary_stl`'s guards.** They parse files, not caches.
* **Filament's draw-history dependence.** Not fixable by rebuilding — a
  rebuild produces one more sequence-dependent set of renders, no more
  canonical than the last.
* **The `--compile` numeric regime split.** A rebuild could standardise on one
  regime, but that is a choice about throughput and precision
  (`docs/learnings/2026-08-14-precision-and-compile.md`), not debt.
