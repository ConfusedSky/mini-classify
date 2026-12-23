# mini-classify

Zero-shot classification of a ~1000-model printable-miniature STL collection:
render each mesh headless (Open3D/Filament, AMD iGPU), resolve its up-axis
(geometry + SigLIP ensemble, VLM arbiter for the hard ~20%), embed the views
with SigLIP (RTX 4060), score against category text embeddings.

**The shape of the code** (the actor refactor, merged 2026-08-18): a
self-contained `src/` package holds the pipeline — a sequential driver in the
parent that owns admission and drains results, one spawned render child doing
all Open3D work, and SigLIP in the parent. `classify_stls.py` is the CLI entry
and **nothing imports it**; the other top-level files are tools
(`test_categories.py` is the REPL, plus `cluster_models.py`,
`migrate_cache_keys.py`, `migrate_pose_mtimes.py`, `unpack_models.py`). Start from
`docs/actor-refactor/interfaces.md`: it is the spec of what exists, not a
proposal.

## Read before working

- `LEARNINGS.md` — index of dated session write-ups in `docs/learnings/`.
  Every measured number in this repo has its story there; a citation like
  "LEARNINGS, Overlap and the thermal ceiling" resolves through the index.
- `OPEN_QUESTIONS.md` — open work only: the open arguments and the reasoning
  kept around them, amended in place as they evolve (often ~~struck through~~).
  Two exits keep the file lean, both under Conventions: a discrete, closable
  task graduates to a GitHub issue (a `→ #N` pointer stays in the entry), and a
  *settled* question departs to `RESOLVED_QUESTIONS.md`.
- `RESOLVED_QUESTIONS.md` — the settled counterpart: a flat one-line-per-answer
  list, each linking the `docs/learnings/` write-up that holds the full story
  where one exists. The quick "what did we decide about X" index; `LEARNINGS.md`
  stays the measured record.
- `docs/actor-refactor/` — the refactor, **shipped**: `interfaces.md` is the
  live spec (calling conventions, the wiring, the import-rule table — read it
  before adding a module or an import), `data_structures.md` the message and
  driver shapes, `actors_proposal.md` the argument and what the spikes
  measured, `renderer_alternatives.md` renderer research. Findings cited as
  `I3`/`K6`/`C-R1-4`/`F-7` resolve through `docs/archive/reviews/`.
- `docs/reviews/` — dated review notes for work still in flight.
- `docs/archive/` — documents whose work has shipped: the review rounds
  (`reviews/`, read only to resolve a finding ID or an argument — its README
  indexes which file defines which family) and the pre-refactor pose-pipeline
  spec and plan (`superpowers/`). Not maintained, and **line numbers inside
  the archive are as-of-then; don't repair them.**
- `docs/api/surface.md` — the query API's **spec**: the REPL's querying as an
  HTTP surface for `~/Documents/model-browser` to search against, reviewed by
  both sides against their own code. Built 2026-08-19 as `src/query.py`,
  `src/collection.py`, `src/api.py` and the `serve_api.py` entry point;
  `docs/api/implementation.md` is the phased plan, with each phase's decisions
  recorded where they were made. Phases 0–2 are done, phase 3 (a live run at
  scale) and phase 4 are not.
- `docs/cache-rebuild.md` — the debt that is only payable when the whole cache
  is regenerated: shims that exist so an old cache keeps working, and which a
  rebuild is the one chance to delete. Read it **before** planning a rebuild,
  and add to it whenever you write a back-compat path.
- `eval/README.md` — the measurement harnesses. They call the production code
  through `eval/rig.py`, which builds the real `Renderer`/`Embedder` — true
  again since 2026-08-18, when the CLI's parallel single-process render/embed
  path was deleted and the harnesses moved onto `src/`.

## What the project actually is

The pipeline's product is the **caches** (`embed-cache*/`: pose-cache.json,
per-view `.npy` embeddings, renders). Real querying happens interactively in
`test_categories.py` or over HTTP through `serve_api.py`; the `results.csv`
top-3 scoring in `classify_stls.py` is a thin consumer, whatever the code's
framing suggests. Weigh work accordingly: cache-building throughput and query
quality first.

## Running it

`.venv` is uv-managed and has no pip — install with
`uv pip install --python .venv/bin/python <pkg>`. Bare `python` is the
*system* interpreter and has neither open3d nor torch, so it fails at test
collection; every command below needs `.venv/bin/python`. The caches and the
STL library are **not in the repo**; every entry point defaults its
cache-identity flags to the last classify run's `run-params.json`, so after
the first run the directory argument is usually optional.

```
.venv/bin/python classify_stls.py <stl-dir> --cache-dir embed-cache512 # build the caches
.venv/bin/python test_categories.py --cache-dir embed-cache512           # the REPL
.venv/bin/python serve_api.py --cache-dir embed-cache512 --port 8077     # the query API
.venv/bin/python -m pytest tests/ -q                                   # the suite
```

**Build the Filament module once per machine** (optional; the render child is
about twice as fast with it):

```
.venv/bin/python build_filament.py    # g++, and a 20 MB download the first time
```

It compiles `src/filament_scene.cpp` against the Filament that Open3D 0.19 is
built from, into `~/.cache/mini-classify/filament`, which every worktree shares.
The file's name is a digest of the source and of the Open3D wheel, so after an
edit to the source or a new wheel the child finds no module, says `Drawing with
Open3D, about twice as slow: …`, and draws the same images through Open3D until
the script is run again. `MINI_RENDERER=open3d` asks for Open3D, to compare.

Stop a backgrounded server with `fuser -k <port>/tcp` — `pkill -f
serve_api.py` also matches the shell running it, and kills the command it is
part of.

Three entry points, and **nothing imports any of them** — they are CLIs that
export nothing (the rule matters for `classify_stls.py`, which `spawn`
re-executes in the render child). `serve_api.py` binds its port before SigLIP
is resident, so `/status` answers immediately with `ready: false`; queries
return 503 until it flips. `run_classify.sh` is Masa's personal test invocation
against a scratch cache, not the project's entry point.

## Conventions

- A measured finding gets a dated write-up in `docs/learnings/` plus an index
  line in `LEARNINGS.md`. Spike scripts live in `eval/` with a row in
  `eval/README.md`; raw output goes to `eval/out/` (gitignored) — the
  write-up is the record.
- **`OPEN_QUESTIONS.md` holds only open work; settled questions leave it.** An
  entry lives here while its question is open, amended in place as partial
  answers land. It has two ways out. (1) When it becomes a single task someone
  could pick up and close, open a GitHub issue and leave a `→ #N` pointer in
  the entry (issues #3, #4, #6–#8 already did this). (2) When it is settled, add
  a one-line entry to `RESOLVED_QUESTIONS.md` — the question, its answer, and a
  link to the `docs/learnings/` write-up if one exists — and delete it from
  here. A settled question worth a measured write-up gets its learnings entry
  the same way any finding does (convention above); an argument-only decision
  just needs the one line.
- Ground-truth labels load through `common.load_labels()` — never re-derive
  them from a sample index; the collection grew mid-session once and the same
  seed stopped drawing the same models.
- **All hand ground truth lives in `labels/`** and nowhere else — up axes and
  part classes alike, resolved through `common.LABELS_FILE` /
  `PART_CLASSES_FILE`, never by rebuilding a path. It is the one category of
  artifact in this repo that a rerun cannot reproduce, and `eval/out/` is
  gitignored scratch: the part classes sat there untracked from 2026-09-10
  until 2026-09-11, one `git clean` from being lost, while the write-ups
  citing them were safely committed. `labels/README.md` says what each file is
  and, crucially, **which sets may be pooled** — `hard` never is, and
  `reclaim` is an error set that is a sample of nothing.
- Name the cache and the volume beside every measured number, in docs, commits
  and memory alike. Figures differ by cache — `embed-cache512` (primary since
  2026-08-21: SigLIP-2 @512 px, 16 views) vs `embed-cache2` (SigLIP-1, its
  figures are historical) vs the small test caches — and by disk, and an
  unlabelled one has been read across the wrong column twice.
- Check for a running `classify_stls.py` before timing anything — it saturates
  the disk and the 4060. Syscall *counts* stay valid under load; wall-clock
  does not.
- Build cache fixtures through the production writers (`cache_key`,
  `stamp_cache_version`, a real `run-params.json`) — production guards have
  twice caught a fixture the tests could not. Assert I/O as a syscall
  *budget*, not a blocklist of named walk functions.
- **Cite code by symbol, never by line number.** `pose.save_pose_cache`, not
  `src/pose.py:200`. A line number is right until the next edit above it and
  says nothing when it is wrong; a symbol survives moves and greps. This is
  not hypothetical: 43 citations of the form `main:classify_stls.py:1190`
  were correct on the refactor branch — `main:` is git revision syntax — and
  every one dangled the moment the refactor merged and `main` became the
  425-line CLI, pointing readers at argparse help and import blocks. They were
  deleted on 2026-08-28. Four more citing live files had drifted onto
  unrelated functions and were re-anchored to symbols.
- **A comment earns its place by saying what the code cannot.** The
  constraint, the measurement, the failure it prevents — not a restatement of
  the line below it, and not provenance for a migration that has landed
  ("extracted from X, behaviour identical" stops being true and starts being
  noise once X is gone).

## Hard-won constraints (measured; don't relitigate without new numbers)

- **`OffscreenRenderer` teardown aborts; creation does not.** Multiple
  renderers coexist and render correctly in one process (four measured,
  `docs/archive/reviews/2026-08-13.md` §3.1) — the abort is Filament throwing
  from a destructor. Keep renderers alive for the process lifetime; never
  destroy one.
- **Rendering runs on the AMD iGPU, SigLIP on the 4060.** They do not
  contend; the split is a measured win — keep it.
- **`render_to_image` holds the GIL** (~85–92%). Threads cannot overlap
  rendering; a child process can (measured 1.17–1.21×, thermally capped).
- **Nothing imports `classify_stls.py`** (eval-debt cleanup, 2026-08-18). It is
  the CLI entry and exports nothing; `spawn` re-imports it as `__mp_main__` in
  the render child, so its module scope is the child's startup cost — stdlib,
  `tqdm`, `src.instrument`, `src.identity` and `src.cachedir`, with everything
  torch- or open3d-owning imported inside the function that uses it (measured:
  `import classify_stls` adds 138). What tools share
  lives in `src/cachedir.py` (cache layout, keys, run-params, the shared
  argparse block), `src/embed_store.py` (reading `.npy` back) and
  `src/embedder.py` (text embeddings). `src/pose.py` holds no rendering or
  model code either, and **`src/` reaches outside itself for nothing** — the
  root is on `sys.path` for the tools, not for the package.
- **Import weight is a design constraint here, and `interfaces.md`'s
  import-rule table is where it is enforced.** Two things that table settles,
  both learned by measurement: quote module counts as what an import *adds*
  over a bare interpreter's 48, never the total; and **a deferred import only
  fixes anything when the function's own signature already implies the
  dependency** — otherwise it moves the cost onto callers instead of removing
  it. A function taking an Open3D mesh qualifies (you cannot hold one without
  open3d); a helper returning a *string* from a torch-owning module did not,
  and charged 836 modules to every tool that built an argument parser. The
  numbers, the decomposition that redirected the fix, and the third failure
  mode — a deferral whose comment names a beneficiary that pays anyway — are
  in the dated learnings entry.
- **Ctrl-C is the parent's alone; the render child ignores `SIGINT`.** A
  terminal signals the whole foreground process group, and the child's
  `except Exception` cannot catch a `KeyboardInterrupt` — so an unshielded
  child died mid-render and the parent wrote every in-flight file to the CSV
  as a render failure it never had. Error rows are retirements: they outlive
  the run that invented them.
- **Every join on the render child is bounded.** `fail_outstanding` reaches
  quiescence by *killing* the child, not by it going idle, and a child wedged
  in Filament's EGL/amdgpu ioctls sits in uninterruptible `D` state where
  SIGKILL neither kills nor reaps — an untimed `join()` there hangs past
  `done.flush()` and loses the run's work. See the dated learnings entry; note
  `multiprocessing`'s own `_exit_function` joins untimed too, which is why the
  child is discarded from `_children` on the give-up path.
- **Filament's output depends on the scene's draw history**, not just its
  current state. Renders are reproducible for a fixed sequence and not
  otherwise — never compare pixels or embeddings across runs that drew
  different things first. Three things carry it. The *number of frames* drawn
  sets the dither, which moves the typical view: files in reverse order move
  one by a median 7e-04 in 1 − cosine (`sample60`, so400m at 512 px).
  Open3D's *default far plane* remembers earlier meshes and the last camera and
  drops cast shadows, so `_shoot` sets its own; do not go back to the default.
  The *first frame of the process* sets a state of the shadow pass that later
  meshes do not change. Turning post-processing off stops only the first of the
  three. Read any A/B against a reversed-order run of the baseline
  (`eval/render_drift.py`), in the same file order for both arms.
- **`read_binary_stl`: the file outvotes a lying header** (commit `bd6be81`,
  for Materialise Magics files). The remaining guards — ASCII detection,
  finite/magnitude bound, whole-record remainder — are deliberate; don't
  loosen them.
- **ollama and SigLIP cannot share the 4060** (10.1 s reload vs 0.49 s of
  inference); never overlap them.
