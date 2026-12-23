# Session Learnings — STL miniature classification (2026-08-10)

Journey: set up [Find3D](https://github.com/ziqi-ma/Find3D) → realized it was the
wrong tool for whole-model classification → built a local render + SigLIP
zero-shot classifier (`classify_stls.py`) for a ~1000-model printable
miniature collection.

This file is the index. Each session's write-up lives in `docs/learnings/`,
one file per dated section, split from the original single file with content
unchanged — a citation like "LEARNINGS, Overlap and the thermal ceiling"
resolves through the list below. New sessions get new files; the evergreen
notes at the bottom are amended in place. Open work is tracked separately in
`OPEN_QUESTIONS.md`.

## Session write-ups

- [2026-08-10 — the first classifier](docs/learnings/2026-08-10-first-classifier.md)
  — why Find3D was the wrong tool; rendering STLs so CLIP-family models can
  read them; the embedding cache; the three-script tool family; view pooling.
- [2026-08-11 — canonical pose](docs/learnings/2026-08-11-canonical-pose.md)
  — up axis from flat-base geometry with a confidence ratio, the VLM arbiter,
  and the `front_view` column.
- [2026-08-11 — elevation rings and the run manifest](docs/learnings/2026-08-11-elevations-and-run-manifest.md)
  — multi-elevation turntables, and `run-params.json` so the reader tools stop
  needing the classifier's flags retyped.
- [2026-08-12 — overlapping the arbiter](docs/learnings/2026-08-12-overlapping-the-arbiter.md)
  — deferring network arbiter calls, measured at 28% end to end, and the bug
  where the first version ran slower than what it replaced.
- [2026-08-12 — where a 7-hour run actually went](docs/learnings/2026-08-12-where-a-7-hour-run-went.md)
  — the accuracy campaign: arbiter comparisons across models and sheet sizes,
  the margin gate, the backbone sweep, geo_floor, and the hand-labelled ground
  truth. The largest write-up in the set.
- [2026-08-13 — instrumented](docs/learnings/2026-08-13-instrumented.md)
  — where the run goes stage by stage; rendering happens on the iGPU, not the
  4060; the GIL findings; what the numpy STL parser removed.
- [2026-08-13 — overlap and the thermal ceiling](docs/learnings/2026-08-13-overlap-and-thermal-ceiling.md)
  — a renderer child process takes the 4060 from ~57% to ~94% busy for a true
  1.2×; the 80 W card trades clocks for duty cycle; better cooling moves the
  ceiling; the ascending-sweep benchmark trap.
- [2026-08-13 — the round trip, half the tiles, and the full label set](docs/learnings/2026-08-13-roundtrip-tiles-and-the-full-label-set.md)
  — the pose→embed cycle keeps 1.11× of the overlap's 1.21× in the all-cold
  worst case, clearing the modularization; UP_TILE_AZIMUTHS=2 flips nothing on
  49/49; parser_gate gets its A/A control and passes; the reorg's six orphaned
  labels recovered, hard 5/5 at its true n=5.
- [2026-08-14 — hardening the unpacker](docs/learnings/2026-08-14-unpacker-hardening.md)
  — eight review passes, twenty-eight findings: Deflate64/cp437 archives,
  a swap with no zero-copy moment, CRC-verified redundancy with an override,
  flag-independent destinations, collision diversion to a fixed point — and
  four corrections to this write-up's own first draft.
- [2026-08-14 — data structures, and the queue's transport tax](docs/learnings/2026-08-14-ipc-transport.md)
  — the actor refactor's shapes fixed in `docs/actor-refactor/data_structures.md`;
  the render-child queue's cost isolated from render-wait: the pipe is the tax,
  not pickle, shm is 4–5× — and still only ~0.5% of a cold run, so v1 ships on
  `mp.Queue` behind a transport interface.
- [2026-08-14 — precision, and what it actually flips](docs/learnings/2026-08-14-precision-and-compile.md)
  — the fp16 scoring cast flips 1 of 2943, compile flips 1 of 341, both at
  coin-toss margins; jpeg dilution and the compiled-tower-that-wasn't canary;
  max-autotune is GEMM-gated off this card; `--compile` ships with the
  numeric regime keyed into the embedding cache.
- [2026-08-17 — the cache learned its schema, and the design was reviewed into shape](docs/learnings/2026-08-17-cache-schema-and-design-by-review.md)
  — cache-meta.json and the up_str token (a rename, not a re-embed; the 144
  the walk left behind); map-on-load beats version bumps; and what fourteen
  adversarial passes taught: walk protocols, remove carve-outs, make
  invariants mechanical, guard the clean path; convergence is severity
  falling, not counts.
- [2026-08-17 — camera rotation and the world-fixed fill](docs/learnings/2026-08-17-camera-rotation-and-the-world-fixed-fill.md)
  — the refactor's "rotate into the camera, never the mesh" rule measured and
  reversed (I11): the ambient fill is a world-fixed environment map, so a
  rotated rig lights the model differently — 75/255 on half the pixels under
  the production config. `views` turned a copy instead, at a ~275 ms upload that
  2026-12-22 removed; the caches stay valid, and the roundtrip spike's 1.11× was always measured on this design.

- [2026-08-18 — old against new: the refactor's parity run](docs/learnings/2026-08-18-old-against-new-parity.md)
  — the branch measured against `main` on real runs: every cache key, pose,
  and top-3 ordering matches, and cold single-model runs are byte-identical on
  two of three models. The differences that remain are the renderer's own —
  the same old binary differs from itself by as much (7.0e-03) when a model is
  rendered in company rather than alone, which generalises the pose-cache-state
  entry to any change in the preceding draw sequence.
- [2026-08-18 — the refactored pipeline at scale](docs/learnings/2026-08-18-the-refactored-pipeline-at-scale.md)
  — first real run of the actor architecture: 133 models cold in 6:34, then a
  warm re-run in 12.4 s with a byte-identical CSV and no re-embedding. A
  baseline, not a speedup — but the 32× warm path, the exact 133×16 render
  count and the 1:1:1 rows/embeds/poses are `route()` and invariant 1 holding
  at scale. Tag filtering takes 292 files to 133, so per-model estimates off a
  raw file count run ~2× high.
- [2026-08-18 — the eval rig's tiles are not the old tiles](docs/learnings/2026-08-18-pose-tiles-and-the-draw-sequence-again.md)
  — porting the harnesses onto the render child's own `pose_tiles` changes
  pixels by up to 30/255 on ~1% of them, with geometry, cameras, material and
  framing all identical. The residue is the add/show/hide sequence Filament
  sees, making this the third independent measurement that its output depends
  on the scene's history. It moved no answer: `parser_gate` gives 0/49 picks
  moved and the difference sits inside its own A/A floor.
- [2026-08-18 — the untimed join, and why a missing EGL line is not evidence](docs/learnings/2026-08-18-the-untimed-join-and-the-missing-egl-line.md)
  — a 1-in-17 stall traced by elimination to `child.join()` being untimed on
  the one path that reaches quiescence by *killing* the child rather than
  waiting for it to idle. Two pieces of evidence read as damning and are
  worthless: the progress bar hits 100% at admission, and Open3D's EGL line is
  block-buffered, so its *absence* is a fingerprint of SIGKILL rather than of a
  stall before renderer startup.

- [2026-08-18 — a deferred import charges the caller](docs/learnings/2026-08-18-deferred-imports-charge-the-caller.md)
  — two modules whose docstrings asserted they were light were made heavy by
  the same move: `add_cache_args` charged 836 modules and ~0.9 s of torch to
  every tool that built a parser, and `embed_store` pulled a rendering library
  (+2602) to read `.npy` files. Deferring an import relocates its cost onto
  callers; it removes cost only when the signature already implies the
  dependency, which is why `up_axis_scores(mesh)` may defer open3d and a
  string-returning helper may not. The obvious fix was also the wrong one:
  open3d was 2596 of the 2602 and served exactly one function.

- [The query API, live](docs/learnings/2026-08-19-the-query-api-live.md) —
  2801 models, ready in 16 s, `/query` median **49 ms**. Two SigLIP instances
  fit the 4060 (**4740 of 8188 MiB**), so the server and a classify run
  coexist — unlike ollama, which is a reload thrash rather than a capacity
  problem. The API's top-10 is identical to `test_categories.py`'s, which is
  what `src/query.py` was extracted to guarantee. (~~The API's top-10~~ —
  amended 2026-08-27: the API has no ten-row default any more, and the REPL's
  is a display default it sends away under a floor. The shared *ranking* is
  still one copy, which is what the extraction guaranteed; the two defaults
  were never part of it. See below.)

- [Tri-state pass 2, and the new primary cache](docs/learnings/2026-08-21-tri-state-pass-2-and-embed-cache512.md)
  — the retry split's default flips after three passes each found transient
  failures on the permanent fallthrough; `arbitrated` becomes four-state with
  absence reading as `false` (`bool("rejected") is True` nearly shipped a
  schema that lied on disk); the warm/reload race took three tries because a
  generation counter is one decision per field it guards. embed-cache512
  (SigLIP-2 @512 px, 16 views) becomes the primary cache, and its backfill
  census answers "is the arbiter worth it" for the first time: **1048
  arbitrations, 651 moved the pose — a 62% move rate** on the gated
  population, zero rejections, zero transient failures, zero render errors.

- [Loading SigLIP without the hub](docs/learnings/2026-08-26-loading-siglip-without-the-hub.md)
  — `from_pretrained` on a repo id revalidates etags, so a fully cached model
  still needed the network; the failure was a **per-file 5-retry ladder** over
  files the repo does not even contain, indistinguishable from a wedged
  server, not an error. `src/embedder.py:load_siglip` is now the one load path
  for all five call sites: `local_files_only=True` first, retrying online on
  `OSError` so an unpulled model still downloads. It loads the **processor
  before the model** — a doomed offline attempt otherwise leaves an fp16 copy
  on the 4060 for the whole retry, since the traceback keeps the raising
  frame's locals alive, peaking at two.

- [A default that only became load-bearing later](docs/learnings/2026-08-27-a-default-that-became-load-bearing.md)
  — making `min_score` and `top` compose turned `QueryRequest.top`'s harmless
  ten-row default into a silent cut: on embed-cache512, `fantasy character` at
  floor 0.1 goes **875 rows to 10**, the cut landing in the top 1.4% of a set
  the caller asked to be exhaustive. The default lived in **four** places and
  only one was the schema — `rank()`'s own signature, `show_query`'s, and the
  contract table too. The composition *order* is invisible in the rows (the
  floor set is always a prefix of the sorted order, so the two orders commute
  on the result set — 0 divergences in 20000 tie-forced cases) and observable
  only in `matched`, which is what a contract test has to assert. Both guards
  written for this change were caught by mutation rather than by reading: a
  parity oracle that copies the call it guards tests the copy.

- [fp16 on a CPU](docs/learnings/2026-08-28-fp16-on-a-cpu.md)
  — `load_siglip` asked for fp16 on every device; on a CPU that is **3.7×
  slower** than fp32 (1.14 s vs 0.31 s per so400m text query) and **peaks at
  7.7 GB** converting the fp32 checkpoint, against fp32's 2.8 — enough to OOM
  an 8 GB host before its first query, which model-browser would show as
  `wedged`. fp32 returns identical rankings. The dtype now follows the device.
  Two CPU optimisations measured and declined: int8 dynamic quantisation is
  3× faster again but changes top-1 on 3 of 16 queries and moves `best_z` by
  ±1; loading only the text tower saves nothing, because `from_pretrained`
  mmaps the checkpoint and the vision pages are never touched. embed-cache-test
  (2165 models), 7940HS, `eval/cpu_dtype.py`.
- [What a VLM sees in our renders, and the renderer pilot](docs/learnings/2026-08-29-what-a-vlm-sees-and-the-renderer-pilot.md)
  — asked five Gemini models what one STL is from the production 512 px
  tiles (and the retired 384 px ones — same result): **0/5** got the concept (a crew member with an alien bursting from
  the head); from four 1024 px f3d views, **4/5**, and a camera tool the
  models could call added detail but not identity. GLM-5.3-Flash via
  OpenRouter got it 6/6 across effort levels at a tenth of the price.
  Resolution cannot help SigLIP (512 in, 512 rendered), so a pilot for
  *search* quality was built instead: six render arms (production, tight
  framing, f3d AO, model-browser's three.js chain with AO on/off and white
  rims), two prompt arms, 301 models, a VLM judge. Gotchas: f3d's system
  config forces `up: +Z` for `*.stl` over the command line; model-browser's
  spindle axis is the STL up rotated by `rotateX(−π/2)`. **Result: every
  alternative renderer beats production by +0.015–0.026 nDCG@20 (0.852 →
  0.867–0.878), uniformly and insignificantly** — 6–9 of 12 queries better,
  2–4 worse, one or two rank swaps each; AO on/off, rim colour and
  render-describing prompt templates are all within 0.01. The renderer is
  not where search quality is — and the verdict survives swapping the
  judge for GLM-5.3-Flash (kappa 0.80 with Gemini at 1/20th the cost;
  every arm still beats production, Spearman 0.71). `eval/renderer_pilot/`.

- [Arbiter backends, sheet sizes, presentations and effort](docs/learnings/2026-08-30-arbiter-backends-sheets-presentations-effort.md)
  — could GLM-5.3-Flash replace gemini-3.5-flash as the pose arbiter? On the
  44 labels: gemini at 512 stays unbeaten (43/44, **+4 → 42/44**); GLM low
  is +2 on the sheet and **+3 → 41/44 when shown six captioned images**
  instead of one sheet, at $0.06/run and 3 s median against gemini's $2.7 —
  the measured fallback. Ruled out with numbers: 1024 sheets (both models
  lose), f3d tiles (every model loses 3–7), GLM `max` (loops without
  terminus on flat slabs — 17k-token generations, 2/44 unanswered, tier
  +0), gpt-5.6-luna (net −2, and 56/56 descriptions call the Osteotron a
  dragonborn). Also: temperature 0 through OpenRouter is a distribution and
  pinning the provider does not change it; auto-routed max-effort requests
  hung for 46 min behind OpenRouter's keep-alive heartbeats, so the
  harnesses now pin, cap wall-clock per call, and log provider per call; a
  3-describer panel cannot rescue a model with a systematic prior.

- [The ev2 rebuild](docs/learnings/2026-09-01-the-ev2-rebuild.md)
  — embed-cache512 regenerated from empty under tight framing / ev2 / the
  provenance stack (2026-08-31, ~4 h 52 m): 3,380 models, 1,526 arbiter
  escalations **all answered by gemini-3.5-flash** (944 moved, 582
  confirmed, zero rejected — §8 closed by construction, every judgment
  stamped with its judge), ~$11.5 of Vertex. Tight framing then measured
  live against the archived pre-ev2 embeddings on the pilot's 12 queries,
  one GLM judge for both sides: **0.876 → 0.887 nDCG@20 (+0.012)**, 8/4
  queries better, matching the pilot's +0.015–0.018 prediction in
  direction and order. `eval/renderer_pilot/ev2_check.py`.

- [Elevation rings, finally measured](docs/learnings/2026-09-01-elevation-rings.md)
  — the −20° ring costs **−0.005 nDCG@20** to drop (0.886 → 0.881, GLM
  judge, pilot sample, live embed-cache512) — inside pilot noise, and half
  the tight-framing gain; halving by ring beats halving by azimuth
  (−0.011). A `--elevations 20` rebuild would halve render/embed cost and
  cache size; not acted on. `eval/renderer_pilot/elev_check.py`.


- [Parts, duplicates, and whether SigLIP can see part-ness](docs/learnings/2026-09-03-parts-duplicates-and-the-probe.md)
  — the duplicate census (98 md5-identical groups; 57 DM Stash `75_` scale
  twins the `75mm` tag never met; scale twins invisible to byte-dedupe by
  construction) and `eval/part_probe.py`: zero-shot part-ness over
  embed-cache512's cached embeddings reads ~41% of the corpus as parts at
  ~90% recall, **0%** on handless bodies, 0.4% true character FPs — not too
  wide. Shipped: `"standalone"` tag + anchored `^75_` rule, 3,380 → 3,092
  files. The two-tier flag is the repo issue "Part/accessory handling".


- [The query text budget: characters are not tokens](docs/learnings/2026-09-08-the-query-text-budget.md)
  — `/query`'s 500 on a long text was SigLIP2's 64-position tower reached
  without `truncation`, not a character limit: 60 emoji are 61 tokens, 100 CJK
  characters 101, 500 ASCII characters 97. Fixed by clipping in `embed_raw`, a
  422 naming both numbers, and `text_budget` (**54** = 64 − the templates' 9 −
  1 for re-segmentation at the join) published on `/status`. The counter shares
  the forward's lock: a fast tokenizer is mutable, and unlocked it raised
  `Already borrowed` 117,725 times in 8 s. Issue #5, measured against
  embed-cache512.


- [Widening the labelled set: 49 to 206](docs/learnings/2026-09-09-widening-the-labelled-set.md)
  — the honest scoring population went 20 → 179. **~50% of an unfiltered draw
  cannot carry an up-axis label** (123 parts / 124 models, hand-triaged), and
  the vocabulary's `standalone` catches **0** of them. Two draw-time signals
  measured against that triage: `_L`/`_R`+`part`N takes 40% of parts, a
  lettered family in one folder another 16%, together 52% for 0 of 119 models
  wrongly cut — but a filtered draw still comes back 42% parts. A labeller
  calibrated at 47/48 blind scored ~94% on fresh models with **5 of its 6
  errors inside the proposals it had flagged**. Also: a sprue named `_Kit`, a
  component letter that no rule can see, and the file-vs-scene axis
  translation behind model-browser#8.


- [The pose benchmark on 206 labels](docs/learnings/2026-09-10-the-pose-benchmark-on-206.md)
  — production shape on the widened set: ensemble **183/201 (91%)**,
  **189/201 (94%)** with gemini-3.5-flash, 187/201 with GLM low at ~1/50th the
  cost ($3.42 per 354-call run, measured). The gate fires on 26%, and the
  arbiter is **+12 rescued / −6 broken** — the 44-model set showed +4 and no
  regressions because only 9 of its models were gated. The old holdout turns
  out *pessimistic* (80%), and 7 of the ensemble's 18 errors are min-max
  discarding a correct geometry vote — `geo_floor.py`'s question, now with
  enough n to answer. `pose_baseline.py` is new: the production tiers over any
  label set, because the arbiter harnesses silently filtered to a 44-model
  file.

- [The reclaim set and the arbiter floor](docs/learnings/2026-09-10-the-reclaim-set-and-the-arbiter-floor.md)
  — the labelled set reaches **219**; the 13 new ones are the models an earlier
  part triage *wrongly cut*, so `reclaim` is an error set, not a draw. SigLIP
  scores **46%** on it against 79% pooled, and **both arbiters are a no-op**:
  gemini +0 (11/13), GLM low −1 (10/13), while reading the sheets standalone at
  9/13 and 5/13. Ground truth there never uses `+X`/`-X`/`-Y` and both models
  scatter picks across all three — a guess, not a judgement. The gate fires
  *most* on this set (38%), so it routes the hardest calls to the
  worst-qualified decider. Pooled headline unmoved at **194/214 (91%)**. Also:
  the stem-collision bug was only ever *refused*, never stopped; `merge` wrote
  a path into `stem` and `build_tiles` used it as a filename.

- [geo_floor confirmed at 214](docs/learnings/2026-09-15-geo-floor-confirmed-at-214.md)
  — `GEO_FLOOR_POWER = 2` shipped with cache v3 on 49 models; on 214 it is
  **+6 over pre-v3 (201/214 vs 195/214) while escalating *less*** (18 vs 22),
  monotone in p, and p=99 does no better. **`orig`/`holdout` do not move at
  all** — every gain is in `expand`/`expand2`/`reclaim`, so the 42-model set
  could never have answered this. The gains cluster on flat and near-symmetric
  shapes, the same population where the VLM arbiter was a no-op: a quieter
  wrong input beats a better tie-breaker. Nothing in `src/` changed — this is
  confirmation, not a proposal. Two harness bugs: the backbone was hardcoded to
  the wrong tower (now `common.production_model()`), and the table reported 47
  of 214 models. Third hardcoded-set-list bug in eight days.

- [Jev as a part filter](docs/learnings/2026-09-22-jev-part-judge-on-the-triage.md)
  — names only, no cache, on 304 triage rows (128 parts / 176 models). **On its
  own, Jev is worse than the regex filter at a strict threshold** (47–50 against
  62 parts caught, for one model cut). **OR'd with the regex, it catches 79 of
  128 at the same one model cut**, +17. That threshold was fitted to the rows it
  scores, so +17 is an upper bound until a fresh draw is scored. "Separate
  piece" is the wrong question: saddles, hats and wall sections are separate
  pieces that stand one way up, and the triage kept them. $0.01 per run through
  OpenRouter. The triage labels moved from gitignored `eval/out/` into
  `labels/`.

- [OpenAI's Decisions API as the pose arbiter](docs/learnings/2026-10-10-openai-decisions-api-as-pose-arbiter.md)
  — no embedding cache, on all 219 labels.
  **Rejected: every configuration makes the pipeline worse than no arbiter.**
  On the 201 labels outside `hard` and `reclaim`, Luna scores 167–181 against
  the ensemble's 183 and gemini's 189. As the arbiter on the 50 gated models
  it is −2 at best, against gemini's +6. A `predicate` per cropped tile
  (−11/−16) does worse than a `choice` over the sheet. Confidence does
  separate right from wrong (AUROC 0.85 for `choice`@512), but gating on it
  only reaches 184, one model above the ensemble, at a threshold fitted on the
  rows it scores. It needs a Platform API key; a ChatGPT/Codex login does not
  work. $0.02–0.09 per collection run.

- [Jev as the pose arbiter](docs/learnings/2026-10-20-jev-as-pose-arbiter.md)
  — `jev-1.14.0` with images, no embedding cache, on all 219 labels.
  **OpenRouter drops Jev's image assets without saying so** (290 input tokens
  with or without the image), so image work needs the direct TypeSafe API.
  The best shape is a Choice whose options are the cropped tiles with the
  numerals painted out. It is **+4 as the arbiter and 187/201 on both runs**,
  with no fitted threshold: GLM's score, two short of gemini's 189. Reading a
  numeral off the sheet costs 18 models standalone, and the numerals alone
  double what it breaks. Its rescues and breaks are a subset of gemini's
  (flat slabs and cylinders again), so it is a weaker gemini rather than a
  complement. Not deterministic: 6–8 of 219 answers change between runs.
  $0.07 per collection run.

- [What posing costs, re-measured](docs/learnings/2026-10-22-what-posing-costs.md)
  — five `--instrument` runs of 40 models, scratch caches, arbiter off.
  **`pose-embed` times only the async launch**: the tile forward's GPU wait
  lands at `Poser.on_tile_embeds`'s `.cpu()`, outside every stage, so the
  instrument reports ~130 ms where the real cost is ~620 (measured directly:
  58 + 560 ms). The apparent 10× gain since 2026-08-13 is the tile halving
  plus a sync in the wrong place. Fixed in `drain`, and a rerun reads 676 ms
  with ~1 s left unattributed. Corrected, on a STLLibrary sample at 8 views,
  **posing is ~1.09 s/model against ~1.07 s for the views**, with the iGPU
  child and the 4060 parent near balance. A cold index projects ~1.6 h for
  3,070 files, and the 2026-09-01 warm-pose run's ~47 min over 3,380
  reconciles. **`--compile` is break-even** (~42 s warmup, a few percent
  after). Performance mode: −4.6% on one run each, within noise. The test
  collection understates rendering 3.7×, so measure on the volume.

- [Arbiter confidence](docs/learnings/2026-10-22-arbiter-confidence.md)
  — no embedding cache read; the 201 poolable labels against embed-cache512's
  ensemble via `pose_baseline.json` (183, 50 gated), on the 512 px sheets.
  Gemini 2.5/3.5/3.6, Claude Haiku/Sonnet/Opus 5.5 and GLM-5.3-Flash, asked
  for token logprobs or a self-reported confidence. **Gating a strong
  arbiter on either buys nothing**: a threshold fitted on the scored rows
  adds 0–1 model, because they break only 3–4 gated models. **Logprobs saturate**
  at 1.00 for right and wrong answers alike, and Vertex refuses them for
  3.5/3.6-flash, DeepInfra for GLM. Self-reported confidence ranks (gated
  AUROC 0.63–0.89), and Claude's has the widest spread. **Six separate
  painted-out tiles match or beat the sheet** for every model but GLM
  logprob: gemini-3.5- and 3.6-flash reach +8 and 191/201, against
  production's +6 and 189, at 5.5× the prompt tokens on Gemini 3. One call
  per tile is worse on the 38-model pilot, and 122 s per arbitration for
  3.5-flash.

- [Haiku 5.5 as the pose arbiter](docs/learnings/2026-11-04-haiku-5-5-as-pose-arbiter.md)
  — no embedding cache read; the 201 poolable labels against embed-cache512's
  ensemble via `pose_baseline.json` (183, 50 gated), on the 512 px sheets,
  with production's prompt and no confidence field. **Not a replacement**: +2
  to +4 and 185–187/201 against gemini-3.5-flash's +6 and 189, though that gap
  is near the noise (two runs of one effort differ on 4 of 50). `low`,
  `medium` and `high` all net +4. **`max` does not finish**: 35 calls hit the
  300 s timeout and four models gave up, so sweeps stop at `high`. A large
  step up from old Haiku's −4, and CLI latency is 3.6–5.7 s per call.

- [Jev fused into the ensemble](docs/learnings/2026-11-04-jev-fused-into-the-ensemble.md)
  — embed-cache512's ensemble over the 219 labels and a 1,000-model unlabelled
  sample, STLLibrary. **Fusing `0.35 · log(p + 0.01)` into the ensemble scores
  188–191/201 over ten Jev runs, mean 189.4**, against override's 186.3 and
  gemini's 189, at $0.07 per run against gemini's $6–10 on hard models, where 2.1% of calls
  run away to ~62,900 thinking tokens and take 41% of the bill. **On
  the blind split it loses**: of 24 labelled disagreements, 16 have no upright,
  and on the other 8 gemini is right on 4 and fused Jev on none, so gemini
  stays. Gemini and fused Jev agree on only 53% of 512 gated models, mostly
  because 76–95% of the disagreements are parts. Asked directly, gemini catches
  27/27 triaged parts at 17% false alarms, and Jev 25/27 at 13% with a 0.35
  cutoff; Jev's ambiguity answer needs 0.60–0.75, not 0.5. Confidence sd per
  model is 0.022, and 19 of 219 answers change over ten runs.

- [Preprocessing by lookup table](docs/learnings/2026-12-22-preprocessing-by-lookup-table.md)
  — scratch caches, arbiter off, local NVMe, `performance`. At native size the SigLIP
  processor is a function of one byte, so `embedder.Preprocessor` looks it up
  on the 4060: **1.07× end to end** on `sample60`, 1.06× on `lib120`, and every
  vector byte-identical, `--compile` included. Two traps for the next A/B:
  `--compile` does not reproduce itself across processes, and a faster parent
  changes the child's draw order, so Filament's pixels move on their own.

- [One upload and an exact fit](docs/learnings/2026-12-22-one-upload-and-an-exact-fit.md)
  — `sample60`, `lib120` and the renderer pilot, local NVMe, against
  embed-cache512. `views` turns the pose pass's upload instead of making a
  second one, and fits over every vertex. **Render child 676 → 380 ms/model**
  (`sample60`, performance), nothing end to end while the 4060 binds, and
  1.52× with a small tower standing in for a cheap parent. Vectors move by
  about what main moves them on its own, pilot nDCG@20 0.8793 against 0.8785
  re-rendered and 0.8801 stored, labels 185/201 against 186 (one tie), so **no cache version bump**. Open3D's default
  far plane remembers earlier meshes and drops cast shadows; a fixed one stops
  that but **does not lower the reverse-order floor**, mostly dither stepped once
  per frame. The first frame of a process also leaves a mark on the shadows, so
  turning post-processing off is not enough to make renders repeatable.

- [Keeping both sides fed](docs/learnings/2026-12-22-keeping-both-sides-fed.md)
  — scratch caches, local STLs on NVMe, arbiter off. **Cold indexing 1.31x
  (60 files, 1.39 to 1.06 s/model) and 1.26-1.30x (110 files) from scheduling
  alone**: a drain that waits once and goes back to admission, `WINDOW` 6, and
  two SigLIP forwards in flight (1.13x of it). Less where meshes are heavy and the
  render child is the limit. Files retire a window at a time,
  so a speed read over a fraction of a cohort is wrong by up to 5%. What a dead
  child and a Ctrl-C do with forwards running, the memory six pinned meshes
  cost, and why a child that stops mid-message used to hang the parent. `Done`
  scores in fp32 on the CPU, `--instrument` gained
  `gpu-wait`, and `pose-embed` no longer includes the forward.

- [Only tile the ups that can win](docs/learnings/2026-12-22-only-tile-the-ups-that-can-win.md)
  — whole-checkout runs into scratch caches, internal NVMe, `performance`
  profile, arbiter off. **A cold index runs 1.72× faster on sample60 and 1.57×
  on lib120**: geometry decides alone when it leads clearly, otherwise +Z, +Y
  and what geometry argues for get one tile at 384 px, and the rest only when
  that vote is unsure. 190/201 on the poolable labels against main's 185
  (+6 −1, p = 0.13, constants chosen on the same rows; 190 against 187 on a
  second draw of the renders), rare axes 3/5 on both.
  **Off the labels it is a tie**: a blind look at 78 moved picks went 20–20,
  with 37 parts that have no upright. nDCG@20 unchanged.
  Fewer models fall under the gate (17 against 37), but 6 wrong picks sit above
  it against 4. Existing v4 poses stay answered. Margins no longer repeat
  exactly between runs, and 2 of 110 near-tied picks flipped.

- [Views through the 384 px tower](docs/learnings/2026-12-23-views-through-the-384-tower.md)
  — `--model google/siglip2-so400m-patch16-512+p16-384-h1` embeds views with
  the cheaper checkpoint and maps them into the 512 space with a linear head.
  Views 478 to 215 ms per model; **1.14x end to end on `lib120`, 1.20x on
  `sample60`, and 1.17x and 1.16x under `--compile`, as embed-cache512 runs**
  (internal NVMe, `balanced`, arbiter off). Against embed-cache512
  search is level within noise (pilot nDCG@20 0.872 against 0.881, a fresh
  render 0.879), and old and new vectors can share a cache: text search shows no
  bias, `/similar` finds new models from new ones about a tenth too often there, and
  from old ones 13% too rarely on embed-cache-test. **The best held-out cosine gave
  a worse head for mixing**: a regression's vectors are too alike and crowd
  `/similar`, until the offset is shifted to match the target's mean length on
  held-out models. The front view changes for 30%.

- [Our own Filament module](docs/learnings/2026-12-22-our-own-filament-module.md)
  — no cache read; `sample60`, `lib120` and the 602-file local library, 8 views
  at 512 px. **The render child goes from 917 to 257 ms a model under load**
  (`lib120`, balanced, one run each, stacked on the one-upload change), the whole
  run only 1.11x because the 4060 binds, and 1.27x once merged with the changes
  that speed the parent up. Views differ from Open3D's by a median
  1.8e-06, against 6.8e-04 for the same renderer in another order; geometry
  scores are bit-identical on 602/602. Why order matters: Filament's dithering
  draws from one generator per engine, once a frame.

- [Skipping blank patches](docs/learnings/2026-12-23-skipping-blank-patches.md)
  — `+p16-384-k352-h1` runs the same 384 px tower on at least 352 of 576 patches,
  with a head refitted on that: every patch that shows the mesh, then blank ones
  at the positions where the tower parks global state. View forward 210 to 128 ms
  per model; **1.08x end to end over `+p16-384-h1` on `sample60`, 1.03x on
  `lib120`** (internal NVMe, `balanced`, arbiter off), but slower than it with
  `--compile` under about 130 to 190 new models, for a longer compile. Against
  embed-cache512, search and mixing are level with `+p16-384-h1` within noise
  (pilot nDCG@20 0.867 against 0.872). **A fixed number of blanks costs the thin models most;
  a floor on the patches kept in all gives it back.**

- [Seven indexing changes together](docs/learnings/2026-12-23-the-index-5x-stack.md)
  — `lib120`, internal NVMe, `balanced`, arbiter off, cold scratch caches. **The
  whole stack indexes 6.2–6.6x faster than 9f63610 with `+p16-384-k352-h1`, and
  4.7–4.9x with `+p16-384-h1`**; a short `--compile` run gains 4.6x, because the
  compile costs 11 s each time. Labels 190/201 against 185, pilot nDCG@20 0.856
  against 0.867 (0.867 against 0.875 with unjudged results dropped), from twelve
  queries a vision model judged and no person did.

## Evergreen notes

- [Queries and filters](docs/learnings/queries-and-filters.md) — open-set
  "not in the collection" detection; filter gotchas.
- [Workflow](docs/learnings/workflow.md) — REPL affordances, repo hygiene,
  environment and tooling.
