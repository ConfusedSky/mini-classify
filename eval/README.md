# eval/

Measurement harnesses for the up-axis pipeline. These are the scripts that
produced the numbers in `LEARNINGS.md`; they are exploratory quality, kept so
the measurements can be reproduced or extended rather than re-derived.

## What "measures the real code path" means here

It used to mean less than it sounded like, so it is worth stating exactly.
As of 2026-08-18 (the eval-debt cleanup):

* **The pixels are production's.** Every render below goes through
  `eval/rig.py`, which builds a real `src.messages.RenderConfig` and a real
  `src.renderer.Renderer`. Pose tiles are `Renderer.pose_tiles`, the call the
  render child makes; classification views are `Renderer.views`, the
  rotated-copy path I11 settled. Meshes load through `src.loader.get`, numpy
  STL parser and all.
* **The embeddings are production's.** Every embed goes through
  `src.embedder.Embedder`, the same instance that would run in the pipeline.
  `tests/test_embedder.py`'s GPU test pins `rig.embed` bitwise against
  `Embedder.embed_tiles`/`embed_views`, so this is a checked claim, not a
  comment.
* **The maths is production's.** `src/pose.py` is imported, never
  reimplemented — `up_axis_scores`, `rank_up_scores`, `combine_up`,
  `needs_arbiter_margin`, `upright_scores`, `make_contact_sheet`.
* **The pose tiles are not, since 2026-12-22, for a tower with a
  `pose.TileRecipe`.** Production then renders only the ups that can win, one
  azimuth each, reads them at 384 px and votes with `combine_tiled`, going back
  for the rest when unsure. The pose harnesses below still sweep six ups × two
  azimuths into `combine_up`, which is what a tower without a recipe gets.
  `pose_recipe.py` scores the pruned vote; to score what ships, run the CLI and
  read its cache with `compare_index_runs.py`.
* **The scheduling is not, and a harness result never speaks to it.**
  Production runs the Poser / Renderer / Embedder as actors across a process
  boundary (`src/driver.py`), with a pose cache, an admission window and an
  arbiter that parks files. A harness composes the same calls in one process,
  in one thread, in a loop. So a harness number is a statement about the
  ensemble, the probes, the gate and the pixels — never about ordering,
  queueing or caching. `overlap_spike.py` and `ipc_spike.py` are the
  exceptions that measure scheduling, and they build their own processes to
  do it.

What changed to make that true: the harnesses used to import `classify_stls`'
`make_renderer`, `render_up_candidate_grid`, `render_up_candidate_tiles`,
`render_views`, `resolve_up` and `embed_images` — a single-process
re-arrangement of the same maths kept in the CLI *for them*, which had
measurably drifted from what shipped. `eval/rig.py` replaced it with the
production objects; those six (plus `_shoot`/`_upload`) were deleted from
`classify_stls.py` in phase 2 (2026-08-18) and no longer exist anywhere.

**No harness imports `classify_stls` at all now.** What they used to reach for
through it, they import from the module that owns it:

| was | is |
|---|---|
| `classify_stls.add_cache_args` / `apply_run_params` / `cache_root` / `cache_key` / `load_file_list` / `embeds_dir` / `renders_dir` / `render_index` / `load_run_params` | `src.cachedir` |
| `classify_stls.render_key` / `DEFAULT_ELEVATIONS` / `cache_key_from_identity` | `src.identity` |
| `classify_stls.as_tensor` / `embed_raw` / `embed_texts` | `src.embedder` |
| `classify_stls.pool_sims` | `src.query` (via `src.done` until 2026-08-19) |
| `classify_stls.RENDER_FORMATS` and the camera/light constants | `src.renderer` |
| `classify_stls.view_angles` / `rotation_to_z_up` | `src.pose` (via `src.renderer` until 2026-08-19) |
| `classify_stls.read_binary_stl` / `load_mesh` | `src.loader` (`read_binary_stl`, `get`) |
| `classify_stls.view_config` | `src.cachedir` |

The point of the table is that each of those names has exactly one home, and a
harness now names it. `classify_stls.py` imports from these modules like any
other consumer and exports nothing.

Two harness-only dependencies are worth knowing about, because both point at
something production no longer has:

* `common.ask_gemma` calls `pose._ask_ollama`, a **private** function for a
  backend production retired — `src/arbiter.py` ships gemini and claude. It
  exists so `gauntlet.py`'s recorded gemma column can be re-run. Never run it
  beside SigLIP (see "Watch out").
* `rig.embed_probe_texts` calls `Embedder._embed_raw`, also private, because
  the Embedder carries production's four prompt banks and no way to ask for a
  fifth. `pose_probe_sweep.py` needs arbitrary wordings; reaching for one
  private beats keeping a second text forward for it to measure.

## Rules of the road

* A rig draws with whatever scene production would: the Filament module when it
  is built, Open3D when not. A harness that pokes at Open3D's scene itself sets
  `MINI_RENDERER=open3d` (`render_determinism.py`, `views_camera_rotation.py`).
* `eval/rig.py` holds every `OffscreenRenderer` for the process lifetime and
  **never destroys one** — Filament aborts from that destructor (CLAUDE.md).
  A script that renders must end with `rig.exit_without_teardown()`, not by
  falling off the end of `main()`. `views_camera_rotation.py` is the worked
  example.
* Ground truth is `../labels/up_axis_labels.json`, loaded through
  `common.load_labels()` — never re-derived from a random sample index,
  because the directory walk grew 509 → 602 files mid-session and the same
  seed no longer draws the same models. The one script that samples a walk
  file, `pose_label_sheets.py`, scores nothing: it exists to reach models the
  labels do not cover.
* `src/pose.py` is `from src import pose`; a bare `import pose` will not
  resolve.
* Scratch output (renders, contact sheets, prediction dumps) goes to
  `eval/out/`, which is gitignored. Set `EVAL_OUT` to keep runs apart.

## The plumbing

| file | what it is |
|---|---|
| `rig.py` | The adapter. `rig(size, views, elevations)` → a cached, never-destroyed `Renderer`; `load`/`as_loaded` → `LoadedMesh`; `pose_tiles`/`pose_sheet_tiles`/`views` → the production render calls; `embedder`/`embed`/`embed_probe_texts` → the production `Embedder`; `exit_without_teardown` → the mandatory exit. Every function is a handful of lines of plumbing over a production call — if a harness wants behaviour production lacks, that is a finding, not a branch in here. Note the type change from the old CLI helpers: renders come back as `np.ndarray`, so anything that saves one needs `Image.fromarray`. |
| `common.py` | Labels (`load_labels`, `collection_root`), scoring helpers, the VLM callers (`ask_claude`, `ask_gemma`), and the three cached render sets every scorer reads: `build_tiles` (6 up-candidate tiles + geometry per label), `build_sheets` (contact sheets at a given thumb size), `build_orbit_tiles` (24 tiles, 6 ups × 4 azimuths — the rotate-the-mesh pixels every published azimuth number was measured on; **not** the pose tiles, see `tile_count.py --compare`). |

A harness that wants **cached** embeddings rather than fresh renders should
not open the load preamble by hand — `src/collection.py` is that preamble,
and `src/query.py` is the scoring:

| want | reach for |
|---|---|
| render or embed something now | `rig.py` (builds the production `Renderer`/`Embedder`) |
| the whole collection's cached vectors, its files, poses and scope filtering | `src.collection.Collection.load(args)` |
| pooling, robust z, ranking | `src.query` — `score`, `pool_sims`, `robust_z`, `rank` |
| just the `.npy` matrix | `src.embed_store.load_embedding_matrix` |

`Collection` costs no torch and no open3d, so a harness that only reads
cached vectors stays as cheap as `cluster_models.py` is. Both it and
`src/query.py` exist because the REPL and the query API needed the same
formulas; a third copy in a harness is the thing they were extracted to
prevent.

## The scripts

| script | what it answers |
|---|---|
| `pose_probe_sweep.py` | Which upright/toppled probe **wording** picks the right up-candidate tile, on the labelled set, with pixels and combination frozen — SigLIP alone and ensembled. `production` is a row, so the shipping answer is always the baseline. Takes `--models a,b`, which is how to attack OPEN_QUESTIONS' "would a much smaller tower do for pose?": `UPRIGHT_PROMPTS`/`TOPPLED_PROMPTS` were tuned for so400m, so a smaller tower must be read against *its own* best wording. The labelled half of the retired `siglip_up.py`. |
| `pose_label_sheets.py` | Contact sheets for models nobody has labelled yet — the input to widening the labelled set (OPEN_QUESTIONS' root bottleneck: 49 models, 5 hand-picked as hard, an honest holdout of 20). Samples a cache's walk file, renders the six tiles through `Renderer.pose_tiles`, writes one sheet per model plus an `index.json` with geometry's pick and the cached pose to speed hand-labelling. Walk file, cache dir, count and seed are all arguments — the hardcoded walk path is why the original stopped running. Deliberately does **not** call `load_labels()`. |
| `gold_upright.py` | Renders every label in the orientation it asserts — `Renderer.views` at the labelled up, 3 azimuths — into one self-contained HTML page, so the ground truth itself can be eyeballed. This is how you check a new label before trusting a number measured against it. `--html` rebuilds the page from existing renders. |
| `parser_gate.py` | Does the numpy STL parser change pose decisions on the labelled set? Runs the production pose path with only the loader changed, composing the three tiers in the harness out of the same `src/pose.py` functions the Poser calls, over `Renderer.pose_tiles` pixels and `Embedder` embeddings. Reports an **A/A control** beside the A/B: one shared renderer carries scene state, so zero variables changed still moves margins, and no margin-level claim here is attributable without that floor printed beside it. The same renderer nondeterminism `render_determinism.py` later isolated to Filament's post-processing. The only label-level gate on the STL loader. |
| `tile_count.py` | Scores the ensemble at `UP_TILE_AZIMUTHS` 4 / 2 / 1 — the tile count `pose-embed` is proportional to (24 / 12 / 6). Drives `Renderer.pose_tiles(..., n_az=...)`; that parameter exists for this harness, so the sweep sweeps the production call rather than a copy. Checks the azimuth subset against `view_angles` instead of assuming it, replays recorded arbiter answers through the production margin gate, and takes `--source production` to score the pose tiles' own pixels rather than `common.build_orbit_tiles`' cached orbit tiles. On production pixels `n_az=2` changes no pick on 43 labels; `n_az=1` costs 2 of 40 and doubles arbiter firing. `--compare` reports how far the two pixel sources move the answer — and that the `orbit384x4` cache is stale for 39 of 43. |
| `fit_view_head.py` | Fits the head behind a view recipe (`identity.VIEW_RECIPES`). `features` renders an even sample of a cache's collection through `rig.views` and embeds the same arrays with both towers, resumable in sittings; `drop` embeds the kept pixels again without most blank patches, one directory per amount left in; `fit` picks the ridge strength by held-out cosine, whole kits held out, and writes `src/weights/<recipe>.safetensors`. **Rerun it, under a new recipe name, whenever the view pixels change**; its docstring says which changes count. |
| `view_head_quality.py` | Does a recipe search like the vectors it stands in for, and can both share a cache? From `fit_view_head.py`'s saved features: nDCG@20 on the renderer pilot, nDCG over the file-name labels in `name_queries.py`, top-10 overlap, `min_score` flips, probe margins, and old/new bias, both half and half and as a few new models in the full index, each beside the same tower on a fresh render. `--against` scores a second recipe and the first against it. No GPU. |
| `backbone_sweep.py` | Crosses SigLIP vision towers with the **source** render size of the up-candidate tiles (384/512/1024/2048), probes and combination frozen, re-embedding identical pixels. One `Embedder` per tower, so "probes frozen" is structural — the banks come off the tower with it. `siglip2-so400m-patch16-512` is worth +1 of 44 on accuracy but is identical at every source size, where `patch14-384` flips three models on render size alone — see LEARNINGS. Reports `orig`/`holdout`/`hard` separately and prints the label composition it ran on. |
| `geo_floor.py` | Tests scaling geometry's vote by how much print-base evidence it actually has (`w = min(1, best/floor)**p`) against the pre-v3 unweighted min-max. **Answered 2026-09-15 on 214 models: the shipped `GEO_FLOOR_POWER = 2` is +6 over pre-v3 (201/214 vs 195/214) and escalates less (18 vs 22), monotone in p, and a hard switch does no better.** On the 49 models it was first asked against it fixed one model and `orig`/`holdout` still do not move — every gain is in the newer sets. Rows are derived from the label file and the backbone from the cache's run-params, after a run that scored `patch14-384` against an `embed-cache512` built with `patch16-512` and reported 47 of 214 models. Distinct from the absolute-scaled scheme in the retired `ensemble.py`, which replaced min-max and lost. LEARNINGS 2026-09-15. |
| `pose_recipe.py` | Calibrates and checks a `pose.TileRecipe`: prints the median SigLIP range a tower gives at `--px`, scores the pruned vote against the six-way sweep on the poolable up-axis labels, then moves each constant to show how flat the result is around it. Start here to give another tower a recipe. `--answers` replays an arbiter's recorded sheet answers over the gate; it never makes a call. The vote only, one mesh at a time: `compare_index_runs.py` is the check on a real run. |
| `compare_index_runs.py` | What a change did to the caches a **real CLI run** writes: pose picks moved, accuracy on whatever up-axis labels the files include (per set, and wrong picks above the gate), and view-embedding drift over the models whose pose did not move. Takes any number of cache directories over the same files; give it a second run of the reference checkout, because that gap is the floor. `--pilot` adds nDCG@20 on the renderer pilot from cached judgments and never asks a judge. |
| `pose_baseline.py` | The production pose tiers over **any** label set — geometry, SigLIP, the min-max ensemble, the margin and whether the gate fires — written as the input the arbiter harnesses score against (`--baselines`). Also writes each model's per-axis `geo_scores` and `siglip_scores`, the two vectors `pose.combine_up` fuses, which `jev_fusion.py` reads. Exists because `load_baselines()` reads a 44-model file and both VLM harnesses filter to it, so a 206-label run scored 44 and ignored 162. Reads its backbone from the cache's run-params, not `rig.embedder()`'s default, which is a *different* tower and moves low-margin picks. LEARNINGS 2026-09-10. |
| `gauntlet.py` | Runs one label set (`--set hard`/`orig`/`holdout`/`all`) through every method at once — geometry, both backbones at every render size, and every arbiter (gemma, haiku, sonnet, three Gemini) at both sheet sizes — as a per-model table. Needs `ollama serve` for the gemma row and gcloud ADC for Gemini; it skips what it cannot reach. A *per-model* instrument, not an accuracy measurement. |
| `renderer_pilot/` | Does the renderer move SigLIP **search** quality? Six render arms × two prompt arms × 12 queries over 301 models of embed-cache512, judged by a VLM (gemini-3.6-flash, cross-checked by GLM-5.3-Flash, κ 0.80): every alternative beats production by +0.015–0.026 nDCG@20, uniformly and within noise. Own README. LEARNINGS 2026-08-29. |
| `pose_label_calibration.py` | What is a labeller's proposal worth? Renders the **already-labelled** models as the same six-tile sheets the arbiter sees, into a manifest carrying no label and no geometry column, with the answers written to a separate `truth.json` that only `--score` opens. Run before letting anyone's proposals seed a labelling page — the arbiter tables put gemini-3.5-flash at 43/44 and haiku at 20/44 on these same sheets, so "a model looked at it" is not a quality claim. LEARNINGS 2026-09-09. |
| `pose_label_expand.py` | Widens the labelled set: samples the walk excluding every path already labelled (and, with `--exclude`, an earlier batch), renders six-tile sheets, builds the labelling page, and merges confirmed picks into `../labels/up_axis_labels.json` under a new set name. Two page modes because the questions cost their reader differently — `--triage` asks only *model or loose part?* (**half** of an unfiltered draw, measured), then the axis pass runs over what survives with a proposal pre-selected; a proposal the labeller flagged is shown with nothing selected. `LIKELY_PART` and `lettered_family` skip likely parts at draw time (`--all-shapes` disables), and a page re-applies both — plus the collection vocabulary — to a batch drawn before they existed. What lands in the labels file is what the human pressed. `--mode {axis,parts,triage}` picks the question and `--note` prints a banner above the cards, for a pass that reads `u` differently or carries a convention. **Picks, proposals and seeds key on path, never stem** — six stems in one draw named two files each, and 161 models returned 154 answers; stem keys are read only as a fallback for exports written before that fix, and `merge` refuses a stem that is ambiguous in the draw. Each page exports `confirmed-<mode>-<batch>.json` carrying its own `run` field, because four passes downloading one filename are indistinguishable once saved. A manifest may carry a `note` that becomes the set's description, for a set that is not a random draw. LEARNINGS 2026-09-09, 2026-09-10. |
| `part_judge.py` | Model or loose part, from the name alone: `pose_label_expand`'s `LIKELY_PART`/`lettered_family` against Jev (`--backend jev`, two Nouls and a Choice per file) or any OpenRouter chat model, scored on `common.load_triage()`. Each judge sees the file's folders, its stem and its folder's other stems from the triage draws' walk. Splits the unfiltered draws from `label_expand3`, whose parts the regex missed by construction. Answers dump to `out/part_judge-<tag>.json`; `--reuse` rescores without calling. Needs `OPENROUTER_API_KEY`. LEARNINGS 2026-09-22. |
| `part_probe.py` | Can SigLIP see part-ness? Zero-shot complete-model vs part/accessory margins over the cached embeddings — no rendering, one text embed and a matmul. Structural pseudo-label cohorts (Standalone-Weapons dirs, `_L`/`_R` stems, Environment trees, DM Stash `*Body*`); prints the cohort table, floor sweep and the boundary models. On embed-cache512: ~90% part recall at 0% on handless bodies and 0.4% true character FPs. LEARNINGS 2026-09-03. |
| `text_tokens.py` | Characters vs tokens for `/query`'s text budget (issue #5) — the figures `surface.md` and `src/api.py` cite, where they can be re-run instead of re-typed. Needs only the processor and config from the local HF cache, no weights and no GPU; derives the budget through `query_budget` rather than restating it. Exists because a relayed "100 CJK characters are 52 tokens" was measured from a *spaced* sample and put a query that raises inside a budget it is nearly twice: unspaced, the filer's own case, 100 ideographs are 101 tokens. LEARNINGS 2026-09-08. |
| `renderer_pilot/elev_check.py` | Is the −20° elevation ring earning its half of the cache? Re-ranks the pilot's 12 queries from the live embed-cache512 rows under view subsets sliced from the cached matrix — 16v, each ring alone, alternate azimuths — same GLM judge, delta-judging only newly surfaced pairs. Dropping the −20° ring costs −0.005 nDCG@20, inside pilot noise; halving by azimuth is worse (−0.011). LEARNINGS 2026-09-01, "Elevation rings, finally measured". |
| `glm_vlm.py` | `gemini_vlm.py` for any OpenRouter vision model (`OR_MODEL`, `OR_TAG`, `OR_PROVIDER` pin, `OR_DEADLINE`): same 44 labels, same sheets, same tables. GLM-5.3-Flash low is +2 as the arbiter tier at $0.02/run; max effort loops on ambiguous shapes; gpt-5.6-luna is net −2. LEARNINGS 2026-08-30. |
| `decisions_vlm.py` | The arbiter through a decision model, either OpenAI's Decisions API (`gpt-6-luna`) or TypeSafe's Jev with images. It is scored with `gemini_vlm.py`'s tables on the published models, or on any label set with `--baselines` (as in `glm_vlm.py`). Luna modes: `choice` (one `choice` over the sheet's tiles) and `predicate` ("upright?" per cropped tile). Jev modes: `jev-sheet`, `jev-noul`, `jev-tiles` (the tiles as Choice options) and `jev-tiles-clean` (`jev-tiles` with the numerals painted out, the best). Keeps per-model confidence and prints a calibration table (AUROC, gated arbiter tier). Output goes to `out/decisions_<mode>.json`, and `--report-only` rescores from it. Luna needs a Platform key in `~/.config/openai/key`. Jev needs a TypeSafe key in `~/.config/typesafe/key`, because OpenRouter drops image assets. LEARNINGS 2026-10-10, 2026-10-20. |
| `arbiter_confidence.py` | Does an LLM arbiter's confidence say when it is wrong? Gemini (3.5/3.6/2.5 flash, 2.5 pro), GLM-5.3-Flash and Claude (haiku/sonnet/opus 5.5) × two confidence arms — `logprob` (answer-token probability, production prompt unchanged) and `self` (a `confidence` field in the schema) — × three presentations: the production 512 sheet, six captioned tiles in one call (`solo`, numerals painted out), and one upright yes/no call per tile (`tile`). Logprobs exist only on gemini-2.5-* (Vertex 400s on 3.5/3.6 flash) and on GLM via Parasail (DeepInfra, production's pin, returns none), so both GLM arms are pinned to Parasail. Claude runs through `claude -p` on the subscription, settings and tools off. Labels and the ensemble baseline come from `out/pose_baseline.json`; `--labels published/poolable/gated`. Answers go to `out/arbiter_confidence-<tag>.json`, a rerun skips anything answered under any tag, and the report merges them all (accuracy, arbiter-tier net, AUROC, `ties` for saturated per-tile logprobs). The default `--labels published` is the 38-model pilot; the full run was `--labels poolable --present sheet,solo`. `--arms plain` asks the production prompt with no confidence, and a Claude model may carry `@<effort>` as its own cell, as in `claude-haiku-5-5@low`. Stop effort sweeps at `high`: `max` loops past the 300 s timeout, 30 minutes per stuck model. LEARNINGS 2026-10-22, 2026-11-04. |
| `jev_fusion.py` | Jev's per-tile probabilities as a third ensemble vote, swept over `w`, with held-out scores. Reads `out/pose_baseline_scores.json` (`pose_baseline.py --out`) and saved `jev-tiles-clean` runs, so no API calls. LEARNINGS 2026-11-04. |
| `jev_determinism.py` | Spread of Jev's confidence and answers across every saved `jev-tiles-clean` run on the 219 labels, and each run's standalone, override and fused scores. LEARNINGS 2026-11-04. |
| `arbiter_agreement.py` | Gemini against fused Jev on a random unlabelled draw from embed-cache512's pose cache: renders tiles, runs the gate, calls both on gated models, and reports agreement, latency and tokens. Needs the volume mounted. LEARNINGS 2026-11-04. |
| `model_traits.py` | Asks Jev and gemini whether a model's up axis is ambiguous and whether it is a part, from `arbiter_agreement.py`'s sheets. Nothing in `src/` reads the answers. `--limit` is the smoke run. LEARNINGS 2026-11-04. |
| `trait_thresholds.py` | Sweeps a cutoff per question over `model_traits.py`'s saved Jev answers, against the triage and gemini. No API calls. LEARNINGS 2026-11-04. |
| `gemini_thinking_drift.py` | Reruns production's prompt on fresh draws from the labels and the gated sample, and compares thinking tokens with the saved runs. LEARNINGS 2026-11-04. |
| `arbiter_split_page.py` | The blind labelling page over disagreements Jev calls neither part nor ambiguous, and `--score` to score `labels/arbiter_split.json`. LEARNINGS 2026-11-04. |
| `f3d_arbiter.py` | The arbiter on **f3d** tiles instead of the production Open3D tiles, crossed with presentation: numbered contact sheet ("grid") vs six captioned images ("solo"), 256/512/1024, gemini-3.5-flash and an OpenRouter model. f3d tiles cost every model 3–7 of 44; solo helps GLM (+3) and not gemini. |
| `o3d_solo.py` | The cell f3d_arbiter leaves open: production tiles presented solo. GLM low solo@512 is +3 → 41/44 at $0.06/run, one short of production gemini. Renders the tiles once via `rig.pose_sheet_tiles`. |
| `description_panel/` | Free-text description of one model under panels (temperature vs viewset diversity), effort, renderer, and 20× repeats at temperature 0. Own README. |
| `gemini_vlm.py` | Runs the arbiter prompt through Gemini (3.5-flash / 2.5-flash / 2.5-pro) on Vertex AI, at both sheet sizes, and scores them beside the gemma/haiku/sonnet numbers. Also reports measured per-call tokens, latency, and $ per full-collection run. Self-contained: it builds its own sheets through `common.build_sheets` and reads the published predictions from `results-2026-08-12.json`. `--report-only` re-prints the tables from the last run's JSON. Auth is gcloud ADC. |
| `gemini_sheet_fill.py` | Does the arbiter care that a sub-512 tile sits *padded* inside a 512 px sheet cell? Three presentations of the same six tiles — `padded-384`, `filled-384` (upscaled to the cell, adding no detail), `native-512` — through one Gemini model. The measured half of the "the sheet only scales the cell, never the tile" note below. |
| `capture_vertex_verdicts.py` | The tri-state pass-2 pre-ship check (docs/archive/tri-state-pass-2.md §C2): captures gemini-3.5-flash's real refusal envelopes — a `maxOutputTokens: 1` MAX_TOKENS body and a strict-safety SAFETY block — and reports what `_ask_gemini`'s 200-body split classifies each as. Two paid calls; raw bodies to `eval/out/vertex-verdicts/`, with the shapes pinned durably in `tests/test_pose.py::test_the_captured_vertex_envelopes_classify_as_designed`. Found MAX_TOKENS arrives with `parts: [{"text": ""}]` (the unparseable lane), not the documented no-parts husk. Auth is gcloud ADC. |
| `backbone_memory.py` | VRAM per SigLIP tower: params, image tokens, resident weights, peak allocated at a given batch, measured on the production `Embedder` load (fp16 — the `--dtype` sweep went with the copy). The weights row carries the four prompt banks on top of the parameters, identically in both rows. Run it with the GPU idle — `ollama` holding gemma4:26b (6.8 GB) makes every figure meaningless. |
| `views_camera_rotation.py` | I11: must `renderer.views` carry the up-rotation in the camera or in the mesh? Three paths per model × candidate up (the camera trick, `Renderer.views`, and a `mesh.rotate` reference), under three arms — post-processing off (byte-stable renders, the real test), indirect light off (attribution), and the production config (scale). The camera trick **fails**: max 75/255 on 53.7% of pixels against a 2/255 repeat floor, because the ambient fill is a world-fixed environment map this Open3D build cannot rotate. The `views` of that day, a rotated copy at the reference's framing, was byte-identical to it on 16/18 cases and matched its own repeat noise on the other 2; `views` has since moved to a tight fit, so that arm no longer compares like with like. See LEARNINGS, "camera rotation and the world-fixed fill". |
| `render_drift.py` | How far does a renderer change move the embeddings, against how far main moves them on its own? `capture` runs once per checkout, `compare` gives view drift, pose picks and label accuracy, `pilot` scores nDCG@20 against embed-cache512 on judgments already cached (it never asks a judge). Always read an A/B against a `--reverse` capture. LEARNINGS 2026-12-22. |
| `draw_history.py` | What in the draw history does a render depend on: which meshes came before, how many frames, or the first frame alone? One process per arm, pixels and vectors. LEARNINGS 2026-12-22. |
| `render_determinism.py` | Which stage makes pose resolution nondeterministic (review U2), and whether the post-processing toggle fixes it (V1). Isolation: **Filament** — ~43% of pixels move on every repeat, the tower is bit-deterministic on identical tensors, and one tight-margin model flips its up *pick* between identical passes. The fix, run as arms per real model: `set_post_processing(False)` alone gives **7/7 byte-identical renders and 0.00 margin spread** after one throwaway frame (`noaa` unnecessary). The one-time cost: margins shift median 1.3e-01 / max 3.5e-01, and the toggle removes tone mapping wholesale, so the stable render is a much darker image. Both cache version bumps plus an accuracy re-read on the new-look pixels. Needs the census from `compile_pose_flips.py`. |
| `compile_pose_flips.py` | The pose-side answer to review R1, bounded per T2: an eager **census** of live margins over all 2799 pose-cached models (reused from `out/pose_live_margins.json`), then compile-vs-eager on the 197 whose *live* margins sit within 0.022 of the 0.45 gate or of 0. **0 gate flips** in the 49 still in-band at compare time (rule-of-three ≈ 6% per in-band model, ~107 in-band collection-wide); **4 up flips**, all at margins ≤ 4.1e-03 — ties. Margin deltas median 1.5e-03, max 1.5e-02; the ~20× pose-vs-category amplification (`combine_up`'s min-max) stands. The census's side findings outweigh the bound: cached margins drifted median **0.119** (p90 0.354) from live under the unbumped `POSE_CACHE_VERSION`; run-to-run noise (median 2.66e-02) is **18× the compile delta** and exceeds the largest compile delta anywhere on 123 of 197 models; and the in-band population is a range (107/133/385), not a point. |
| `compile_flips.py` | What torch.compile actually flips on the *category* side: pushes each model's 16 saved production views through eager and compiled SigLIP as identical preprocessed tensors (compile the *bound method* — wrapping the model silently stays eager), scores both, reports flips by name. On the 241 worst-margin models plus 100 control: **1 flip**, at a 4.3e-06 margin between overlapping categories; drift median 7.3e-04, max 3.1e-03. Even among the 44 models with margins below the drift, one flipped — direction matters, not just magnitude. Jpeg dilution is real: the flipped model's cached margin was 1.7e-03, its jpg margin 4.3e-06. |
| `score_precision.py` | Did the fp16 cast `Done` scored with until 2026-12-22 (cached fp32 embeddings → fp16 for the GPU matmul; it scores in fp32 on the CPU now) flip any classification? Scores all 2943 cached models three ways — fp16-GPU, fp32 numpy, fp64 — under all three pool modes. Production pool: **1 flip in 2943**, on a 1.9e-05 margin between near-synonym categories; fp32 = fp64 everywhere. Max per-view sim delta is 6.2e-05 — 16× below torch.compile's 9.8e-04 embedding drift, and 124 models (4.2%) hold margins below that drift, which is the quantitative case behind compile's disqualification. |
| `siglip_bench.py` | The SigLIP side's knobs, measured on `Embedder.embed_images` itself without moving the embeddings: batch sweep, preprocessing cost, overlap, drift, and `torch.compile` (phase `compile`, `COMPILE_MODES=default,max-autotune,reduce-overhead` — modes are A/B interleaved against eager per the thermal protocol; max-autotune's GEMM autotuner is gated off this 24-SM card). Fed the overlap/thermal LEARNINGS entries and the compile-mode numbers. |
| `overlap_spike.py` | The most-cited spike in the refactor set: does a renderer child process feeding SigLIP through a bounded queue saturate the 4060? Three modes — `baseline` (sequential), `overlap` (the ceiling: cached poses, no cycle), `roundtrip` (the real pose→embed dependency graph, child holds up to `--inflight` meshes, now as `Renderer` residency slots rather than a hand-rolled dict). Produced the 1.17–1.21× cold-run overlap at ~94% busy, the roundtrip's 1.11× with a three-mesh resident dict, and two structural facts the interfaces note inherits: the parent→child queue is unbounded (the deadlock rule) and the roundtrip *rotated held meshes* — which is why its 1.11× survived I11 intact. |
| `ipc_spike.py` | What the render-child's queue actually costs in transport, isolated from render-wait: blasts the overlap spike's exact payload (24 tiles + 16 views, 17.7 MB/model) through `mp.Queue` vs a SharedMemory block pool with zero render time. Queue is ~13.5–14.3 ms/model (1.3 GB/s — the pipe, not pickle, is the tax); shm in-place is ~2.8–3.5 ms/model. Puts a ceiling on what shared memory can save the real pipeline. |
| `renderer_gil.py` | Splits the hot render line to attribute GIL hold: `render_to_image` holds the GIL ~85–92% of its 36–61 ms, `np.asarray` is free, `Image.fromarray` releases. The Spike-4 result that made the renderer a process rather than a thread; the ModernGL comparison shows ~3–5× less hold, not zero. |
| `renderer_open3d.py` | What Filament will and will not do with GPU memory: whether a mesh can be staged before `add_geometry` (no), whether a scene can be cleared without evicting it (yes — `show_geometry`, ~11× cheaper than remove+re-add), and which card it runs on (the iGPU, so "resident" is host RAM). Feeds `docs/actor-refactor/renderer_alternatives.md`. |
| `scene_parity.py` | Is the Filament module (`src/filament_scene.py`) a drop-in for Open3D? `geometry DIR` holds the numpy scores, corners, normals and bounds to an Open3D mesh, bit for bit; `broken CHECKOUT` sends 28 broken or odd STLs through another checkout's render child and through this one's on both scenes, and compares rows and pixels; `cost DIR` times the child's stages alone and records host RSS and GPU memory through the run. How far the *embeddings* move is `render_drift.py`'s job, with `MINI_RENDERER=open3d` for the other arm. Results: docs/learnings/2026-12-22-our-own-filament-module.md. |
| `renderer_moderngl.py` | The alternative measured beside it. Selects the GPU by EGL device index — reaching the 4060, which Filament cannot — and checks the one that matters for the actor design: a second context in the same process, which Open3D core-dumps on. Needs its own venv, see the README header in the script. |
| `compose_bounds.py` | The two halves of the 2026-08-27 composition change, and the re-runnable home of the figures `src/query.py`'s `rank` docstring cites. `--floor-set` scores a phrase against a real cache and reports the floor set against the ten-row default the API carried before that day: on embed-cache512, `fantasy character` at floor 0.1 gives **875 rows with no count and 10 under the old default**, which is the regression the change exists to prevent. `--orders` needs no cache and answers why the composition order is only observable in `matched`: floor-then-count and count-then-floor select the **same rows for every input** (0 divergences in 20000 tie-forced cases — the floor tests the sort key, so the floor set is a prefix of the order), so a contract test asserting rows cannot see the order at all. CPU by design; these are counts, and a resident `serve_api.py` usually holds the 4060. |

## Retired

Deleted 2026-08-18; git history keeps them, and every finding they produced is
already in `LEARNINGS.md` or `docs/learnings/`. They are listed because a
LEARNINGS entry may still name one.

| script | why |
|---|---|
| `arbiter_gate.py` | Scored a margin gate against geometry's ratio gate; the margin won and shipped as `needs_arbiter_margin` / `--up-margin`. Kept alive only the losing side — `pose.needs_arbiter`, deleted with it. Its `load_arbiters` survives in `common.py`, so recorded arbiter answers can still be replayed against a future gate without an API key. |
| `siglip_up.py` | Split into `pose_probe_sweep.py` (the labelled probe sweep, now through `load_labels()`) and `pose_label_sheets.py` (the unlabelled sheet builder, now with arguments). It drew its models from a seeded sample over a hardcoded walk path, which is both the convention CLAUDE.md warns about and the reason it had stopped running. |
| `tile_and_vlm.py` | Dead input: superseded by `tile_count.py` for the resolution sweep and `gauntlet.py` for the VLM comparison, and its ollama tier needs a backend production retired. |
| `claude_vlm.py` | Read `out/preds.json`, which only `tile_and_vlm.py` wrote. |
| `build_report.py` | Built its HTML from the same dead prediction dump. |
| `ensemble.py` | Compared ways of combining the geometry and SigLIP vectors — min-max, z-score, Borda, softmax, absolute-scaled, a hard switch. Min-max won and shipped; `LEARNINGS.md` explains why that is not arbitrary, and `geo_floor.py` carries the live question forward. |
| `one_model.py` | Per-candidate scores for named meshes, built on `siglip_up.py`'s copied geometry scorer. |
| `front_first.py` | A recorded negative result: front-first loses 9 of 44, and the chosen front is perpendicular to the true up on only 38/49, so a fifth of the time it excludes the right answer outright. Its 24-tile orbit builder moved to `common.build_orbit_tiles` — three surviving scorers read those pixels. |
| `load_path.py` | Its finding shipped as `src/loader.py`: `read_triangle_mesh` is ~15–30× slower than a numpy binary-STL parse, welding costs more than the upload it saves, and upload is only 6.6% of the path. |
| `light_probe2.py`, `light_probe3.py` | Shipped as `FILL_INTENSITY`; already marked superseded here before they were deleted. |
| `cpu_dtype.py` | Which dtype SigLIP should load in on a **CPU**, for model-browser's GPU-less demo host, through the production path (`Collection`, `embed_texts`, `query.score`/`rank`): fp16 as shipped, fp32, int8 dynamic on the text tower, and text-tower-only — one variant per process (`--dtype`), so `ru_maxrss` is honest, then `--report`. On embed-cache-test: fp16 is **3.7× slower** than fp32 and **peaks at 7.7 GB** converting the fp32 checkpoint (fp32: 2.8 GB) for identical rankings; int8 is 3× faster again but reshuffles the top-60 and moves `best_z` by ±1; text-only saves nothing, the checkpoint is mmapped. Why `load_siglip` now picks the dtype by device — LEARNINGS, "fp16 on a CPU". |

## Watch out

- **Contact sheet resolution changes the answer — for some models.**
  `pose.make_contact_sheet` now defaults to `thumb=512` (it was 256, which
  starved sonnet: 27/44 → 37/44 at 512, net −4 → net +3 as an arbiter). It
  barely touches Gemini: +2 for each of the three, with 3.5-flash returning an
  identical answer on 42 of 44 models across both sizes. State the sheet size in
  any VLM comparison, and the model in any sheet-size comparison.
- **Scaled numerals are part of the 512 px result**, and live in
  `pose.sheet_font` — `common.contact_sheet` delegates there rather than
  keeping a second copy. PIL's fixed ~11 px bitmap face is unreadable on a
  1536×1024 sheet, so a `thumb=512` without the scaling measures *worse* than
  256. If you write a sheet by hand, use `pose.make_contact_sheet`.
- **The sheet only scales the cell, never the tile.** `Image.thumbnail` does not
  enlarge, so tiles rendered below 512 px sit padded inside 512 px cells and the
  arbiter sees a smaller sheet than the number suggests. `classify_stls.py`
  warns at startup when `--render-size` is under `pose.SHEET_THUMB`, and
  `pose_label_sheets.py` warns for the same reason. `gemini_sheet_fill.py`
  measures how much it matters.
- **The port moved the pixels slightly, and the tile caches predate it.**
  `Renderer.pose_tiles` is not byte-identical to the `render_up_candidate_grid`
  that filled `out/tiles*`, `out/orbit384x4` and `out/upgrid384x4`. Measured on
  `test-stls` with post-processing off, one path per process (the two cannot
  share a process — the CLI helper calls `scene.clear_geometry()` and the
  `Renderer` keeps an LRU, so each pulls geometry out from under the other):
  **max 1–30 of 255 on 0.05–1.1% of pixels**, deterministic (the same path
  repeats byte-identically across processes, 18/18), and zero on a
  24-triangle mesh while both a 1.2k- and a 69k-triangle mesh differ. The
  meshes, cameras and material parameters are provably identical between the
  paths — the residue is the add/show/hide sequence Filament sees. It is
  *production's* sequence, which is the direction of travel: the harnesses now
  render what the render child renders. It moved no answer — `parser_gate.py`
  re-ran at 44/49 ensemble and 37/49 geometry with 0/49 picks moved, inside
  the A/A floor it prints — but it is another reason a cached tile and a fresh
  one are not interchangeable, alongside the orbit-cache staleness
  `tile_count.py --compare` reports.
- **Renders are `np.ndarray` now, not `PIL.Image`.** `src/renderer` hands back
  arrays because arrays are what cross the process boundary. Anything that
  saves a render needs one `Image.fromarray`; anything that embeds one needs
  nothing, because the SigLIP processor takes either.
- **Don't run the VLM and SigLIP against the same GPU.** On an 8 GB card they
  evict each other; a measured reload costs 10.1 s against 0.49 s of
  inference. Run the SigLIP phase, then the VLM phase — 40 calls took 112 s
  that way against a three-hour stall in the contended run.
- **`orig` labels are tuned, `holdout` labels are not.** The probes and the
  combination scheme were selected against `orig`. Quote pooled or holdout
  numbers; the ensemble scored 91% on `orig` and 81% on the holdout.
- **`hard` labels are neither — they were picked for being failure-prone.**
  Five models added by hand, so `pooled` is no longer a random sample and no
  longer means what it means in LEARNINGS, where every `n=44` predates them.
  `load_labels()` returns all 49; pass `"orig"` / `"holdout"` to reproduce a
  recorded number. Four have near-zero geometry scores — no print base — so
  they measure the arbiter, not the geometry. `PitFiend_Bust` is the exception
  (0.0678, a literal plinth) and is kept as a regression guard against an
  arbiter that overrides strong base evidence.
