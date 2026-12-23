## One upload and an exact fit (2026-12-22)

`Renderer.views` used to copy the mesh the pose pass had already uploaded,
rotate the copy, upload it again, and fit its cameras to a seeded 200k-vertex
sample. It now turns the uploaded geometry through its scene transform and
fits over every vertex. Two smaller changes came along: meshes go up as float32
tensor meshes, and `_shoot` passes its own far plane.

I11 stands. The geometry turns, never the camera, because the ambient fill is
fixed to the world. A scene transform turns the geometry as Filament sees it.

**Conditions for every number here** unless it says otherwise: meshes on local
NVMe, so400m-patch16-512, 8 views at 512 px on the 20° ring, arbiter off.
Drift is 1 − cosine after renormalising, because the tower normalises in fp16
and leaves norms off by up to 5e-4.

The samples, all from the STLLibrary volume:

- `sample60`: 60 models stratified by file size, posed by geometry's pick.
- `lib120`: 120 models, of which `naming.skip` leaves 110.
- pilot: the renderer pilot's 301 models, at embed-cache512's poses.
- labels: the 201 poolable up-axis labels.

### Speed

Render child, ms per model:

| run | profile | mesh-load | pose-render | view-render | child total |
|---|---|---|---|---|---|
| `sample60`, 1 run per arm | performance | 58 → 47 | 240 → 221 | 369 → 103 | **676 → 380** |
| `sample60`, 1 run per arm | balanced | 70 → 48 | 294 → 241 | 477 → 110 | **851 → 409** |
| `lib120`, 1 run per arm | balanced | 67 → 56 | 306 → 273 | 453 → 137 | **838 → 477** |

The total includes 9 to 11 ms of geometry scoring, unchanged.

End to end there is no settled gain today, because the 4060 binds and the child
already waits for it. In s/model, one run per arm each:

| run | profile | ran first | main | this change |
|---|---|---|---|---|
| `sample60` | performance | main | 1.322 | 1.310 |
| `sample60` | balanced | this change | 1.553 | 1.413 |
| `lib120` | balanced | main | 1.577 | 1.538 |

All three favour the change, but by 1% to 9%, and the 9% went to the arm that
ran first on a cooler card. That is no effect found.

To see what it buys once the 4060 stops binding, the same A/B ran with
`siglip2-base-patch16-256` in place of the so400m, as a stand-in for a cheap
parent: **0.722 → 0.473 s/model, 1.52×** (`sample60`, balanced, two
interleaved runs per arm: 0.730 and 0.713 against 0.474 and 0.473).

### The fit

A vertex at (x, y), with depth z toward the camera, needs an orbit distance of
z + max(|x|, |y|) / t, where t is the tangent of half the field of view. That
is the largest of four linear functions of the vertex, so the fit is one matmul
with four directions per view, in chunks that stay in cache. Turning the
directions back by the up-rotation saves turning the mesh. It takes a mean of
12.9 ms on `sample60`. Float32 differs from float64 by at most 1.7e-07 of the
distance.

The sampled fit could crop. It missed the widest vertex by up to 5.4%, more
than the 5% margin, and `Damaged Roofing Sprue` lost its left edge. The exact
fit frames it whole.

### Do the vectors still belong in embed-cache512?

| comparison | n views | median | p95 | max |
|---|---|---|---|---|
| main against main, files in reverse order, `sample60` | 480 | 7.3e-04 | 2.1e-03 | 5.9e-03 |
| this change against main, same order, `sample60` | 480 | 5.2e-05 | 1.3e-03 | 1.1e-02 |
| – up to 200k vertices | 136 | 3.5e-05 | 3.4e-04 | 1.7e-03 |
| – over 200k vertices | 344 | 6.3e-05 | 1.7e-03 | 1.1e-02 |
| main re-rendered against embed-cache512, pilot | 2,408 | 7.1e-04 | 1.9e-03 | 1.1e-02 |
| this change against embed-cache512, pilot | 2,408 | 7.8e-04 | 2.5e-03 | 3.0e-02 |

Re-rendering embed-cache512 with main moves it about as far as re-rendering it
with this change. The tail is a little heavier here, p95 2.5e-03 against
1.9e-03, and it comes from two places:

- **The exact fit**, on meshes over 200k vertices. Putting the sampled fit back
  takes the worst `Dragon wing` view from 9.8e-03 to 1.8e-03.
- **Main's own instability**, for the 3.0e-02. That is one view of
  `gorillarm1.stl`. Main draws it with or without its cast shadow depending on
  what it drew before, and differs from itself by 3.2e-02 there.

Retrieval does not see it. The pilot's 12 queries, scored against its cached
judgments:

| rows from | nDCG@20 | unjudged slots | top-10 kept, the 12 and `categories.txt` |
|---|---|---|---|
| embed-cache512 as stored | 0.8801 | 1 | 10 |
| main, re-rendered | 0.8785 | 1 | 9.54 |
| this change | 0.8793 | 2 | 9.50 |

With the 279 pilot rows that are in the index swapped into the whole
3,071-model cache, the top 20 keeps 19.96 of 20 for either renderer.

**So `EMBED_CACHE_VERSION` and `RECIPE_VERSION` both stay.** A bump would throw
away a valid cache to buy a difference no query shows. The cost is that a cache
grown from here on mixes sampled and exact framing. `docs/cache-rebuild.md`
says so.

Pose picks: 60 of 60 the same as main on `sample60`, with 1 gate crossing. Main
against itself in reverse order keeps 58, with 2 crossings.

On the 201 poolable labels the ensemble gets **186 on main and 185 here**, with
34 and 33 below the arbiter gate. One pick differs over all 219 labels:
`32mm_Gate_L`, a tie on main (margin 0.0011) and here (0.0033), which the
arbiter sees either way. The 183 quoted elsewhere is `eval/pose_baseline.py`'s
one azimuth per candidate; production draws two.


### What the far plane explains, and what it does not

Open3D's default far plane is not a function of the shot.
`Camera::CalcFarPlane` reads the camera's *previous* position and the bounds of
the scene, and those bounds only grow. A far plane that is far enough out drops
cast shadows, which is how `gorillarm1.stl` gains and loses its shadow on main.
`_shoot` now passes ten orbit distances, so that jump is gone.

The distance matters. Over 100 pilot models against embed-cache512, 800 views:

| far plane | median | p95 | views over 5e-3 |
|---|---|---|---|
| main's default | 7.1e-04 | 2.1e-03 | 2 |
| 10 orbits (shipped) | 8.0e-04 | 2.5e-03 | 4 |
| 30 orbits | 7.7e-04 | 2.4e-03 | 4 |
| 100 orbits | 1.1e-03 | 3.7e-03 | 13 |
| 300 orbits | 2.1e-03 | 5.8e-03 | 56 |

**It does not lower the floor.** Reversing the file order still moves this
change by a median 6.8e-04 (p95 2.0e-03, max 6.4e-03), against main's 7.3e-04
(2.1e-03, 5.9e-03). Most of that floor is dither. Filament's
`PostProcessManager::colorGrading` seeds its temporal noise from one generator
per engine, stepped once per frame, so a pixel depends on **how many frames**
came before it.

`eval/draw_history.py` pulls the two apart: 5 models of 20 frames each, one
process per arm.

| against the reference arm | pixels differing | over 2/255 | max | frames identical |
|---|---|---|---|---|
| other meshes drawn before, same frame count, main | 1.20% | 0.225% | 63 | 0 of 100 |
| other meshes drawn before, same frame count, here | 0.53% | 0.107% | 50 | 0 of 100 |
| one extra frame first, main | 43.97% | 0.234% | 63 | 0 of 100 |
| one extra frame first, here | 43.72% | 0.110% | 50 | 0 of 100 |
| the same sequence again, either | 0 | 0 | 0 | 100 of 100 |

One extra frame moves 44% of the pixels, nearly all by 1 or 2 levels: dither.
Holding the frame count and changing the meshes still moves half a percent of
them, a few by a lot. The fixed far plane halves that and does not end it, so
**something else in the scene also remembers earlier meshes**. What it is, is
open (`OPEN_QUESTIONS.md`, #12).

What holds in practice is the old rule: the same sequence in a fresh process
gives bit-identical vectors, on main and here, and any other sequence does not.

### Reproducing it

`eval/render_drift.py` captures and compares the drift, label and pilot tables.
`eval/draw_history.py` is the history table. Both run the `src/` of the
checkout they are started from.
