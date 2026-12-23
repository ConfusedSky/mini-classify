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
18.8 ms on `sample60` (performance profile), median 14.1. Float32 differs from float64 by at most 1.7e-07 of the
distance.

The sampled fit could crop. It fell short of the exact one by more than the 5%
margin on 2 of the 2,408 pilot views: by 10.1% on `Damaged Roofing Sprue`,
which lost its left edge, and by 5.4% on `Dwarf Slayer`. On `sample60` the most
was 4.0%. The exact fit frames both whole.

### Do the vectors still belong in embed-cache512?

| comparison | n views | median | p95 | max |
|---|---|---|---|---|
| main against main, files in reverse order, `sample60` | 480 | 7.3e-04 | 2.1e-03 | 5.9e-03 |
| this change against main, same order, `sample60` | 480 | 5.2e-05 | 1.3e-03 | 1.1e-02 |
| – up to 200k vertices | 136 | 3.5e-05 | 3.4e-04 | 1.7e-03 |
| – over 200k vertices | 344 | 6.3e-05 | 1.7e-03 | 1.1e-02 |
| main re-rendered against embed-cache512, pilot | 2,408 | 7.1e-04 | 1.9e-03 | 1.1e-02 |
| this change against embed-cache512, pilot | 2,408 | 7.8e-04 | 2.5e-03 | 3.0e-02 |

Re-rendering embed-cache512 moves the typical view as far with main as with
this change. The tail is heavier here. Of the 2,408 pilot views against the
cache:

| | main | this change |
|---|---|---|
| p99 | 2.9e-03 | 4.8e-03 |
| views over 5e-3 | 4 | 21 |
| views over 1e-2 | 2 | 12 |
| models with a view over 5e-3 | 3 | 11 |

Where the 21 are:

- **8 are every view of `gorillarm1.stl`**, at 1e-02 to 3e-02. The cache holds
  it without its cast shadow, and the fixed far plane draws the shadow. Main
  redrew it the cache's way in the pilot run, and moved by 3.2e-02 from itself
  when it drew it twice in one process.
- **9 are on meshes over 200k vertices**, where the exact fit changes the
  framing. Two of them, on `32mm_Water3`, main moves as far. Putting the
  sampled fit back takes the worst `Dragon wing` view, against main, from
  9.8e-03 to 1.8e-03.
- **4 are single views of smaller meshes.** Only `Damaged Beam (1)` is
  explained. It follows the far plane: 6.2e-03 against main as shipped, 3.6e-03
  with Open3D's default, where main moves 2.9e-03 on its own. The other three
  are just over the line, at 5.1e-03 to 5.9e-03, where main puts the
  same views at 1.0e-03 to 2.1e-03.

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

### Do the stored poses still hold?

The pose tiles moved too, through the tensor upload and the far plane, so this
is a separate decision about `POSE_CACHE_VERSION`. **It stays at 4.**

Pose picks: 60 of 60 the same as main on `sample60`, with 1 gate crossing. Main
against itself in reverse order keeps 58, with 2 crossings.

On the 201 poolable labels the ensemble gets **186 on main and 185 here**, with
34 and 33 below the arbiter gate. One pick differs over all 219 labels:
`32mm_Gate_L`, a tie on main (margin 0.0011) and here (0.0033), which the
arbiter sees either way. The gate crossing is `Concrete Chunk (2)`, wrong on
both, whose margin goes from 0.358 to 0.492 and past the arbiter. Margins move
by a median 2.8e-03 (p95 2.4e-02, max 1.3e-01). Reversing main's file order
moves them by a median 2.0e-02 (p95 8.9e-02, max 3.2e-01, `sample60`), so a
stored margin was never good to better than that, and re-posing the collection
would not make it so.

The 183 quoted elsewhere is `eval/pose_baseline.py`'s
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
(2.1e-03, 5.9e-03). `eval/draw_history.py` shows why, by separating how many
frames came before from which meshes they held: 5 models of 20 frames each, one
process per arm.

| against the reference arm | pixels differing | over 2/255 | drift, median | drift, max |
|---|---|---|---|---|
| one extra frame first, main | 43.97% | 0.234% | 1.2e-03 | 1.7e-02 |
| one extra frame first, here | 43.72% | 0.110% | 1.1e-03 | 4.1e-03 |
| other meshes first, same frame count, main | 1.20% | 0.225% | 1.9e-04 | 1.3e-02 |
| other meshes first, same frame count, here | 0.53% | 0.107% | 1.7e-04 | 2.5e-03 |
| the same sequence again, either | 0 | 0 | 0 | 1.2e-07 |

**The typical view moves with the frame count.** One extra frame shifts 44% of
the pixels, nearly all by 1 or 2 levels. That is dither: Filament's
`PostProcessManager::colorGrading` takes its temporal noise from one generator
per engine, stepped once per frame. No far plane touches it.

**The rest is the first frame of the process, not the meshes.** The two arms
differ in every earlier mesh, but changing them alike shows what matters:

| other meshes first, same frame count, here | frames identical | pixels differing |
|---|---|---|
| as shipped | 0 of 100 | 0.53% |
| ambient occlusion off | 0 of 100 | 0.53% |
| post-processing off | 0 of 100 | 0.27% |
| shadows off | 100 of 100 | 0 |
| one blank frame drawn first | **100 of 100** | 0 |

So whatever is drawn first sets some state of the shadow pass, and nothing
drawn later changes it. It has shown two values. Eleven runs that differ only in
their first mesh split 10 to 1: `AlchemyTable_Empty.stl`, the smallest at an
extent of 6.6, gives one, and the other ten, from 15.2 up to the largest, give
the other, byte for byte. Drawing `AlchemyTable_Empty` second changes nothing. The
extra frame in the table above is blank, so its larger pixel differences are
this too. What the state is, I did not find.

With the far plane fixed, then, a render in these runs depends on how many
frames came before it and on the first of them, and not on any other mesh.

That corrects an old note in `OPEN_QUESTIONS.md`: turning post-processing off
stops the dither but leaves the first frame's mark. With shadows off as well,
neither an extra frame nor another first mesh changes a pixel. A blank frame at
construction would do for the shadows what turning them off does, without
changing the look. That is not part of this change.

What holds in practice is the old rule: the same sequence in a fresh process
gives the same pixels, on main and here, and any other sequence does not.

### Reproducing it

`eval/render_drift.py` captures and compares the drift, label and pilot tables.
`eval/draw_history.py` is the history table. Both run the `src/` of the
checkout they are started from.
