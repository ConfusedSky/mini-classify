# Our own Filament module draws the child's images

*2026-12-22 and 23. Stacked on
[one upload and an exact fit](2026-12-22-one-upload-and-an-exact-fit.md), which
is "PR #34" below; "main" is 9f63610. Samples: `sample60` (60 STLs matched to
embed-cache512's file sizes), `lib120` (120 models drawn from embed-cache512's
size quantiles) and `library` (602 STLs: the labels, the renderer pilot, and
`lib120`), all copied to the internal NVMe. Model
`google/siglip2-so400m-patch16-512`, 512 px, 8 views, one ring at 20 degrees.*

The render child spends 257 ms a model where main spends 917, both under the
4060's real load (`lib120`, balanced profile, one run each). The images
differ from Open3D's by about 1/400 of what drawing the same files in another
order does.

Two changes do it. `src/filament_scene.cpp` calls the Filament inside Open3D's
wheel directly. And the geometry scores read the parser's numpy array, so no
Open3D mesh is built at all.

## Where Open3D's time went

`render_to_image` builds a renderer, a view, a swap chain and a colour-grading
table for every image and throws them away. The module makes each once. It also
uploads 24 bytes a vertex where Open3D uploads 48 and an index buffer: an STL
is a triangle soup, so one shared index buffer that counts 0, 1, 2, … serves
every mesh, and the normals travel as packed tangent frames made by Filament's
own `SurfaceOrientation`.

The child by itself, nothing on the 4060, `sample60`, performance profile, ms a
model (`eval/scene_parity.py cost`):

| | load | geometry | pose tiles | views | sum |
|---|---|---|---|---|---|
| main (2 runs) | 45–47 | 8 | 212–222 | 261–268 | 527–545 |
| PR #34 (2 runs) | 31–34 | 8 | 193–197 | 80 | 313–319 |
| this branch, Open3D drawing (1 run) | 5 | 13 | 224 | 79 | 322 |
| this branch, the module (2 rounds) | 5 | 13 | 83–84 | 58–60 | 160–162 |

Under load, `lib120`, balanced, one run each, `bench_index.py` with the arbiter
off:

| | load | geometry | pose tiles | views | child | whole run, s/model |
|---|---|---|---|---|---|---|
| main | 100 | 11 | 315 | 492 | 917 | 1.644 |
| this branch | 20 | 18 | 120 | 99 | 257 | 1.474 |

End to end that is 1.11x and no more, because the 4060 is the slower side here.
The child is busy 17% of the time. It starts to pay when the parent gets
faster, which is what the pull requests beside this one do.

Merged into `integration/idx5x` at 24fa3f0 (pull requests #34 to #38, with the
384 px view tower), where the child had become the slower side, it shows. `lib120`, balanced, two alternating rounds:

| | load | geometry | pose tiles | views | child | busy | whole run, s/model |
|---|---|---|---|---|---|---|---|
| without | 60, 72 | 10, 10 | 147, 152 | 147, 151 | 364, 385 | 88%, 90% | 0.411, 0.429 |
| with (merged as 57d6878) | 19, 23 | 17, 16 | 51, 53 | 91, 91 | 178, 184 | 54%, 55% | 0.328, 0.331 |

That is 1.27x, and the 4060 is the slower side again (70% to 91% used).

38 ms of the pose tiles' gain is numpy: `min(axis=0)` over the vertices is five
times slower than one axis at a time (121 to 83 ms with nothing else changed).
Sending all twelve pose tiles to Filament in one batch instead of six gained
nothing (two runs each).

## The images are the same

`eval/render_drift.py`, `sample60`, `1 - cosine` a view, 480 views, against the
same checkout drawing through Open3D:

| | median | p95 | max | pose picks |
|---|---|---|---|---|
| module against Open3D, same order | 1.8e-06 | 6.6e-06 | 2.3e-04 | 60/60 |
| the same, both in reverse order | 1.8e-06 | 7.6e-06 | 2.9e-05 | 60/60 |
| Open3D against itself reversed | 6.8e-04 | 2.0e-03 | 6.4e-03 | 58/60 |
| module against itself reversed | 6.9e-04 | 1.9e-03 | 6.4e-03 | 58/60 |

So a cache may be built half by each. No cache key records which one drew, and
neither version constant moves. Two caches built through the CLI from
`sample60`, one half by the module and then half by Open3D, the other the
reverse, pick the same 60 of 60 poses, and their views are a median 1.8e-06
apart (max 2.0e-05).

On the labels the ensemble picks 185/201 from the module's tiles and 185/201
from Open3D's, the same up on all 219, against 183/201 for embed-cache512's. One
of those 2,628 tiles, of `Floor.stl`, is 5.8e-03 from Open3D's. Drawn again in a
fresh process it differs by more than 2/255 in 8 pixels, along the edge of one
shadow. On the renderer pilot
(301 models at embed-cache512's poses, 28 queries, nothing newly judged)
nDCG@20 is 0.8789, against 0.8793 for PR #34's views and 0.8801 for
embed-cache512's own.

**Why order matters at all.** Filament dithers after tone mapping, and takes the
noise's offset from a random generator that belongs to the engine, one draw for
each frame rendered. An image therefore depends on how many frames came before
it. Open3D gives no way to turn it off;
`View::setDithering` in the module would. That changes every pixel, so it is a
decision for the next rebuild (OPEN_QUESTIONS, the dithering entry), not for
this change.

The first frame of a process also leaves a mark, on the shadows (PR #34). The
module carries it too: with other meshes drawn first and the frame count held,
0.53% of its pixels move, as they do through Open3D (`eval/draw_history.py`). It
has none of Open3D's state, so the mark is most likely Filament's or the
driver's. The runs that isolate the first frame need Open3D's switches, so they
were not repeated on the module.

## The scores are the same bits

`up_axis_scores` used to ask Open3D for 4,000 points on the surface.
It now draws them itself: the same Mersenne Twister, the same
words-to-doubles rule, the same rounding in the area sum. On `library`, scores,
corners, normals and bounds are identical to the Open3D mesh's on 602 of 602
files (`scene_parity.py geometry`; 601 are read by `read_binary_stl` and one by
Open3D).

## Memory, and never tearing down

Two passes over `library`, 1,204 models in one process, performance profile.
Host memory by tenths of the second pass is 1,196 to 1,282 MB, against 1,152 to
1,307 in the first after its opening tenth; the iGPU's (GTT and VRAM the
process holds) is 209 to 248 MB against 178 to 259. Neither grows. The largest
mesh is 4.4 million triangles.

The engine is never destroyed. `FilamentScene` has no destructor or close, and
the child already leaves through `os._exit`. Each mesh's buffers are destroyed
when `views` has used them.

One trap, for tests and harnesses: an `OffscreenRenderer` that Python collects
takes EGL down for every other engine in the process, the module's included.
Two engines of either kind side by side are fine while both are referenced.

## Bad input

28 broken or odd STLs through main's child and this one (`scene_parity.py
broken`): lying headers, truncation, NaN and infinite corners, ASCII, a single
triangle, a mesh with no extent. The same files are errors, for the same reason
where the loader refuses them. Files Filament used to refuse with `Caught an
unknown exception!`, those whose bounds are one point or not a number, now say
`the mesh's bounds are a point or not a number`, whichever scene draws.

## Building it

Nobody has to. With no build, another Open3D, or a file that does not load, the
child prints one line and draws through Open3D.

* The source is in the repo; the binary never is. `build_filament.py` compiles
  it into `~/.cache/mini-classify/filament`, which all worktrees share.
* The headers and static libraries are the archive Open3D 0.19 was itself built
  from, by the URL and checksum in its build files. The material and light map
  are read out of the installed wheel.
* The file's name is a digest of the source, the compiler flags and the wheel's
  C++ runtime, material and light map. A new wheel or an edited source asks for
  a file that is not there, so a stale build cannot load.

The module is built by g++ and Filament by clang's libc++, so two C++ runtimes
share the process. Nothing from `std::` crosses between them, and the module
throws its own type: `std::runtime_error` is defined by both, and a `catch` by
type missed it.

## Not checked

* The external drive's library: every file here is a local copy.
* Any GPU but the AMD iGPU, any Open3D but 0.19.0, any Linux but this one.
