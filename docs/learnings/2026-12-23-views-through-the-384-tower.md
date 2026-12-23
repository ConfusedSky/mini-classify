# Views through the 384 px tower, in the 512 px tower's space

*2026-12-23. Speed: `eval/out/idx5x/bench_index.py` against main at 9f63610,
arbiter off, cold cache, files on the internal NVMe, `balanced` power profile.
Quality: `eval/fit_view_head.py` and `eval/view_head_quality.py`, against
embed-cache512 (STLLibrary, 8 views at 512 px) and embed-cache-test
(Thingiverse).*

`google/siglip2-so400m-patch16-384` sees 576 patches per view where the 512 px
checkpoint sees 1,024. It is a different checkpoint, so its vectors do not
answer the 512 checkpoint's text. A linear head fixes that:

    v = l2(l2(p) + ((p - m) / s) @ W + b)        p = the 384 tower's pooled output

`--model google/siglip2-so400m-patch16-512+p16-384-h1` embeds views this way.
Text, probe banks and pose tiles stay on the 512 checkpoint.

**It is 1.14x end to end on `lib120` (1 round) and 1.20x on `sample60`
(2 rounds), or 1.17x and 1.16x under `--compile` (1 round each), text search is level with production within noise, and its vectors
can share a cache with the old ones. `/similar` in a mixed cache keeps a small
bias, measured below.**

## Speed

Seconds per model after the first 8 files:

| sample | main | recipe | gain |
|---|---|---|---|
| `sample60`, 60 models, 2 rounds | 1.513, 1.478 | 1.240, 1.246 | 1.20x |
| `lib120`, 110 models, 1 round | 1.579 | 1.381 | 1.14x |
| `sample60`, `--compile`, 1 round | 1.392 | 1.199 | 1.16x |
| `lib120`, `--compile`, 1 round | 1.508 | 1.294 | 1.17x |

`--compile` is what embed-cache512 and embed-cache-test record, so the last two
rows are what a run on them gets. The recipe compiles a second tower: its first
compiled run took about 8 s longer to start than main's, which left `sample60`
only 1.04x faster over the whole run, and the `lib120` run after it did not.
Compiled and eager recipe vectors agree at mean cosine 0.9999, worst model
0.9986, across runs that also drew in a different order.

View preprocessing plus forward, per model, eager: 478 to 215 ms on `sample60`, 487
to 232 on `lib120`. The resize moved to the GPU with it. Pose embedding is
untouched at 715 to 760 ms and is most of what is left on the parent, so the
same saving is worth more once that shrinks.

VRAM for the whole process peaks at 3,672 MiB with both towers loaded, against
2,830 MiB, or 3,718 against 2,876 compiled, read from `nvidia-smi` twice a second.

## Fitting

1,002 models: 800 spread evenly over embed-cache512's walk, plus the renderer
pilot's. Rendered through the production `Renderer`, with both towers fed the
same arrays. Cosine to the 512 tower, five folds, whole kits (108) held out:

| | held-out cosine |
|---|---|
| no head | 0.9645 |
| offset only | 0.9810 |
| ridge 0.3, the best | 0.9849 |
| **ridge 3, shipped** | **0.9844** |
| the 512 tower on a fresh render of the same model | 0.9991 |

On 150 Thingiverse models, a collection the head never saw: 0.9828.

## The best cosine was not the best head

The first head took the best cosine and no more. Its vectors were too alike:
a regression guesses towards the mean, and the length of the mean vector was
0.8475 where the 512 tower's is 0.8377. In an index that was half old and half
new, that is a bias a search can feel. New vectors sat close to
every other model, so they crowded `/similar`, and matched no phrase strongly,
so they thinned out at the top of text queries.

Two changes remove most of it, and neither touches the formula. `b` is shifted along
the mean until **held-out** vectors are as alike as the target's (a head hardly
shrinks on its own training models, so they do not show how far). And the
ridge is the strongest within 0.001 of the best cosine. Half old, half new:

| | control: old tower, fresh render | first head | shipped |
|---|---|---|---|
| library: `/similar` top 10, share of new, for an old / a new query | 0.505 / 0.502 | 0.571 / 0.581 | 0.510 / 0.519 |
| library: text top 10, change in new vectors' share, points | +0.4 | -2.3 | +0.5 |
| library: scores at or above 0.15, against 505 | 508 | 452 | 526 |
| Thingiverse: `/similar`, same | 0.510 / 0.505 | | 0.497 / 0.503 |
| Thingiverse: text, same | -0.6 | | -0.7 |
| Thingiverse: scores at or above 0.15, against 99 | 96 | | 96 |

The ridge rule was relaxed after seeing the library's mixing numbers, so those
are not an independent check. Thingiverse is.

### What is left, in a full index

The split above ranks the re-embedded models only against each other, which is
too coarse to see a small bias. `view_head_quality.crowding` puts a few new
models among many old ones, as a growing cache does, and counts the `/similar`
top-10 places the new ones hold, as a ratio to the control's (95% CI over the
new models):

| new models | asked from old models | asked from new models |
|---|---|---|
| library, 501 of 3,071 | 0.997 [0.965, 1.029] | 1.115 [1.061, 1.172] |
| Thingiverse, 150 of 2,977 | 0.870 [0.807, 0.936] | 1.000 [0.836, 1.192] |

So on the library an old model's neighbours are fair, and a new model finds
other new ones about a tenth too often (four more draws of the 501 gave 1.07 to
1.10). On Thingiverse the shift, which was set on the library, goes slightly too
far (mean length 0.8249 for a target of 0.8291), and new models are 13% too
rare. One head cannot be exact for both collections.

So Thingiverse does not confirm the refit for `/similar`: the first head was 14%
too common there, about as far off the other way. What the refit fixes is the
library, where the first head was off by 26% and 40%, and text search on
Thingiverse, where it held 0.82 of the control's top-10 places and the shipped
one holds 1.05 [0.90, 1.21]. The figures in this paragraph and the four extra
draws come from the PR's review rounds, not from a committed harness.

`cluster_models.py` sees no split by age: k-means (k = 10) over the half-and-half
index gives chi-squared 8.2 on the library and 9.8 on Thingiverse, where chance
gives 10. The clusters themselves move: agreement with the all-old clustering is
0.82 against the control's 0.86 on the library, and 0.69 against 0.97 on the 150
Thingiverse models.

## Search

nDCG@20. On the library every model is scored by a head that never saw its kit:

| | production vectors | old tower, fresh render | recipe | half and half, both ways |
|---|---|---|---|---|
| pilot, 12 judged queries, unjudged as 0 | 0.881 | 0.879 | 0.872 | 0.879, 0.875 |
| pilot, unjudged dropped | 0.884 | 0.882 | 0.884 | 0.883, 0.884 |
| 85 file-name queries over 3,071 models | 0.4950 | 0.4948 | 0.4985 | 0.4971, 0.4951 |
| 63 file-name queries, embed-cache-test | 0.5132 | 0.5144 | 0.5118 | 0.5130, 0.5119 |

No effect found: the recipe's change on file-name queries is +0.004, 95% CI
[-0.004, +0.011], and -0.001 [-0.005, +0.002] on Thingiverse. The pilot's 12
queries go 4 better, 7 worse; it was scored twice, once per head, and its
judgments chose neither. File-name labels are weak (a "Troll_Shield" is both),
good for a difference and not for an accuracy.

The results themselves do move. With 1,002 of 3,071 models re-embedded, the top
10 keeps 91% of its members over 174 queries, against 98% for a fresh render on
the old tower. A single score moves by sd 0.006, where scores within one query
spread by 0.027, so a `min_score` floor keeps the same number of models and
swaps a tenth (at 0.10) to a sixth (at 0.15) of them at the edge.

## What it does change

* **Front view.** `pose.front_view_index` picks another view for 30% of the
  library sample, against 8% for a fresh render on the old tower, and turns
  the model 135 degrees or more for 11%, against 3%. The changes sit where the old
  tower was unsure: 61% of the quarter with the smallest lead, 3% of the
  quarter with the largest. On Thingiverse it is 36% against 15%. There are no labels, so which pick is better is
  unknown (`OPEN_QUESTIONS.md`).
* **Part probe.** `eval/part_probe.py`'s complete-or-part margin changes side
  for 23 of 1,002 models, against 3.
* **Up picks, indirectly.** 60 of 60 agree with main on `sample60`, 108 of 110
  on `lib120`. No tile or pose code changed, but a faster parent changes the
  order the render child draws in, and Filament's output depends on that. Both
  flips are near ties, margins under 0.12 against a gate of 0.45. Main against
  itself agrees on every model, because its order repeats.

## When to refit

The head was fitted at `--elevations 20` only. A second ring, such as
`run_classify.sh`'s `20,-20`, runs but is not measured.

Refit whenever the view pixels change: `RECIPE_VERSION`, `EMBED_CACHE_VERSION`,
`--render-size` (a recipe refuses any size but its own), or the resize in
`VisionTower.pooled`. The head learned the
difference between two towers on one kind of picture. An earlier head fitted on
the cached jpgs learned the jpg artefacts with it. The procedure is
`eval/fit_view_head.py`, and a refit is a new recipe name, never new weights
under an old one.
