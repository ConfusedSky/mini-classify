# Only tile the ups that can win: 1.57–1.72× on a cold index, 190/201 on the labels

*2026-12-22. `google/siglip2-so400m-patch16-512`, 512 px, 8 views at 20°,
arbiter off, power profile `performance`, STLs on the internal NVMe, a fresh
scratch cache per run. "Main" is 9f63610. Nothing here wrote to
`embed-cache512`.*

Posing one model used to cost 12 SigLIP tiles at 512 px: six candidate ups, two
azimuths each. That was the largest stage on the parent
([what posing costs](2026-10-22-what-posing-costs.md)), and most of it was spent
on ups that never win. STLs are modelled Z-up or Y-up. Of `embed-cache512`'s
resolved poses, 70% are +Z or +Y.

## What it does now

For a tower with a `pose.TileRecipe` (today only so400m-512 on 512 px tiles):

1. **Geometry decides alone** when its own vote leads by 0.7
   (`pose.geometry_lead`). No tile is rendered.
2. **Otherwise a first look** at +Z, +Y and any up that gets at least half a
   geometry vote. One azimuth each, resized to 384 px on the GPU, read by the
   same tower.
3. **A second look** at the ups left out, when the first vote's margin is under
   0.45 or the arbiter is about to be asked. The vote is retaken over all six,
   and the arbiter's sheet always carries all six at their usual numbers.

Two things had to change in the vote. Min-max over two candidates is always 0
and 1, a full-strength vote however small the gap, so SigLIP's difference is now
divided by a constant: the median spread of its six scores,
`TileRecipe.siglip_range`. And `pose.AXIS_PRIOR` favours the common axes: 0.2 ×
the log of each axis's share of `embed-cache512`'s poses, with the labelled
models left out. It puts the four unlikely ups 0.26 to 0.42 behind +Z and +Y.

Any other tower or render size gets the old six-way sweep, and the CLI says so
at startup. The range belongs to one tower reading one kind of pixel, and the
wrong one would silently rescale the vote.

## Speed

Steady-state s/model from `bench_index.py`, whole checkouts, run order swapped
between rounds.

| sample | indexed | main | this | gain |
|---|---|---|---|---|
| sample60 | 60 | 1.380, 1.398, 1.400 | 0.812, 0.808 | 1.72× |
| lib120 | 110 | 1.431, 1.456 | 0.946, 0.895 | 1.57× |
| the 219 labelled files | 219 | 1.640 (one run) | 1.035 (one run) | 1.58× |
| the renderer pilot's files | 279 | 1.498 (one run) | 0.914 (one run) | 1.64× |

The last two rows are one run a side, taken at different times and not
alternated. They agree with the first two and prove little alone.

ms/model on sample60, first round of each:

| stage | main | this |
|---|---|---|
| `pose-embed` (parent) | 681 | 40 |
| `pose-render` (child) | 264 | 63 |
| `view-render` (child) | 398 | 349 |
| `cache-save`, the view forward (parent) | 390 | 367 |
| `results-wait` (parent) | 278 | 366 |

lib120 gains less because more of it goes back for a second look: 46 of 110
models, against 10 of 60 on sample60 and 21 of 219 on the labels. Library parts
(an arm, a wing, a claw) have no upright, so the first vote is rarely sure.

## Accuracy on the hand labels

201 poolable labels (`labels/README.md`), caches written by the real CLI, read
with `eval/compare_index_runs.py`:

| | main | this |
|---|---|---|
| right | 185 | **190** (+6 −1) |
| orig / holdout | 19/22, 18/20 | 20/22, 19/20 |
| expand / expand2 | 115/121, 33/38 | 117/121, 34/38 |
| neither +Z nor +Y | 3/5 | 3/5 |
| under the 0.45 gate | 37 | 17 |
| wrong above the gate | 4 | 6 |

+6 −1 is p = 0.13 on a sign test, so read it as "no worse", not "better". The
constants were also chosen on these rows. No labelled set was held out.

**The +5 is the prior.** With `AXIS_PRIOR` at zero the pruned vote scores
185/201 (+5 −5), the same as main, and gets 4 of 5 rare axes. At half strength
it scores 189, and from there to double strength 189–190. The other constants
hardly matter to the total, 189–190 throughout: `GEOMETRY_DECIDES` 0.5–0.9,
`GEOMETRY_ARGUES` 0.3–0.7, the range × 0.6–1.6. (Tile embeddings of the 201
labels, rescored offline.)

**A fresh render shrinks it.** `eval/pose_recipe.py` drew the 201 labels again,
one run: main's sweep scores 187 and the recipe 190 (+6 −3), or 186 without the
prior. Main's own score moves by two models between draws, so the gain on the
labels is 3 to 5. The constants are as flat on this draw, 189–191 throughout.

**The second look is what keeps the rare axes.** Without it the vote gets 1 of 5
right and 189 overall. With it, 3 of 5, the same as main, for 0.33 extra tiles
per model on the labels. The one loss is `body-posed`, +Z to +X.

**Models outside the labels, judged blind, come out even.** 78 picks moved
across sample60, lib120 and the 279 renderer-pilot models. One of them,
`Bedienkonsole`, does have a label, and this branch has it right. Each was rendered
under both picks with the order hidden, and one agent (Claude Opus 5.6) wrote
down which row stood upright before opening the key. This is one model's visual
judgment and not ground truth. None of it is in `labels/`.

| | main upright | this upright | neither |
|---|---|---|---|
| whole models and scenery | 5 | 11 | 1 |
| loose parts with a usual way up (a pick's head, a foot, a shield) | 15 | 9 | |
| no way up to defend (a horn, a fist, a sword lying flat) | | | 37 |

A second agent (Claude Fable 5.2) judged 24 of the sheets, 16 of them whole
models, before seeing these verdicts. It agreed on 23 and leaned to main on
`Wank_Shack_LOL`.

So 20 each: the gain on the labels does not repeat here. The split between the
first two rows is within chance on both (p = 0.21 and 0.31). The five whole
models lost are `Buffet_ForFDM`, `Sails_-_Top`, `32mm_Legion'sDrone`,
`MechanicBay_HandrailLeftPart02` and `32mm_DamagedSecurityRobot`. Each has a
margin under 0.45, so an arbiter would still be asked about it.
`Wank_Shack_LOL` moves from +X to -Y and neither looks right. `Tombstone_8`,
which the prototype moved to -Y, keeps main's pick.

**It is surer of itself, for better and worse.** Fewer models fall under the
gate, and two more wrong picks sit above it, where an arbiter never sees them.
One is `32mm_Gate_L` (gold +Y), the model whose
[escalation was the point of the ensemble](2026-08-13-roundtrip-tiles-and-the-full-label-set.md).
Both checkouts answer +Z: main at a margin of 0.06, this at 0.51. The same vote
over two azimuths read at 512 px gives 0.35, so part of that confidence comes
from looking once and small. `--up-margin` 0.6 sends it back to the arbiter.

Replaying gemini-3.5-flash's recorded sheet answers over the poses the CLI
stored, with no new call made:

| `--up-margin` | main | this |
|---|---|---|
| 0.45 | 190, 37 calls | 191, 17 calls |
| 0.6 | 191, 66 calls | 192, 26 calls |
| 0.69 | 191, 87 calls | 194, 32 calls |

One or two models is noise, so the arbiter ends up in the same place for about
half the calls.

## What an existing cache sees

Nothing. `POSE_CACHE_VERSION` is 5 and the loader still reads v4 as answered, so
`embed-cache512`'s 3,380 poses and their embeddings stay
([cache-rebuild §9](../cache-rebuild.md)). New models get v5 poses beside them.
Turning an arbiter on with `--up-margin` above 0.45 re-poses old entries, as it
does on main: 403 of the 3,380 at 0.6.

## View embeddings and reproducibility

Fewer tiles change what the renderer drew before each view, and Filament's
output depends on that. View drift (1 − cosine) over models whose pose agreed:

| pair | median | p95 | max |
|---|---|---|---|
| main vs main, sample60 | 4.2e-05 | 8.3e-04 | 1.1e-03 |
| this vs main, sample60 | 7.8e-04 | 2.3e-03 | 1.1e-02 |
| main vs main, lib120 | ~0 | 8.1e-04 | 1.1e-03 |
| this vs main, lib120 | 7.1e-04 | 1.9e-03 | 4.9e-03 |
| this vs main, 219 labels | 6.2e-04 | 1.5e-03 | 6.1e-03 |
| **main vs `embed-cache512`, 219 labels** | 6.3e-04 | 1.5e-03 | 5.0e-03 |

So it is above main's run-to-run floor. In the median and p95 it matches the
drift between main today and the cache in use, where the models were drawn in
other company. The worst single view, on sample60, is twice as far.

**Search quality: no effect found.** nDCG@20 on the renderer pilot's 12 queries,
from judgments already cached, over the same 279 of its 301 models:

| cache | nDCG@20 | with unjudged hits dropped |
|---|---|---|
| main, one run | 0.8667 | 0.8746 |
| this, one run | 0.8711 | 0.8745 |
| `embed-cache512`, all 301 models | 0.8801 | 0.8801 |

51 of the 279 picks moved, mostly parts.

**Picks are a little less repeatable than main's.** Two runs of main gave the
same margin to the last digit on every model of both samples. Two runs of this
gave different margins on 39 of 110 lib120 models and 2 of 60 on sample60, and
two lib120 picks flipped, `lugia part 2` and `NallaBloodletter_Bust_Shield`,
both with margins of 0.03 or less. When a second look reaches the child depends
on timing, so the draw order varies between runs, and Filament's dither varies
with it (`OPEN_QUESTIONS.md`, → #12).
