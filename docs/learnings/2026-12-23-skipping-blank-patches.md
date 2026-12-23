# Skipping blank patches: the 384 px view tower at two thirds the cost

*2026-12-22 to 2026-12-23. `eval/fit_view_head.py drop`,
`eval/view_head_quality.py --against`. Cache: `embed-cache512` (SigLIP-2 at
512 px, 8 of its views). Pixels: 1,002 of its models through the production
`Renderer`, the same arrays the `p16-384-h1` head was fitted on, plus 150
Thingiverse models from `embed-cache-test`. RTX 4060 Laptop. Times marked B
ran on the `balanced` power profile, the rest on `performance`.*

About 70% of a view is backdrop. `p16-384-k352-h1` runs
`siglip2-so400m-patch16-384` on 352 of a view's 576 patches, and maps the
result into the 512 px space with a head fitted on exactly that. It is a view
recipe like `p16-384-h1`: new vectors go into an existing cache, and nothing
old needs re-embedding.

**It takes the view forward from 210 to 128 ms per model, which is 1.08x end to
end on `sample60` over `p16-384-h1` and 1.26x over main. Search and mixing are
level with `p16-384-h1` within noise.**

## What is kept

Every patch that shows the mesh, then blank ones in a fixed order until the
view has 352, and never fewer than 64 blank ones. Blank patches are not idle.
The tower parks global state on them at habitual positions, so the order is
measured: which positions reach the largest token norm, while blank, after
encoder layer index 5, over 82 models outside the pilot.

## Choosing how much, by held-out cosine

Against the 512 px tower on the same pixels, whole kits held out, ridge 0.3.
Times are per model of 8 views, upload included.

| kept | ms | patches a view | cosine | worst 5% of models | emptiest 5% of models, change |
|---|---|---|---|---|---|
| all (`p16-384-h1`) | 210 | 576 | 0.9852 | 0.9773 | |
| 32 blanks | 91 | | 0.9711 | 0.9547 | -0.0225 |
| 64 blanks | 102 | 254 | 0.9795 | 0.9688 | -0.0109 |
| 128 blanks | 126 | | 0.9819 | 0.9718 | -0.0068 |
| 192 blanks | 153 | 392 | 0.9836 | 0.9747 | -0.0046 |
| 64 blanks, 288 at least | 119 | 305 | 0.9814 | 0.9719 | -0.0035 |
| **64 blanks, 352 at least** | **136** | 356 | **0.9831** | **0.9747** | **-0.0019** |

- A fixed number of blanks takes the most from the models that are mostly
  backdrop: spears, staffs, chains. A floor on the total gives it back where
  it costs least.
- At 10 ms for 0.001 of cosine, 64, 128 and both floors tie within 0.3. The
  most accurate of them was taken, before any search score was read.
- The rows used two forwards, split by how full the views are. Under the floor
  nearly every view keeps 352 anyway, so the split went. That is the shipped
  code: 133 ms (B), cosine 0.9829 at the same ridge.
- One view to a forward is slower, 124 ms against 104 at 64 blanks.

The shipped head uses `fit`'s own rule, the strongest ridge within 0.001 of the
best and then the shift that keeps old and new vectors equally alike: 0.9822,
against 0.9844 for `p16-384-h1` by the same rule. On Thingiverse, which neither
head saw: 0.9803 against 0.9828.

## Search

Scored once, for that one setting. Each model by a head that never saw its kit.

| | `p16-384-h1` | `p16-384-k352-h1` | change, 95% |
|---|---|---|---|
| pilot nDCG@20, 12 queries, unjudged as 0 | 0.872 | 0.867 | -0.0045 [-0.0100, +0.0003] |
| pilot, unjudged dropped | 0.884 | 0.877 | |
| file-name nDCG@20, 85 queries, 3,071 models | 0.4985 | 0.5032 | +0.0047 [-0.0019, +0.0114] |
| top-10 overlap with the cached vectors, 174 queries | 0.909 | 0.905 | |
| front view as cached | 0.701 | 0.694 | |

The cached vectors score 0.881 on the pilot and 0.4950 on file names. Both
changes sit inside the ±0.01 noise band and point opposite ways, so there is no
effect found. The pilot interval barely reaches zero, though: a small loss is
possible. On Thingiverse, 150 of 2,977 models replaced: file-name nDCG -0.0020
[-0.0056, +0.0014] against that cache.

**Mixed half old, half new.** No worse than `p16-384-h1`:

| | re-embed that changes nothing | `p16-384-h1` | `p16-384-k352-h1` |
|---|---|---|---|
| new vectors' share of `/similar` top 10, old query | 0.508 | 0.515 | 0.519 |
| the same, new query | 0.499 | 0.520 | 0.524 |
| text top 10, new half's gain over its share when all old | +0.0021 | +0.0063 | +0.0053 |

In a full index (`view_head_quality.crowding`), the `/similar` top-10 places new
models hold, as a ratio to the control's:

| new models | asked from | `p16-384-h1` | `p16-384-k352-h1` |
|---|---|---|---|
| library, 501 of 3,071 | old models | 0.994 [0.965, 1.022] | 0.991 [0.964, 1.021] |
| | new models | 1.120 [1.067, 1.175] | 1.123 [1.066, 1.180] |
| Thingiverse, 150 of 2,977 | old models | 0.870 [0.807, 0.936] | 0.831 [0.774, 0.893] |
| | new models | 1.000 [0.836, 1.192] | 1.018 [0.870, 1.189] |

On Thingiverse the bias `p16-384-h1` already has, new models too rare among old
ones' neighbours, looks slightly larger. The intervals overlap.

## The models most at risk

- **Pale meshes lose nothing.** Mesh pixels do reach the backdrop's level, but
  over 8,016 views no patch judged blank had more than 5% of its pixels outside
  the dither (in 16 px blocks of the 512 px render).
- **Thin ones lose little.** The emptiest 5% of models (10% of the frame
  covered) lose 0.0021 of held-out cosine against `p16-384-h1`, the mean loss
  over all models being 0.0022. Two of 1,002 models lose more than 0.01:
  `32MM_Floor1` (0.9838 to 0.9722) and `SCALE THE BUGS down to 80percent`, a line
  of text and the worst model of both heads (0.9408 to 0.9307). Next is
  `dk-r-hand-chain-extralong` (0.9758 to 0.9665). Spears, staffs and pikes move
  by 0.0012 or less.
- **Full ones** cover up to 72% of the frame and lose 0.0014 on average:
  `32mm_Ziadtroks_Eye` 0.9751 to 0.9738, `xyzCalibration_cube` 0.9739 to 0.9710.
  The 64 blanks on top of the mesh are what covers these.

## A changed backdrop

The backdrop is asked for as white and comes out as a dithered 235. It is part
of the render recipe. `embedder.check_backdrop` wants 90% of each view's
outermost pixels within 1 of 235 (the lowest of 8,016 views had 99.2%). If not,
the file fails with the reason and no vector is written.

## End to end

`eval/out/idx5x/bench_index.py`, arbiter off, cold cache, files on the internal
NVMe, B. Seconds per model after the first 8 files:

| sample | main at 9f63610 | `p16-384-h1` | `p16-384-k352-h1` | over `p16-384-h1` | over main |
|---|---|---|---|---|---|
| `sample60`, 2 rounds | 1.399, 1.442 | 1.217, 1.214 | 1.151, 1.103 | 1.08x | 1.26x |
| `lib120`, 110 models, 1 round | 1.561 | 1.333 | 1.292 | 1.03x | 1.21x |

View preprocessing plus forward, per model: 452, 210 and 128 ms on `sample60`;
494, 219 and 135 on `lib120`. Pose embedding, 690 to 770 ms, is untouched and
hides part of it: on `lib120` it came out 19 ms slower in the last arm by chance,
a quarter of the 84 ms saved. Up picks agree with main on 60 of 60 in both
rounds, and on 109 of 110 (`p16-384-h1`: 110).

`--compile` works, with one 25 s compile for all lengths, and gains little on the
forward alone: 98 against 104 ms at 64 blanks.
