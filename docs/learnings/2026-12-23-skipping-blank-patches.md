# Skipping blank patches: the 384 px view tower at two thirds the cost

*2026-12-22 to 2026-12-23. `eval/fit_view_head.py drop`,
`eval/view_head_quality.py --against`. Cache: `embed-cache512` (SigLIP-2 at
512 px, 8 of its views). Pixels: 1,002 of its models through the production
`Renderer`, the same arrays the `p16-384-h1` head was fitted on, plus 150
Thingiverse models from `embed-cache-test`. RTX 4060 Laptop. Times marked B
ran on the `balanced` power profile, the rest on `performance`.*

About 70% of a view is backdrop. `p16-384-k352-h1` runs
`siglip2-so400m-patch16-384` on at least 352 of 576 patches, and maps the
result into the 512 px space with a head fitted on exactly that. It is a view
recipe like `p16-384-h1`: new vectors go into an existing cache, and nothing
old needs re-embedding.

**It takes the view forward from 210 to 128 ms per model, which is 1.08x end to
end on `sample60` over `p16-384-h1` and 1.26x over main. Search and mixing are
level with `p16-384-h1` within noise.** With `--compile`, the compile takes about
9 s longer, so runs under about 130 to 190 new models end up slower than with
`p16-384-h1`.

The at-risk, pale-mesh, longer-list and forward-timing scripts were one-offs and
are not in the repo; their numbers are only here.

## What is kept

Every patch that shows the mesh, then blank ones in a fixed order until the
view has 352, and never fewer than 64 blank ones. The fullest view sets one
length for its model: 352 for 82% of the library models, up to 504 for the
rest, 359 on average (Thingiverse: 81%, up to 490).

Blank patches are not idle. The tower parks global state on them at habitual
positions, so the order is measured: which positions reach the largest token
norm, while blank, after encoder layer index 5, over 82 models outside the
pilot. The layer comes from an earlier screen of this tower at 64 blanks, cosine
to the whole tower on calibration models: 0.979 for index 5, against 0.962,
0.949 and 0.952 for 2, 11 and 18.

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
  four models in five sit at 352 anyway, so the split went. That is the shipped
  code: 133 ms (B), cosine 0.9829 at the same ridge.
- One view to a forward is slower, 124 ms against 104 at 64 blanks.

The shipped head uses `fit`'s own rule, the strongest ridge within 0.001 of the
best and then the shift that keeps old and new vectors equally alike: 0.9822,
against 0.9844 for `p16-384-h1` by the same rule. On Thingiverse, which neither
head saw: 0.9803 against 0.9828.

**A longer list costs no accuracy.** The fullest view sets the length for the
whole call, so a run with more views per model can keep more than the head was
fitted on. On 201 library models, a call shared with another model's 8 views
changes cosine by +0.0001, and floors of 384 to 576 by +0.0005 to +0.0009 (the
shipped head, which has seen these models). Keeping less is what hurts: -0.0017
at a floor of 304.

## Search

Scored for that one setting and no other. Each model by a head that never saw
its kit.

| | `p16-384-h1` | `p16-384-k352-h1` | change, 95% |
|---|---|---|---|
| pilot nDCG@20, 12 queries, unjudged as 0 | 0.872 | 0.867 | -0.0045 [-0.0098, +0.0002] |
| pilot, unjudged dropped | 0.884 | 0.877 | -0.0072 [-0.0155, +0.0011] |
| file-name nDCG@20, 85 queries, 3,071 models | 0.4985 | 0.5032 | +0.0047 [-0.0017, +0.0114] |
| top-10 overlap with the cached vectors, 174 queries | 0.909 | 0.905 | |
| front view as cached | 0.701 | 0.694 | |

The cached vectors score 0.881 on the pilot and 0.4950 on file names. All three
changes sit inside the ±0.01 noise band and the two label sets point opposite
ways, so there is no effect found. The pilot intervals barely reach zero, though,
and twelve queries cannot rule out a loss of 0.01. On Thingiverse, 150 of 2,977
models replaced: file-name nDCG 0.5112 against `p16-384-h1`'s 0.5118, change
-0.0006 [-0.0017, +0.0001]. The front view is as cached for 59% of those 150,
against 64% with `p16-384-h1` and 85% for a re-embed that changes nothing.

**Mixed half old, half new.** Level with `p16-384-h1`:

| | re-embed that changes nothing | `p16-384-h1` | `p16-384-k352-h1` |
|---|---|---|---|
| new vectors' share of `/similar` top 10, old query | 0.507 | 0.514 | 0.520 |
| the same, new query | 0.502 | 0.516 | 0.520 |
| text top 10, new half's gain over its share when all old | +0.0009 | +0.0012 | +0.0032 |

The last row depends on the draw: other splits gave +0.0063 and +0.0053.

In a full index (`view_head_quality.crowding`), the `/similar` top-10 places new
models hold, as a ratio to the control's. The change is paired over new models:

| new models | asked from | `p16-384-h1` | `p16-384-k352-h1` | change, 95% |
|---|---|---|---|---|
| library, 501 of 3,071 | old models | 0.997 | 0.996 | -0.001 [-0.020, +0.019] |
| | new models | 1.115 | 1.107 | -0.008 [-0.043, +0.027] |
| Thingiverse, 150 of 2,977 | old models | 0.870 | 0.853 | -0.017 [-0.047, +0.014] |
| | new models | 1.000 | 1.018 | +0.018 [-0.103, +0.133] |

On Thingiverse new models are already too rare among old ones' neighbours with
`p16-384-h1`. This recipe leans the same way a little further. With every old
model asked instead of 1,500 the change is -0.024 [-0.051, +0.003] (a one-off script;
`crowding` asks 1,500).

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
outermost pixels within 1 of 235 (the lowest of 8,016 views had 99.2%; in the
27,040 JPEG renders kept in `embed-cache512`, a mesh reaches the edge in 8 and
covers at most 2% of it). If not, the file fails with the
reason and no vector is written. The run goes on, so a backdrop that moved for
good fails every file.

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
a quarter of the 84 ms saved. Rounds of one arm differ by up to 4%, so a single
round's 1.03x is no effect found by itself; the stage time is the evidence there.

**With `--compile`**, which `embed-cache512` is built with, 1 round, B:

| sample | main | `p16-384-h1` | `p16-384-k352-h1` | over `p16-384-h1` | over main |
|---|---|---|---|---|---|
| `sample60`, after 8 files | 1.292 | 1.167 | 1.105 | 1.06x | 1.17x |
| `sample60`, all files | 1.417 | 1.283 | 1.360 | 0.94x | 1.04x |
| `lib120`, after 8 files | 1.527 | 1.251 | 1.210 | 1.03x | 1.26x |
| `lib120`, all files | 1.577 | 1.300 | 1.330 | 0.98x | 1.19x |

One compile covers every length, but it takes about 9 s longer than
`p16-384-h1`'s, so a run shorter than about 130 to 190 new models is slower than
with that recipe. On the forward alone compiling gains little: 98 against 104 ms
at 64 blanks.

**Up picks.** Eager, they agree with main on 60 of 60 in both rounds and on 109
of 110 (`p16-384-h1`: 110). Compiled, 60 of 60 and 107 of 110 (109). The recipe
does not touch pose tiles: in one eager round every pose margin equals
`p16-384-h1`'s to the last digit. In the others the margins move by up to 0.22.
One recipe's own margins do that too: by up to 0.15 (`p16-384-h1`) and 0.20
between the two eager `sample60` rounds, with no pick flipped, and between the
eager and the compiled `lib120` run by up to 0.23 and 0.17, with 1 and 2 of 110
flipped. Compiling alone is not the cause, since main moves by 0.02 at most
there. The likely one is draw order: faster views change which frame the child
draws next, and Filament's pixels depend on that. No run logged the order.
