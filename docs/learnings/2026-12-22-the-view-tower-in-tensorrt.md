# The 384 px view tower as a TensorRT engine

*2026-12-22 and 23. RTX 4060 Laptop, arbiter off, power profile named beside
each timing. Drift and search quality: 1,002 models of embed-cache512 (8 views,
512 px), rendered once through the production `Renderer` and embedded from the
same arrays by both runtimes. End to end: `sample60` and `lib120`, 60 and 110
STLs on local NVMe, cold cache.*

A view recipe's tower (`embedder.ViewTower`) runs as a TensorRT fp16 engine when
the packages are installed, with or without `--compile`. The head, the text
tower and the pose tiles stay in torch.

    uv pip install --python .venv/bin/python tensorrt-cu12 onnx

That is 6.3 GB. Without it the tower runs in torch and the run says so once.

## Speed

Tower only, 8 views, runs interleaved, median ms:

| | torch | `torch.compile` | TensorRT | |
|---|---|---|---|---|
| `performance`, 5 rounds | 216.8 | | 147.2 | **1.47x** over torch |
| `balanced`, 4 rounds | 245.5 | 231.8 | 153.6 | **1.51x** over compiled, 1.60x over torch |
| `balanced`, a second build, warmer card, 4 rounds | 263.3 | 241.8 | 164.0 | 1.47x and 1.61x |

16 views: 1.42x over torch (`performance`).

**End to end it is worth 1.25x where the 4060 is what the run waits for, and
little where it is not.** Seconds per model after the first 8 files, #38 with
and without the engine:

| on top of | sample | profile | torch | engine | gain |
|---|---|---|---|---|---|
| **PRs #34 to #38 and #40, `--compile`, 4 rounds in 2 jobs** | `lib120` | `balanced` | 0.312, 0.313, 0.290, 0.306 | 0.249, 0.244, 0.242, 0.243 | **1.25x** |
| #38 alone, `--compile`, 1 round | `lib120` | `balanced` | 1.267 | 1.221 | 1.04x |
| #38 alone, 1 round | `lib120` | `balanced` | 1.347 | 1.318 | 1.02x |
| #38 alone, 1 round each | `sample60` | `performance`, `balanced` | 1.181, 1.287 | 1.149, 1.187 | 1.03x, 1.08x |
| #38 and #35, 1 round | `lib120` | `balanced` | 1.066 | 1.022 | 1.04x |
| #38 and #35, 1 round | `sample60` | `balanced` | 0.895 | 0.867 | 1.03x |

The first row's jobs gave 1.27x and 1.23x; the second ran the engine on torch's
CUDA stream, as it ships, the first on its own.

`perf/drop-blank-patches` (#42) shortens the same forward and wins here once it
is warm: 0.218 to 0.232 on the same PRs, sample and profile, in separate jobs
(`r2-c1`, `r2-c2`, `r2-n1`, `r2-n2`) on another merge of them, where #38 alone
ran as fast. It needs no extra packages. Start included, the engine is ahead only
under `--compile`, 0.26 to 0.27 against 0.34 to 0.35, because it has nothing to
compile once built. Without `--compile` #42 takes 0.24 to 0.25.

Alone, the pose tiles hold the parent for 700 ms a model and hide most of the
saving, and part of the rest becomes waiting for the render child. With the
other PRs in, the driver waited 261 ms a model for the 4060 in torch and 195 ms
with the engine. The rows with one round are inside or near the spread between
runs, and those without `--compile` predate #38's refitted head, which costs the
same. `--compile` is what embed-cache512 records, so the first two rows are what
a run on it gets.

Poses and top-1 categories, engine against torch: 110 and 109 of 110 on the
first row in all four rounds, 108 and 107 on the second, 60 and 60 of 60 on
`sample60`. Pose tiles never see the engine; a pose that moves has moved with the
draw order.

## What the first run costs

The engine is built on first use, in 25 to 29 s, and that `Embedder` takes 30 to
35 s to start instead of 5. Later starts take 5.4 s. While it builds the process
peaks at 3,938 MiB of VRAM. The engine is stored per machine, in
`~/.cache/mini-classify/tensorrt/` (861 MB), and rebuilt when the GPU, the
TensorRT version, the checkpoint's commit or `trt_engine.BUILD` changes. The old
file is deleted, so two environments with different TensorRT versions that take
turns on one machine rebuild at every turn. A build that fails is tried again at
the next start, because the cause can be another process holding the VRAM.

The first run gets that back after about **450 models** where the engine saves
about 61 ms a model (the first row above), and after about 600 at the 46 ms of the
second. Smaller libraries gain on the next run.

VRAM beside the 512 px text and pose tower, 8 views and 12 tiles: 3,828 MiB
against 3,690 in torch.

## Drift

| 1 - cosine | views | median | p99 | max |
|---|---|---|---|---|
| engine against torch, same pixels | 8,016 | 3.0e-04 | 1.8e-03 | 1.5e-02 |
| 512 px tower, the same model rendered again | 8,016 | 7.4e-04 | 3.8e-03 | 1.7e-02 |
| torch against torch, two runs, another draw order (`sample60`) | 480 | 3.1e-04 | 2.6e-03 | 4.7e-03 |
| torch against torch, a rerun of one eager `sample60` run, the worst pair | 480 | 0 | 1.2e-03 | 2.3e-03 |
| torch against torch, the same pixels twice | 984 | 0 | 0 | 0 |

So the engine moves a view as far as drawing the models in another order does.
The difference is that a rerun usually moves nothing and the engine moves every
view. On the same pixels torch and the engine each repeat themselves bit for bit,
and so does a fresh build of the engine on the same GPU and TensorRT version.
Whole reruns do so mostly: of seven pairs, three torch and one engine pair were
identical, and in the worst eager one 15 of 60 models moved, by up to 2.3e-03.
Why is not established. In the other engine pair 2 of 110 models moved, by up to
9.7e-04. One torch pair under `--compile` differed in every view, by 4.1e-06 at
most.
Whether two GPUs or versions agree is not known. For scale: the recipe's own
vectors sit 1.4e-02 from the cached 512 px ones they share a cache with.

**The error is the engine's, not torch's.** Against the same tower in fp32, 1,640
views, torch fp16 is off by 5.7e-06 and the engine by 3.2e-04. We did not find
where it comes from. With the graph computing LayerNorm in fp16, the
GELU in fp32, or the attention products in fp32 as NVIDIA's documentation
suggests, the median stayed at 3.5e-04 to 3.9e-04 over 984 views. One of three
builds with fp32 attention products gave 1.5e-04, but the two that were timed ran
1.4x slower. LayerNorm in fp16 also ran 3% slower, on one build.

| | torch | engine | half and half |
|---|---|---|---|
| nDCG@20, 12 judged queries, unjudged as 0 | 0.872 | 0.871 | 0.869 |
| the same, unjudged dropped | 0.884 | 0.886 | 0.884 |
| nDCG@20, 85 file-name queries over 3,071 models | 0.4985 | 0.4969 | 0.4975 |
| top-10 overlap with torch, 174 queries | | 0.984 | 0.994 |

The head is fitted without the kit it scores. The judged queries cover the 279
pilot models still in the cache; 10 or 11 of the 240 places are unjudged in each
of these columns. The file-name change is -0.0017, 95% CI [-0.0039, +0.0003]: no
effect found, though the interval leans one way, and #38's first head, before
its refit, gave -0.0018 [-0.0038, -0.0002].

The drift has a direction. The engine's scores are 0.00029 lower on average,
against a spread of 0.027 within a query, and in a half torch, half engine index
its models hold 0.54 points fewer of the text top-10 places. `/similar` shows no
bias. 17 of 1,002 models change top-1 category, none with a torch margin over
2.5e-03. The front view changes for 5.7%; a fresh render on the 512 px tower
changes it for 8% (`eval/view_head_quality.py`).

## Two things to know before changing it

- **The engine shares torch's CUDA stream, and two forwards still overlap.**
  TensorRT's documentation warns that the default stream makes it synchronise the
  device. It does not here (11.5.0.63): two forwards of 16 views launch in 0.9 and
  0.5 ms and finish after 540, the same as on a stream of its own. A stream of
  its own needs two waits, and leaving out either one gives wrong vectors.
- **Do not check a new engine on noise images.** The tower sees all noise as
  nearly the same picture: two different ones agree at up to 0.9988, so an
  engine that mixed its rows up would pass. The eight smooth blobs used instead
  agree at 0.9926 at most, and the engine matches torch on them at 0.9992.
  `MIN_COSINE` sits between. Blobs have the same trouble in number: two of 40
  agree at 0.9959, so the GPU test checks the ones in use.

## Variable token counts

`perf/drop-blank-patches` shortens the same forward. This engine takes a fixed
576 tokens, but one engine with a dynamic token dimension works: built for 64 to
576 tokens, it ran 1.37x to 1.53x faster than torch at 100, 160, 232, 400 and
576 tokens, with 8 views and with 4, and 1-cos at most 1.4e-03. No buckets are
needed. It takes patch embeddings rather than pixels, one length per call, and
a pooling head written without `nn.MultiheadAttention`, whose export freezes
the token count. A scratch experiment; nothing of it is in the code.

`eval/view_engine.py` compares the two runtimes on any cache's saved renders. It
times the resize and the head as well, so its milliseconds are not the table's.
On 800 renders of embed-cache512 it gave 248.8 ms against 173.6 (`balanced`).
