# The 384 px view tower as a TensorRT engine

*2026-12-22. RTX 4060 Laptop, `performance` profile unless said, arbiter off.
Drift and search quality: 1,002 models of embed-cache512 (8 views, 512 px),
rendered once through the production `Renderer` and embedded from the same
arrays by both runtimes. End to end: `sample60`, 60 STLs on local NVMe matched
to embed-cache512's file sizes, cold cache. `eval/view_engine.py` reruns the
forward timing and the drift.*

A view recipe's tower (`embedder.ViewTower`) runs as a TensorRT fp16 engine when
the packages are installed. The head, the text tower and the pose tiles stay in
torch.

    uv pip install --python .venv/bin/python tensorrt-cu12 onnx

That is 6.3 GB. Without it the tower runs in torch and the run says so once.

## Speed

| 8 views, tower only | ms | |
|---|---|---|
| torch fp16 | 216.8 (216.6 to 217.6) | |
| TensorRT fp16 | 147.2 (145.0 to 149.1) | **1.47x** |

Five interleaved rounds after a 30 s soak. 16 views: 1.42x.

**End to end it is worth little by itself: 1.181 to 1.149 s/model, 1.03x, one
round.** The parent spends 62 ms/model less embedding views, and half of that
turns into waiting for the render child. The saving becomes wall time only as
far as the 4060 is what the run waits for.

## What the first run costs

The engine is built on first use, in 25 s (two builds), and that `Embedder`
takes 30 s to start instead of 5. Later starts take 5.4 s. At 70 ms/model the build pays off
after about **370 models** when the 4060 is the bottleneck, and after about 800
at the 32 ms/model measured above. It is stored per machine, in
`~/.cache/mini-classify/tensorrt/` (861 MB), and rebuilt when the GPU, the
TensorRT version, the checkpoint's commit or `trt_engine.BUILD` changes.

VRAM beside the 512 px text and pose tower, 8 views and 12 tiles: 3,828 MiB
against 3,690 in torch.

## Drift

| 1 - cosine, 8,016 views | median | p99 | max |
|---|---|---|---|
| engine against torch, same pixels | 2.4e-04 | 1.4e-03 | 1.3e-02 |
| for scale: 512 px tower, the same model rendered again | 7.4e-04 | 3.8e-03 | 1.7e-02 |

So the runtime moves a view about a third as far as rendering it again does.

| | torch | engine | half and half |
|---|---|---|---|
| nDCG@20, 12 judged queries, unjudged as 0 | 0.871 | 0.869 | 0.869 |
| nDCG@20, 85 file-name queries over 3,071 models | 0.5003 | 0.4985 | 0.4995 |
| top-10 overlap with torch, 174 queries | | 0.989 | 0.995 |

The file-name change is -0.0018, 95% CI [-0.0038, -0.0002]: small, and probably
real. Unlike a re-render, the engine errs in one direction: its scores are
0.00014 lower on average, against a spread of 0.027 within a query. In a half
torch, half engine index the engine's models hold 0.28 points fewer of the text
top-10 places. 6 of 1,002 models change top-1 category, all at margins under
4.4e-04. The front view changes for 4.9%; a re-render changes it for 8%.

On `sample60`, all 60 poses and all 60 top-1 categories match torch.

## Two traps

- **Give TensorRT its own CUDA stream.** Its documentation says the default
  stream, which is the one torch uses, makes it synchronise the device. On its
  own stream a launch returns in 0.6 to 1.1 ms while two forwards run for
  284 ms, which is what keeps two forwards in flight possible.
- **State fp32 in the graph for LayerNorm.** torch's fp16 LayerNorm accumulates
  in fp32 by itself; TensorRT computes in the type the graph gives.

## Variable token counts

`perf/drop-blank-patches` shortens the same forward. This engine takes a fixed
576 tokens, but one engine with a dynamic token dimension works: built for 64 to
576 tokens, it ran 1.37x to 1.53x faster than torch at 100, 160, 232, 400 and
576 tokens, with 8 views and with 4, and 1-cos at most 1.4e-03. No buckets are
needed. It takes patch embeddings rather than pixels, one length per call, and
a pooling head written without `nn.MultiheadAttention`, whose export freezes
the token count. A scratch experiment; nothing of it is in the code.
