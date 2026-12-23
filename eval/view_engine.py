"""Is the TensorRT view engine (`src/trt_engine.py`) still faster than torch, and
how far are its vectors from torch's? Rerun after a new GPU, TensorRT version or
`trt_engine.BUILD`.

    eval/view_engine.py --renders embed-cache512/renders/512px-8v-e20-ev2

Both sides get the same saved renders. Needs the 4060 to itself for the timing,
and `trt_engine.PACKAGES`.
"""
import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import common  # noqa: F401 - puts the repo on sys.path

import torch

from src import trt_engine
from src.embedder import VisionTower, ViewTower
from src.identity import VIEW_RECIPES

VIEWS = 8


def ms_per_call(tower, images, seconds=3):
    torch.cuda.synchronize()
    start, n = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        tower(images)
        torch.cuda.synchronize()
        n += 1
    return 1e3 * (time.perf_counter() - start) / n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--n", type=int, default=800, help="images for the drift")
    parser.add_argument("--rounds", type=int, default=5)
    space, recipes = next(iter(VIEW_RECIPES.items()))
    parser.add_argument("--model", default=f"{space}+{recipes[-1]}")
    args = parser.parse_args()

    engine = ViewTower(args.model, "cuda")
    if not isinstance(engine.forward, trt_engine.Engine):
        sys.exit("no engine to measure")

    class Torch(ViewTower):
        _open = VisionTower._open

    torch_tower = Torch(args.model, "cuda")
    files = sorted(args.renders.glob("*_view*.*"))
    files = files[::max(1, len(files) // args.n)][:args.n]
    images = [np.asarray(Image.open(f).convert("RGB")) for f in files]

    drift = []
    for batch in itertools.batched(images, VIEWS):
        a, b = (t(batch).double() for t in (engine, torch_tower))
        drift.append(1 - torch.cosine_similarity(a, b))
    q = torch.cat(drift).quantile(torch.tensor([.5, .99, 1.]).double().cuda())
    print(f"1 - cosine to torch, {len(images)} renders: median {q[0]:.1e}, "
          f"p99 {q[1]:.1e}, max {q[2]:.1e}")

    times = {"torch": [], "engine": []}
    for _ in range(args.rounds):
        times["torch"].append(ms_per_call(torch_tower, images[:VIEWS]))
        times["engine"].append(ms_per_call(engine, images[:VIEWS]))
    for name, t in times.items():
        print(f"{name:7} {statistics.median(t):6.1f} ms per {VIEWS} views "
              f"({min(t):.1f} to {max(t):.1f}), resize and head included")


if __name__ == "__main__":
    main()
