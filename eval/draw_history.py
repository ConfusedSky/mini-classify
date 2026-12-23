"""What in the draw history does a render depend on: which meshes were drawn
before it, or only how many frames?

Five target models, each after one filler, every model drawing the pipeline's
12 tiles and 8 views. Each arm is its own process, because the state in question
belongs to the Filament engine and nothing resets it:

  small    the fillers are the smallest models of the sample by extent
  large    the largest, so the same frame count after different meshes
  shifted  `small` again, with one extra frame drawn first
  again    `small` again: what repeating a sequence exactly gives

  cd <checkout> && python <this file> [--data DIR]

Runs the `src/` of the checkout it is started from, so main and a branch are
compared by running it in each.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DATA = Path.home() / "Documents/tests/mini-classify/eval/out/idx5x/sample60"
ARMS = ("small", "large", "shifted", "again")
UP = (0.0, 1.0, 0.0)


def draw(arm, data, out):
    sys.path.insert(0, os.getcwd())
    from src import loader
    from src.messages import RenderConfig
    from src.renderer import Renderer, orbit_camera
    files = sorted(data.rglob("*.stl"))
    meshes = [loader.get(f) for f in files if f.stat().st_size < 40e6]
    meshes.sort(key=lambda lm: np.linalg.norm(np.ptp(lm.tris, axis=(0, 1))))
    middle = len(meshes) // 2
    targets = meshes[middle - 2:middle + 3]
    fillers = meshes[-5:] if arm == "large" else meshes[:5]
    r = Renderer(RenderConfig(
        render_size=512, views=8, elevations=(20.0,), save_renders_dir=None,
        render_format="png", budget_bytes=1 << 29, collection_root=data))
    if arm == "shifted":
        center, radius = r._show(fillers[0], len(meshes), pin=False)
        r._shoot([(center, *orbit_camera(center, radius, 0.0, 0.0))])
    shots = []
    for i, lm in enumerate(m for pair in zip(fillers, targets) for m in pair):
        tiles = [t for row in r.pose_tiles(lm, i) for t in row]
        views = r.views(None, i, UP)
        if i % 2:
            shots.append(tiles + views)
    np.save(out, np.array(shots))
    sys.stdout.flush()
    os._exit(0)                     # never tear the renderer down (CLAUDE.md)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--draw", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.draw:
        draw(args.draw[0], args.data, args.draw[1])
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ARMS:
            subprocess.run([sys.executable, __file__, "--data", str(args.data),
                            "--draw", arm, f"{tmp}/{arm}.npy"], check=True)
        shots = {arm: np.load(f"{tmp}/{arm}.npy") for arm in ARMS}
    sys.path.insert(0, os.getcwd())
    from render_drift import drift
    from src.embedder import Embedder
    e = Embedder(["miniature"], model_name="google/siglip2-so400m-patch16-512")
    vecs = {arm: np.concatenate([e.embed_images(list(m)).float().cpu().numpy() for m in s])
            for arm, s in shots.items()}
    print(f"src from {os.getcwd()}: {shots['small'].shape[0]} models x "
          f"{shots['small'].shape[1]} frames, each arm against `small`")
    for arm in ARMS[1:]:
        d = np.abs(shots[arm].astype(int) - shots["small"])
        cos = drift(vecs[arm], vecs["small"])
        same = (d.reshape(d.shape[0] * d.shape[1], -1).max(1) == 0).sum()
        print(f"  {arm:8s} identical frames {same}/{d.shape[0] * d.shape[1]}, max {d.max()}/255, "
              f"differing {(d > 0).mean():.2%}, over 2/255 {(d > 2).mean():.3%}, "
              f"1-cos median {np.median(cos):.1e} max {cos.max():.1e}")


if __name__ == "__main__":
    main()
