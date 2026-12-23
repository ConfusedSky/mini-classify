"""What in the draw history does a render depend on: which meshes were drawn
before it, how many frames, or the first frame alone?

Five target models, each after one filler, every model drawing the pipeline's
12 tiles and 8 views. Each arm is its own process, because the state in question
belongs to the Filament engine and nothing resets it:

  small    the fillers are the smallest models of the sample by extent
  large    the largest, so the same frame count after different meshes
  shifted  `small` again, with one extra frame drawn first
  again    `small` again: what repeating a sequence exactly gives

Then `large` against `small` once more with one thing changed in both: a stage
switched off, or a blank frame drawn before any mesh. Identical frames mean the
change removed whatever carried the history.

`large` differs from `small` through the very first mesh, and in sample60 only
the smallest is known to leave a mark on the shadows. On other --data the two
can match and prove nothing.

It draws through Open3D, which `shifted` and the changes need for its blank
frame and its switches. MINI_RENDERER=module runs the other arms on our module.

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
CHANGES = {
    "shadows off": lambda r: r.scene.view.set_shadowing(
        False, r.scene.view.ShadowType.PCF),
    "ambient occlusion off": lambda r: r.scene.view.set_ambient_occlusion(False),
    "post-processing off": lambda r: r.scene.view.set_post_processing(False),
    "a blank frame first": lambda r: r.render_to_image(),
}
UP = (0.0, 1.0, 0.0)


def draw(arm, data, out, change):
    sys.path.insert(0, os.getcwd())
    from src import loader
    from src.messages import RenderConfig
    from src.renderer import Renderer
    files = sorted(data.rglob("*.stl"))
    meshes = [loader.get(f) for f in files if f.stat().st_size < 40e6]
    meshes.sort(key=lambda lm: np.linalg.norm(np.ptp(lm.tris, axis=(0, 1))))
    middle = len(meshes) // 2
    targets = meshes[middle - 2:middle + 3]
    fillers = meshes[-5:] if arm == "large" else meshes[:5]
    r = Renderer(RenderConfig(
        render_size=512, views=8, elevations=(20.0,), save_renders_dir=None,
        render_format="png", budget_bytes=1 << 29, collection_root=data))
    if change:
        CHANGES[change](r.scene._renderer)
    if arm == "shifted":
        r.scene._renderer.render_to_image()
    shots = []
    for i, lm in enumerate(m for pair in zip(fillers, targets) for m in pair):
        tiles = [t for row in r.pose_tiles(lm, i) for t in row]
        views = r.views(None, i, UP)
        if i % 2:
            shots.append(tiles + views)
    np.save(out, np.array(shots))
    sys.stdout.flush()
    os._exit(0)                     # never tear the renderer down (CLAUDE.md)


def pixels(a, b):
    d = np.abs(a.astype(int) - b)
    frames = d.shape[0] * d.shape[1]
    same = (d.reshape(frames, -1).max(1) == 0).sum()
    return (f"identical frames {same}/{frames}, max {d.max()}/255, "
            f"differing {(d > 0).mean():.2%}, over 2/255 {(d > 2).mean():.3%}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--draw", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.draw:
        arm, out, change = args.draw
        draw(arm, args.data, out, change)
    ours = os.environ.setdefault("MINI_RENDERER", "open3d") != "open3d"
    arms = [a for a in ARMS if not (ours and a == "shifted")]
    changes = {} if ours else CHANGES
    with tempfile.TemporaryDirectory() as tmp:
        def shoot(arm, change=""):
            subprocess.run([sys.executable, __file__, "--data", str(args.data),
                            "--draw", arm, f"{tmp}/shots.npy", change], check=True)
            return np.load(f"{tmp}/shots.npy")
        shots = {arm: shoot(arm) for arm in arms}
        changed = {c: pixels(shoot("large", c), shoot("small", c)) for c in changes}
    sys.path.insert(0, os.getcwd())
    from render_drift import drift
    from src.embedder import Embedder
    e = Embedder(["miniature"], model_name="google/siglip2-so400m-patch16-512")
    vecs = {arm: np.concatenate([e.embed_images(list(m)).float().cpu().numpy() for m in s])
            for arm, s in shots.items()}
    print(f"src from {os.getcwd()}: {shots['small'].shape[0]} models x "
          f"{shots['small'].shape[1]} frames, each arm against `small`")
    for arm in arms[1:]:
        cos = drift(vecs[arm], vecs["small"])
        print(f"  {arm:8s} {pixels(shots[arm], shots['small'])}, "
              f"1-cos median {np.median(cos):.1e} max {cos.max():.1e}")
    print("`large` against `small`, changed alike in both")
    for change, line in changed.items():
        print(f"  {change:22s} {line}")


if __name__ == "__main__":
    main()
