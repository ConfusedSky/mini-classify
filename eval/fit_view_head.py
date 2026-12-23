"""Fit a view recipe's head: a cheaper tower's output mapped into the space the
cache is already in (`identity.VIEW_RECIPES`, `embedder.ViewTower`).

Refit whenever the pixels change: a `RECIPE_VERSION` or `EMBED_CACHE_VERSION`
bump, a different `--render-size`, a new tower, or an edit to
`embedder.VisionTower.pooled`. The head learns the difference between two
towers on one set of pixels, so other pixels are a silent loss of accuracy.

  1. Render an even sample of a cache's collection through the production
     `Renderer`, and embed the same arrays with both towers. Resumable:
     `--minutes` ends a sitting, and the next one skips what is done. Sample a
     cache that holds no recipe vectors: `cached`, the production column every
     comparison starts from, is whatever the cache has.

       eval/fit_view_head.py features --cache-dir embed-cache512 --n 800 \\
           --out eval/out/view-head/library

  2. Pick the ridge strength by held-out cosine, whole kits held out: the
     strongest within `TOLERANCE` of the best. Then fit on everything and write
     the weights. CPU, a minute.

       eval/fit_view_head.py fit --train eval/out/view-head/library \\
           --unseen eval/out/view-head/thingiverse --recipe p16-384-h2

     To skip blank background patches as well (`embedder.VisionTower`), embed
     the kept `--pixels` again without them first, for a few amounts left in,
     then `fit` on the directory of the amount you choose:

       eval/fit_view_head.py drop --pixels eval/out/view-head/pixels \\
           --features eval/out/view-head/library --blanks 64 --floor 288 352 \\
           --out eval/out/view-head/drop

  3. Add the recipe's name to `identity.VIEW_RECIPES` (keep the old ones), and
     run `eval/view_head_quality.py` once to score search with it.

Never reuse a recipe's name for new weights: the name is in the cache key, so
old and new vectors would share it.
"""
import argparse
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import rig

from src import pose
from src.cachedir import load_run_params
from src.embed_store import load_embedding_matrix_from_poses
from src.embedder import WEIGHTS, VisionTower, apply_head
from src.identity import split_model

TOWER = "google/siglip2-so400m-patch16-384"
REGISTER_LAYER = 5      # of so400m-patch16-384; chosen by cosine to the full tower
LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
# Cosine is flat over a wide range of strengths, and within it a stronger ridge
# mixes better with the vectors it stands in for (`view_head_quality.mixing`).
TOLERANCE = 0.001
FOLDS = 5
SHARD = 25


# --- 1. features -------------------------------------------------------------

def rel_of(ident):
    return ident.rsplit("|", 2)[0]


def features(args):
    run = argparse.Namespace(**load_run_params(args.cache_dir),
                             cache_dir=args.cache_dir)
    poses = pose.load_pose_cache(args.cache_dir)
    # the cache's own list: walk order, today's filter, and the vectors the
    # production run wrote for the same models
    cached, files, idents, _ = load_embedding_matrix_from_poses(
        poses, run, Path(run.collection_root))
    pick = set(np.linspace(0, len(files) - 1, min(args.n, len(files))).round().astype(int))
    if args.also:
        want = set(Path(args.also).read_text().splitlines())
        pick |= {i for i, ident in enumerate(idents) if rel_of(ident) in want}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {r for f in out.glob("*.npz") for r in np.load(f)["rel"]}
    todo = [i for i in sorted(pick) if rel_of(idents[i]) not in done]
    print(f"{len(pick)} models picked of {len(files)}, {len(todo)} to do", flush=True)
    if not todo:
        return

    def load(i):
        rel = rel_of(idents[i])
        path = next((p for p in (Path(r) / rel for r in args.root) if p.exists()),
                    files[i])
        try:
            return rig.load(path)
        except Exception as e:              # a bad mesh costs the sample one model
            return e

    teacher = rig.embedder(split_model(run.model)[0])
    tower = VisionTower(args.tower, teacher.device)
    renderer = rig.rig(run.render_size, run.views, run.elevations)
    end, rows, n = time.monotonic() + args.minutes * 60, [], 0

    def save():
        if rows:
            r, p, t, c, x = zip(*rows)
            name = f"{zlib.crc32(r[0].encode()):08x}"
            if args.pixels:                 # before the shard that marks it done
                Path(args.pixels).mkdir(parents=True, exist_ok=True)
                np.save(Path(args.pixels) / f"{name}.npy", np.stack(x))
            np.savez(out / f"{name}.npz", rel=np.array(r),
                     pooled=torch.stack(p).cpu().numpy(),
                     target=torch.stack(t).float().cpu().numpy(), cached=np.stack(c),
                     render_size=np.full(len(r), run.render_size))
            rows.clear()

    with ThreadPoolExecutor(1) as ahead:
        nxt = ahead.submit(load, todo[0])
        for k, i in enumerate(todo):
            mesh = nxt.result()
            if k + 1 < len(todo):
                nxt = ahead.submit(load, todo[k + 1])
            if isinstance(mesh, Exception):
                print(f"  skipped {rel_of(idents[i])}: {mesh}", flush=True)
                continue
            images = rig.views(renderer, mesh, poses[idents[i]]["up"])
            rows.append((rel_of(idents[i]), tower.pooled(images),
                         teacher.embed_images(images), cached[i],
                         np.stack(images) if args.pixels else None))
            n += 1
            if len(rows) == SHARD:
                save()
            if time.monotonic() > end:
                break
    save()
    print(f"{n} models this sitting, {len(todo) - k - 1} left", flush=True)


@torch.no_grad()
def register_order(tower, shards):
    """Patch positions, the ones the tower parks global state on first: by the
    norm a blank patch's token reaches after `REGISTER_LAYER`, against its
    image's median, averaged over the images where that position is blank."""
    total = count = 0
    for models in shards:
        for images in models:
            x, shows = tower.tokens(list(images))
            for layer in tower.model.encoder.layers[:REGISTER_LAYER + 1]:
                x = layer(x, None)
            norm = x.float().norm(dim=-1)
            total = total + (norm / norm.median(1, keepdim=True).values * ~shows).sum(0)
            count = count + (~shows).sum(0)
    return (total / count.clamp(min=1)).argsort(descending=True, stable=True)


def drop(args):
    """`features` again from its `--pixels`, without the blank patches: one
    directory per `--blanks` and `--floor`, `<out>-<blanks>-<floor>`, with the
    patch order beside the shards for `fit` to put in the recipe."""
    from safetensors.torch import load_file, save_file

    names = sorted(f.stem for f in Path(args.features).glob("*.npz"))
    load = lambda name: np.load(Path(args.pixels) / f"{name}.npy")
    tower = VisionTower(args.tower, "cuda")
    if args.order:
        order = load_file(args.order)["order"]
    else:
        skip = set(Path(args.skip).read_text().splitlines()) if args.skip else set()
        rels = {n: np.load(Path(args.features) / f"{n}.npz")["rel"] for n in names}
        # one or two models from every shard: shards are in walk order
        order = register_order(tower, (
            load(n)[[i for i, r in enumerate(rels[n]) if r not in skip][:2]]
            for n in names)).cpu()
    tower.rank = order.to(tower.device).long().argsort()
    outs = {(b, f): Path(f"{args.out}-{b}-{f}")
            for b in args.blanks for f in args.floor}
    for (b, f), out in outs.items():
        out.mkdir(parents=True, exist_ok=True)
        save_file({"order": order.to(torch.int16)}, out / "order.safetensors",
                  metadata={"blanks": str(b), "floor": str(f)})
    seconds, n = dict.fromkeys(outs, 0.0), 0
    with ThreadPoolExecutor(1) as ahead:
        nxt = ahead.submit(load, names[0])
        for k, name in enumerate(names):
            pixels = nxt.result()
            if k + 1 < len(names):
                nxt = ahead.submit(load, names[k + 1])
            z = dict(np.load(Path(args.features) / f"{name}.npz"))
            for arm, out in outs.items():
                (tower.blanks, tower.floor), start = arm, time.perf_counter()
                p = [tower.pooled(list(images)).cpu() for images in pixels]
                seconds[arm] += time.perf_counter() - start
                np.savez(out / f"{name}.npz", **{**z, "pooled": torch.stack(p).numpy()})
            n += len(pixels)
    for (b, f), s in seconds.items():
        print(f"{b} blanks, {f} patches at least: {s / n * 1e3:.1f} ms a model, upload included")


def load_features(d):
    """{rel, pooled, target, cached, render_size} over a features directory, in
    path order."""
    shards = [np.load(f) for f in sorted(Path(d).glob("*.npz"))]
    z = {k: np.concatenate([s[k] for s in shards]) for k in shards[0].files}
    order = np.argsort(z["rel"])
    return {k: v[order] for k, v in z.items()}


# --- 2. the fit --------------------------------------------------------------

def kit(rel):
    """publisher/kit: poses of one sculpt must not straddle a split."""
    return "/".join(rel.split("/")[:-1][:2]) or rel


def folds(rels):
    return np.array([zlib.crc32(kit(r).encode()) % FOLDS for r in rels])


def flat(a):
    return torch.from_numpy(a.reshape(-1, a.shape[-1])).double()


def fit_head(p, t, lam):
    """Closed-form ridge on the residual; `lam` None fits the offset alone."""
    m, s = p.mean(0), p.std(0) + 1e-6
    d = t - torch.nn.functional.normalize(p, dim=-1)
    b = d.mean(0)
    if lam is None:
        return m, s, torch.zeros(p.shape[1], t.shape[1], dtype=p.dtype), b
    z = (p - m) / s
    eye = torch.eye(z.shape[1], dtype=z.dtype)
    return m, s, torch.linalg.solve(z.T @ z + lam * len(z) * eye, z.T @ (d - b)), b


def mean_length(v):
    """How alike a set of unit vectors is: the length of their mean."""
    return np.linalg.norm(v.reshape(-1, v.shape[-1]).mean(0))


def cross_fit(z, lam):
    """Every model's vectors from a head that never saw its kit, and the shift.

    A regression guesses towards the mean, so its vectors are more alike than
    the ones they stand in for, and in a cache holding both they crowd
    `/similar`. `b - shift * mean` moves them back out until they are as alike
    as the target's. Only held-out vectors show how far: on its own training
    models a head hardly shrinks."""
    f, parts = folds(z["rel"]), []
    for k in range(FOLDS):
        t = flat(z["target"][f != k])
        parts.append((f == k, flat(z["pooled"][f == k]), t.mean(0),
                      fit_head(flat(z["pooled"][f != k]), t, lam)))

    def at(shift):
        out = np.empty_like(z["target"])
        for rows, p, mean, (m, s, W, b) in parts:
            out[rows] = apply_head(p, m, s, W, b - shift * mean).float() \
                .numpy().reshape(out[rows].shape)
        return out

    lo, hi = -0.2, 0.2
    for _ in range(12):
        mid = (lo + hi) / 2
        alike = mean_length(at(mid)) > mean_length(z["target"])
        lo, hi = (mid, hi) if alike else (lo, mid)
    return at(mid), mid


def report(name, v, t):
    c = (v * t).sum(-1)
    per_model = c.mean(1)
    print(f"  {name:22} cosine {c.mean():.4f}   worst 5% of models "
          f"{np.percentile(per_model, 5):.4f}   worst {per_model.min():.4f}   "
          f"mean length {mean_length(v):.4f}, target {mean_length(t):.4f}")
    return c.mean()


def fit(args):
    from safetensors import safe_open
    from safetensors.torch import save_file

    z = load_features(args.train)
    (size,) = set(z["render_size"].tolist())      # one recipe, one render size
    n_kits = len({kit(r) for r in z["rel"]})
    print(f"{len(z['rel'])} models, {n_kits} kits; {FOLDS} folds by kit, "
          f"against {args.space} on the same pixels")
    report("production cache", z["cached"], z["target"])
    raw = z["pooled"] / np.linalg.norm(z["pooled"], axis=-1, keepdims=True)
    report("no head", raw, z["target"])
    report("offset only", cross_fit(z, None)[0], z["target"])
    scores, shifts = {}, {}
    for lam in LAMBDAS:
        v, shifts[lam] = cross_fit(z, lam)
        scores[lam] = report(f"ridge {lam:g}", v, z["target"])
    lam = max(k for k in LAMBDAS if scores[k] >= max(scores.values()) - TOLERANCE)
    print(f"chosen: ridge {lam:g}, shift {shifts[lam]:.4f}")

    t = flat(z["target"])
    m, s, W, b = fit_head(flat(z["pooled"]), t, lam)
    m, s, W, b = (x.float() for x in (m, s, W, b - shifts[lam] * t.mean(0)))
    WEIGHTS.mkdir(exist_ok=True)
    path = WEIGHTS / f"{args.recipe}.safetensors"
    if path.exists() and not args.overwrite:
        sys.exit(f"{path} exists: a refit takes a new recipe name (docstring)")
    tensors = {"m": m, "s": s, "W": W.half().contiguous(), "b": b}
    metadata = {"tower": args.tower, "space": args.space, "ridge": f"{lam:g}",
                "models": str(len(z["rel"])), "render_size": str(size)}
    if (dropped := Path(args.train) / "order.safetensors").exists():
        with safe_open(dropped, "pt") as f:     # `pooled` is what `drop` kept
            tensors["order"] = f.get_tensor("order")
            metadata |= f.metadata()
    save_file(tensors, path, metadata=metadata)
    print(f"wrote {path}")
    if args.unseen:
        u = load_features(args.unseen)
        print(f"{len(u['rel'])} models of a collection the head never saw:")
        report("production cache", u["cached"], u["target"])
        for name, w in (("head, as fitted", W), ("head, as written", W.half().float())):
            v = apply_head(flat(u["pooled"]).float(), m, s, w, b)
            report(name, v.numpy().reshape(u["target"].shape), u["target"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tower", default=TOWER)
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("features")
    p.add_argument("--cache-dir", required=True,
                   help="a finished cache: its models, their poses and its "
                        "render settings are what gets sampled")
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--also", help="file of extra collection-relative paths")
    p.add_argument("--root", action="append", default=[],
                   help="look here first, a partial copy of the collection "
                        "(repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--pixels",
                   help="also keep the rendered arrays here, one .npy per shard "
                        "in the shard's order (6 MB a model at 8 views of 512 px), "
                        "to fit another tower on the same pixels: a second render "
                        "is not bit-identical")
    p.add_argument("--minutes", type=float, default=600)
    p = sub.add_parser("drop")
    p.add_argument("--pixels", required=True)
    p.add_argument("--features", required=True, help="the shards those pixels are of")
    p.add_argument("--blanks", type=int, nargs="+", required=True)
    p.add_argument("--floor", type=int, nargs="+", default=[0])
    p.add_argument("--out", required=True)
    p.add_argument("--order", help="an order.safetensors to use, not a new one")
    p.add_argument("--skip", help="file of collection-relative paths to keep out "
                                  "of the order, a sample it will be scored on")
    p = sub.add_parser("fit")
    p.add_argument("--train", required=True)
    p.add_argument("--unseen")
    p.add_argument("--recipe", required=True)
    p.add_argument("--space", default="google/siglip2-so400m-patch16-512")
    p.add_argument("--overwrite", action="store_true",
                   help="only before any cache holds this recipe's vectors")
    args = parser.parse_args()
    if args.step == "features":
        features(args)
        rig.exit_without_teardown()
    elif args.step == "drop":
        drop(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
