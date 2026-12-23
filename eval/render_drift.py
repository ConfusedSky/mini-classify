"""How far does a change to the renderer move the embeddings, against how far
main moves them on its own?

`capture` renders and embeds a sample with the `src/` of the checkout it is run
from, so two checkouts are compared by running it once in each. `compare` reads
the captures and prints view drift (1 - cosine), pose picks, and accuracy.

  cd <checkout> && python <this file> capture sample60 OUT.npz [--reverse]
  python eval/render_drift.py compare BASE.npz OTHER.npz [OTHER.npz ...]
  python eval/render_drift.py pilot BASE.npz OTHER.npz [OTHER.npz ...]

Samples, all read from the local copies under --data (docs/learnings/
2026-12-22-one-upload-and-an-exact-fit.md says what each is):

  sample60  pose tiles, then views at geometry's pick: the cold path
  labels    pose tiles only, for the up-axis labels
  pilot     views only, at embed-cache512's poses: the cached-pose path

`pilot` scores the renderer pilot's queries against embed-cache512's own
vectors for the same models, on judgments already cached. It never asks a judge.

Order matters: Filament draws depend on what was drawn before, so `--reverse`
against the forward run is the floor any A/B has to be read against.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path.home() / "Documents/tests/mini-classify"
MODEL = "google/siglip2-so400m-patch16-512"
CACHE = MAIN / "embed-cache512"


def cached_ups():
    poses = json.loads((CACHE / "pose-cache.json").read_text())
    return {k.rsplit("|", 2)[0]: v["up"] for k, v in poses.items()}


def pilot_sample():
    return json.loads((HERE / "renderer_pilot/out/sample.json").read_text())


def sample_files(name, data):
    if name == "sample60":
        return sorted((data / name).rglob("*.stl"), key=lambda f: f.stat().st_size)
    if name == "labels":
        import common
        root = common.collection_root()
        return [data / "library" / l["path"].relative_to(root)
                for l in common.load_labels()]
    return [data / "library" / m["rel"] for m in pilot_sample()["sample"]]


def capture(args):
    sys.path.insert(0, os.getcwd())
    from src import loader, pose
    from src.embedder import Embedder
    from src.messages import RenderConfig
    from src.renderer import Renderer
    print(f"src from {Path(loader.__file__).parent}", flush=True)
    files = sample_files(args.sample, args.data)
    ups = cached_ups() if args.sample == "pilot" else None
    renderer = Renderer(RenderConfig(
        render_size=512, views=8, elevations=(20.0,), save_renders_dir=None,
        render_format="png", budget_bytes=1 << 29, collection_root=args.data))
    embedder = Embedder(["miniature"], model_name=MODEL)

    def embed(images):
        return embedder.embed_images(images).float().cpu().numpy()

    out = {k: [None] * len(files) for k in ("tiles", "views", "geo", "verts")}
    order = range(len(files))
    for i in reversed(order) if args.reverse else order:
        lm = loader.get(files[i])
        out["verts"][i] = len(lm.mesh.vertices)
        if args.sample == "pilot":
            up = ups[str(files[i].relative_to(args.data / "library"))]
        else:
            geo = out["geo"][i] = pose.up_axis_scores(lm.mesh)
            up = pose.UP_CANDIDATES[int(np.argmax(geo))]
            out["tiles"][i] = embed([t for row in renderer.pose_tiles(lm, i) for t in row])
        if args.sample != "labels":
            out["views"][i] = embed(renderer.views(lm, i, up))
        renderer.release(i)
    np.savez(args.out, files=[str(f) for f in files], up_T=embedder.up_T,
             down_T=embedder.down_T,
             **{k: np.stack(v) for k, v in out.items() if v[0] is not None})
    print(f"wrote {args.out}", flush=True)
    sys.stdout.flush()
    os._exit(0)                     # never tear the renderer down (CLAUDE.md)


def picks(q):
    from src import pose
    fused = [pose.combine_up(g, pose.upright_scores(t, q["up_T"], q["down_T"])
                             .reshape(6, -1).mean(1))
             for g, t in zip(q["geo"], q["tiles"])]
    return np.array([f[0] for f in fused]), np.array([f[1] for f in fused])


def drift(a, b):
    return 1 - (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def row(name, d):
    return (f"{name:34s} n={d.size:5d}  median {np.median(d):.1e}  p95 "
            f"{np.percentile(d, 95):.1e}  max {d.max():.1e}")


def compare(args):
    sys.path.insert(0, str(HERE.parent))
    from src import pose
    base, *others = [dict(np.load(f)) for f in args.files]
    labels = None
    if "tiles" in base and "views" not in base:
        import common
        labels = common.load_labels()
        pooled = np.array([l["set"] not in ("hard", "reclaim") for l in labels])
        gold = np.array([l["gold"] for l in labels])
    if "tiles" in base:
        p0, m0 = picks(base)
        if labels:
            print(f"{Path(args.files[0]).stem}: {(p0 == gold)[pooled].sum()}/{pooled.sum()} "
                  f"right, gate {(m0 < pose.MARGIN_THRESHOLD)[pooled].sum()}")
    for f, q in zip(args.files[1:], others):
        assert (q["verts"] == base["verts"]).all()
        name = Path(f).stem
        if "views" in q:
            d = drift(base["views"], q["views"])
            big = q["verts"] > 200_000
            print(row(name, d))
            print(row("  up to 200k vertices", d[~big]))
            print(row("  over 200k vertices", d[big]))
            for i in np.argsort(-d.max(1))[:5]:
                print(f"    {d[i].max():.1e} view {d[i].argmax()}  {q['files'][i]}")
        if "tiles" in q:
            p, m = picks(q)
            gate = (m < pose.MARGIN_THRESHOLD) != (m0 < pose.MARGIN_THRESHOLD)
            print(row(f"  {name} tiles", drift(base["tiles"], q["tiles"])))
            print(f"  picks same {(p == p0).sum()}/{len(p)}, gate crossings {gate.sum()}, "
                  f"margin moved median {np.median(np.abs(m - m0)):.1e}")
            if labels:
                print(f"  {(p == gold)[pooled].sum()}/{pooled.sum()} right, gate "
                      f"{(m < pose.MARGIN_THRESHOLD)[pooled].sum()}")


def cached_views():
    """embed-cache512's own vectors: the pilot sample's, then the whole index
    with the sample's rows in it (-1 for a model `naming.skip` leaves out)."""
    from types import SimpleNamespace
    from src import pose
    from src.cachedir import embeds_dir
    from src.embed_store import load_embedding_matrix_from_poses
    from src.identity import cache_key_from_identity
    params = json.loads((CACHE / "run-params.json").read_text())
    args = SimpleNamespace(**{**params, "cache_dir": str(CACHE)})
    root = Path(params["collection_root"])
    poses = pose.load_pose_cache(args.cache_dir)
    ident = {k.rsplit("|", 2)[0]: k for k in poses}
    rels = [m["rel"] for m in pilot_sample()["sample"]]
    sample = np.stack([np.load(embeds_dir(args.cache_dir) / (cache_key_from_identity(
        ident[r], args, pose.embed_cache_token(poses[ident[r]], args.up_axis)) + ".npy"))
        for r in rels]).astype(np.float32)
    whole, kept, _, _ = load_embedding_matrix_from_poses(poses, args, root)
    row_of = {str(Path(k).relative_to(root)): i for i, k in enumerate(kept)}
    return sample, whole, np.array([row_of.get(r, -1) for r in rels])


def pilot(args):
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE / "renderer_pilot"))
    from src import query
    from src.embedder import Embedder
    cache, whole, rows = cached_views()
    arms = {"embed-cache512": cache}
    for f in args.files:
        q = dict(np.load(f))
        arms[Path(f).stem] = q["views"]
        d, big = drift(cache, q["views"]), q["verts"] > 200_000
        print(row(f"{Path(f).stem} against the cache", d))
        print(row("  over 200k vertices", d[big]))
    names = list(arms)
    print(row(f"{names[2]} against {names[1]}", drift(arms[names[1]], arms[names[2]])))

    judged = {}
    for f in sorted((HERE / "renderer_pilot/out").glob("judgments_glm*.json")):
        judged.update({k: v["relevance"] for k, v in json.loads(f.read_text()).items()
                       if "relevance" in v})
    queries = list(pilot_sample()["queries"])
    extra = [l.strip() for l in (HERE.parent / "categories.txt").read_text().splitlines()
             if l.strip()]
    emb = Embedder(["miniature"], model_name=MODEL)
    templates = ["a 3D render of a {} miniature", "a photo of a {} figurine",
                 "a tabletop miniature of a {}"]

    def text(q):
        v = emb._embed_raw([t.format(q) for t in templates]).float().cpu().numpy().mean(0)
        return v / np.linalg.norm(v)
    bank = {q: text(q) for q in dict.fromkeys(queries + extra)}

    def order(M, q, k=None):
        sims = query.score(M, bank[q][:, None], "softmax")[:, 0]
        return [int(i) for i in query.rank(sims, top=k or len(sims)).order]

    def ndcg(q, ranked):
        ideal = sorted((v for k, v in judged.items() if k.startswith(q + "|")), reverse=True)
        discount = 1 / np.log2(np.arange(20) + 2)
        gains = np.array([judged.get(f"{q}|{n}", 0) for n in ranked[:20]])
        return gains @ discount / (np.array(ideal[:20]) @ discount[:len(ideal[:20])])

    ranked = {a: {q: order(M, q) for q in queries} for a, M in arms.items()}
    ref = {q: order(cache, q, 10) for q in bank}
    for a, M in arms.items():
        unjudged = sum(f"{q}|{n}" not in judged for q in queries for n in ranked[a][q][:20])
        zero = [ndcg(q, ranked[a][q]) for q in queries]
        dropped = [ndcg(q, [n for n in ranked[a][q] if f"{q}|{n}" in judged]) for q in queries]
        overlap = np.mean([len(set(ref[q]) & set(order(M, q, 10))) for q in bank])
        print(f"{a:28s} nDCG@20 {np.mean(zero):.4f} (unjudged dropped {np.mean(dropped):.4f}, "
              f"{unjudged} unjudged slots), top-10 overlap with the cache "
              f"{overlap:.2f}/10 over {len(bank)} queries")

    # What a mixed cache serves: the sample re-rendered, everything else as it is.
    indexed = rows >= 0
    before = {q: order(whole, q, 20) for q in bank}
    for a in names[1:]:
        mixed = whole.copy()
        mixed[rows[indexed]] = arms[a][indexed]
        same = np.mean([len(set(before[q]) & set(order(mixed, q, 20))) for q in bank])
        print(f"whole cache ({len(whole)}), {indexed.sum()} rows from {a}: "
              f"top-20 overlap {same:.2f}/20")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=MAIN / "eval/out/idx5x")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("sample", choices=["sample60", "labels", "pilot"])
    c.add_argument("out")
    c.add_argument("--reverse", action="store_true")
    for name in ("compare", "pilot"):
        sub.add_parser(name).add_argument("files", nargs="+")
    args = p.parse_args()
    {"capture": capture, "compare": compare, "pilot": pilot}[args.cmd](args)


if __name__ == "__main__":
    main()
