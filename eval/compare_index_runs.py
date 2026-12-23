"""What did a change do to the caches a real run writes?

Every other harness here composes the pipeline's calls itself. This one reads
the caches `classify_stls.py` wrote, one per checkout and all over the same
files, so scheduling, the second look at a pose and the cache format are part of
what is compared. The first cache is the reference; pass a second run of the
same checkout too, because that gap is the floor everything else is read against.

  python eval/compare_index_runs.py BASE_CACHE OTHER_CACHE [OTHER_CACHE ...]
  python eval/compare_index_runs.py --pilot BASE_CACHE OTHER_CACHE ...   (GPU)

Prints the pose picks that moved, accuracy on whatever up-axis labels the files
include, and view drift (1 - cosine) over the models whose pose did not move.
`--pilot` adds nDCG@20 on the renderer pilot's queries, from judgments already
cached; it never asks a judge.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import common                                                       # noqa: E402
from src import pose                                                # noqa: E402
from src.cachedir import embeds_dir                                 # noqa: E402
from src.identity import cache_key_from_identity                    # noqa: E402

POOLED = ("orig", "holdout", "expand", "expand2")       # labels/README.md
PILOT = HERE / "renderer_pilot"


def load(cache):
    """{rel path: (pose entry, its views or None)} for one cache directory."""
    params = json.loads((cache / "run-params.json").read_text())
    args = SimpleNamespace(**{**params, "cache_dir": str(cache)})
    out = {}
    for ident, entry in pose.load_pose_cache(cache).items():
        npy = embeds_dir(cache) / (cache_key_from_identity(
            ident, args, pose.embed_cache_token(entry, args.up_axis)) + ".npy")
        out[ident.rsplit("|", 2)[0]] = (
            entry, np.load(npy).astype(np.float32) if npy.exists() else None)
    return out


def axis(entry):
    return common.AX[int(np.argmax([np.dot(entry["up"], u) for u in pose.UP_CANDIDATES]))]


def margin(entry):
    """0 for an entry no ensemble ever scored, which is as unsure as it gets."""
    return entry.get("margin") or 0.0


def gated(entry):
    return pose.needs_arbiter_margin(margin(entry))


def labels():
    root = common.collection_root()
    return {str(l["path"].relative_to(root)): l for l in common.load_labels()}


def accuracy(name, run, base, known):
    rels = [r for r in run if r in base and r in known and known[r]["set"] in POOLED]
    if not rels:
        return
    right = {r: axis(run[r][0]) == known[r]["up"] for r in rels}
    was = {r: axis(base[r][0]) == known[r]["up"] for r in rels}
    rare = [r for r in rels if known[r]["up"] not in ("+Z", "+Y")]
    silent = sum(not right[r] and not gated(run[r][0]) for r in rels)
    print(f"  {name}: {sum(right.values())}/{len(rels)} right "
          f"(won {sum(right[r] and not was[r] for r in rels)}, "
          f"lost {sum(was[r] and not right[r] for r in rels)}), "
          f"neither +Z nor +Y {sum(right[r] for r in rare)}/{len(rare)}, "
          f"gate {sum(gated(run[r][0]) for r in rels)}, wrong above the gate {silent}")
    print("    per set " + ", ".join(
        f"{s} {sum(right[r] for r in rels if known[r]['set'] == s)}"
        f"/{sum(known[r]['set'] == s for r in rels)}" for s in POOLED))


def compare(name, base, run, known):
    both = [r for r in base if r in run]
    moved = [r for r in both if axis(base[r][0]) != axis(run[r][0])]
    print(f"\n{name}: {len(both)} models in both, {len(moved)} picks moved, gate "
          f"{sum(gated(base[r][0]) for r in both)} -> {sum(gated(run[r][0]) for r in both)}")
    for r in moved:
        b, e = base[r][0], run[r][0]
        gold = f"  label {known[r]['up']} ({known[r]['set']})" if r in known else ""
        print(f"    {axis(b)} {margin(b):.2f} -> {axis(e)} {margin(e):.2f}  {r}{gold}")
    accuracy(name, run, base, known)
    d = [1 - (base[r][1] * run[r][1]).sum(-1) for r in both
         if r not in moved and base[r][1] is not None and run[r][1] is not None]
    if d:
        d = np.stack(d)
        print(f"  view drift, same pose: n={d.size} median {np.median(d):.1e}  "
              f"p95 {np.percentile(d, 95):.1e}  max {d.max():.1e}; per model, worst "
              f"view: median {np.median(d.max(1)):.1e}")


def pilot(runs):
    from src import query
    from src.embedder import Embedder
    sample = json.loads((PILOT / "out/sample.json").read_text())
    rels = [m["rel"] for m in sample["sample"]]
    judged = {}
    for f in sorted((PILOT / "out").glob("judgments_glm*.json")):
        judged.update({k: v["relevance"] for k, v in json.loads(f.read_text()).items()
                       if "relevance" in v})
    emb = Embedder(["miniature"], "google/siglip2-so400m-patch16-512")
    templates = ["a 3D render of a {} miniature", "a photo of a {} figurine",
                 "a tabletop miniature of a {}"]                     # ev2_check's
    queries = list(sample["queries"])
    categories = (HERE.parent / "categories.txt").read_text().split("\n")
    bank = {}
    for q in queries + [c.strip() for c in categories if c.strip()]:
        v = emb._embed_raw([t.format(q) for t in templates]).float().cpu().numpy().mean(0)
        bank[q] = v / np.linalg.norm(v)
    discount = 1 / np.log2(np.arange(20) + 2)

    def ndcg(q, ranked):
        ideal = sorted((v for k, v in judged.items() if k.startswith(q + "|")),
                       reverse=True)[:20]
        gains = np.array([judged.get(f"{q}|{n}", 0) for n in ranked[:20]])
        return (gains @ discount[:len(gains)]) / (np.array(ideal) @ discount[:len(ideal)])

    first = None
    for name, run in runs.items():
        have = [r in run and run[r][1] is not None for r in rels]
        M = np.stack([run[r][1] if ok else np.zeros_like(next(
            v for _, v in run.values() if v is not None)) for r, ok in zip(rels, have)])
        order = {}
        for q, v in bank.items():
            sims = query.score(M, v[:, None], "softmax")[:, 0]
            sims[~np.array(have)] = -1
            order[q] = [int(i) for i in query.rank(sims, top=len(sims)).order]
        first = first or order
        unjudged = sum(f"{q}|{n}" not in judged for q in queries for n in order[q][:20])
        print(f"{name}: {sum(have)}/{len(rels)} models, nDCG@20 "
              f"{np.mean([ndcg(q, order[q]) for q in queries]):.4f}, unjudged dropped "
              f"{np.mean([ndcg(q, [n for n in order[q] if f'{q}|{n}' in judged]) for q in queries]):.4f} "
              f"({unjudged} unjudged of {20 * len(queries)}), top-10 overlap with the first "
              f"{np.mean([len(set(first[q][:10]) & set(order[q][:10])) for q in bank]):.2f}/10 "
              f"over {len(bank)} queries")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("caches", nargs="+", type=Path)
    args = p.parse_args()
    runs = {f"{c.parent.name}/{c.name}": load(c) for c in args.caches}
    known = labels()
    (base_name, base), *others = runs.items()
    print(f"reference {base_name}: {len(base)} models")
    accuracy(base_name, base, base, known)
    for name, run in others:
        compare(name, base, run, known)
    if args.pilot:
        pilot(runs)


if __name__ == "__main__":
    main()
