"""Does a view recipe (`identity.VIEW_RECIPES`) search like the vectors it
stands in for, and can the two share a cache?

Reads what `fit_view_head.py features` saved, never the GPU. Three vectors per
model: `cached`, what production wrote; `again`, the same tower on a fresh
render, so cached against again is the noise floor; `new`, the recipe. For the
collection the head was fitted on, `new` comes from a head that never saw that
model's kit. Everything else in the index stays `cached`, which is the state a
cache is in after new models are added to it.

    eval/view_head_quality.py --cache-dir embed-cache512 \\
        --features eval/out/view-head/library --ridge 3

`--against DIR HEAD` also scores a second recipe's features, and `new`
against it, query by query.

Text embeddings are computed once, on the CPU, into the features directory's
parent.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import common  # noqa: F401 - puts the repo on sys.path
import fit_view_head as fvh
import part_probe
from name_queries import NAMED, UNLABELLED, stem

from src import pose, query
from src.cachedir import load_run_params
from src.embed_store import load_embedding_matrix_from_poses
from src.identity import split_model

import re

PILOT = Path(__file__).parent / "renderer_pilot"
FLOORS = (0.08, 0.10, 0.12, 0.15)
RNG = np.random.default_rng(0)


def text_bank(path, model, queries):
    if path.exists():
        z = np.load(path)
        if list(z["queries"]) == queries:
            return z
    from src.embedder import Embedder
    e = Embedder(queries, model_name=split_model(model)[0], device="cpu")
    parts = e._embed_raw(part_probe.COMPLETE + part_probe.PARTS)
    np.savez(path, queries=np.array(queries), T=e.text_embeds.float().numpy(),
             front=e.front_T, back=e.back_T, parts=parts.float().numpy())
    return np.load(path)


def ndcg(gains, ideal, k=20):
    d = 1 / np.log2(np.arange(k) + 2)
    top = np.sort(ideal)[::-1][:k]
    return float((gains[:k] * d[:len(gains[:k])]).sum()
                 / max((top * d[:len(top)]).sum(), 1e-9))


def order_of(scores):
    return np.argsort(-scores, axis=0, kind="stable")


def overlap(a, b, k=10):
    return np.mean([len(set(a[:k, j]) & set(b[:k, j])) / k for j in range(a.shape[1])])


def ci(x):
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def pilot(arms, rels, bank):
    """nDCG@20 on the pilot's judged queries, over its models."""
    s = json.loads((PILOT / "out/sample.json").read_text())
    judged = {}
    for f in ("judgments_glm", "judgments_glm_ev2", "judgments_glm_elev"):
        judged.update(json.loads((PILOT / f"out/{f}.json").read_text()))
    n_of = {m["rel"]: m["n"] for m in s["sample"]}
    rows = np.array([i for i, r in enumerate(rels) if r in n_of])
    ns, queries = [n_of[rels[i]] for i in rows], list(s["queries"])
    T = bank["T"][[list(bank["queries"]).index(q) for q in queries]].T
    rel = np.array([[judged.get(f"{q}|{n}", {}).get("relevance", np.nan) for q in queries]
                    for n in ns])
    print(f"\n## Pilot: {len(queries)} judged queries, {len(rows)} models. "
          f"nDCG@20 with unjudged as 0 / dropped")
    base = None
    for name, m in arms.items():
        o = order_of(query.score(m[rows], T, "softmax"))
        zero, drop, unjudged = [], [], 0
        for j in range(len(queries)):
            r = rel[o[:, j], j]
            ideal = np.nan_to_num(rel[:, j])
            zero.append(ndcg(np.nan_to_num(r), ideal))
            drop.append(ndcg(r[~np.isnan(r)], ideal))
            unjudged += int(np.isnan(r[:20]).sum())
        base = base or (np.array(zero), o, np.array(drop))
        d = np.array(zero) - base[0]
        print(f"  {name:28} {np.mean(zero):.3f} / {np.mean(drop):.3f}   "
              f"unjudged {unjudged:3d} of {20 * len(queries)}   "
              f"change {ci(d)} / {ci(np.array(drop) - base[2])}   better/worse {(d > 1e-9).sum()}/{(d < -1e-9).sum()}   "
              f"top-10 overlap {overlap(o, base[1]):.2f}")


def named(arms, rels, bank):
    """The whole index: file-name labels, and how much the top 10 moves."""
    stems = [stem(r) for r in rels]
    hits = {q: np.array([bool(re.search(rx, s)) for s in stems], float)
            for q, rx in NAMED.items()}
    hits = {q: g for q, g in hits.items() if g.sum() >= 4}
    qs = list(bank["queries"])
    print(f"\n## Whole index: {len(rels)} models, {len(hits)} name-labelled "
          f"queries, top-10 overlap over {len(qs)}")
    base = None
    for name, m in arms.items():
        o = order_of(query.score(m, bank["T"].T, "softmax"))
        v = np.array([ndcg(g[o[:, qs.index(q)]], g) for q, g in hits.items()])
        base = base or (v, o)
        print(f"  {name:28} nDCG@20 {v.mean():.4f}   change {ci(v - base[0])}   "
              f"top-10 overlap {overlap(o, base[1]):.3f}")


def scores(cached, again, new, bank):
    """Scores a floor compares: the same model, the same query, old and new."""
    c, a, n = (query.score(m, bank["T"].T, "softmax") for m in (cached, again, new))
    print(f"\n## Absolute scores, {len(c)} models x {c.shape[1]} queries, softmax pool")
    hot = np.zeros_like(c, bool)
    np.put_along_axis(hot, order_of(c)[:20], True, axis=0)
    for name, d in (("again - cached (floor)", a - c), ("new - cached", n - c),
                    ("new - again", n - a)):
        print(f"  {name:24} mean {d.mean():+.5f} sd {d.std():.5f}   in the cached "
              f"top 20: mean {d[hot].mean():+.5f} sd {d[hot].std():.5f}")
    print(f"  spread of cached scores within a query, sd: {c.std(0).mean():.4f}")
    for f in FLOORS:
        flip = lambda x: f"{((x >= f) & (c < f)).sum()} in, {((x < f) & (c >= f)).sum()} out"
        print(f"  min_score {f:.2f}: cached {(c >= f).sum()}, again {(a >= f).sum()} "
              f"({flip(a)}), new {(n >= f).sum()} ({flip(n)})")


def probes(cached, others, bank):
    print("\n## Probe scores")
    k = len(part_probe.COMPLETE)

    def part(m):
        s = query.score(m, bank["parts"].T, "softmax")
        return s[:, k:].max(1) - s[:, :k].max(1)

    def front(m):
        return np.array([pose.front_view_index(v, bank["front"], bank["back"])
                         for v in m])

    c, ahead = part(cached), front(cached)
    for name, m in others.items():
        d, turn = part(m) - c, np.abs(front(m) - ahead)
        turn = np.minimum(turn, cached.shape[1] - turn) * 360 / cached.shape[1]
        print(f"  {name:16} part margin: mean change {d.mean():+.5f} sd {d.std():.5f}, "
              f"{((part(m) > 0) != (c > 0)).sum()} of {len(c)} change side   "
              f"front view: same {np.mean(turn == 0):.3f}, within 45 deg "
              f"{np.mean(turn <= 45):.3f}, 135 or more {np.mean(turn >= 135):.3f}")


def mixing(cached, others, bank, seeds=20):
    """Half the models old and half new, many splits. Without bias the new half
    holds the places the same models hold when every vector is old. `again` is
    the control: a re-embed that changes nothing."""
    print(f"\n## Mixed half and half, {seeds} random splits of {len(cached)} models")
    unit = lambda m: (v := m.mean(1)) / np.linalg.norm(v, axis=1, keepdims=True)
    ref = order_of(query.score(cached, bank["T"].T, "softmax"))
    halves = [RNG.permutation(len(cached)) < len(cached) // 2 for _ in range(seeds)]
    base = KMeans(10, n_init=10, random_state=0).fit(unit(cached)).labels_
    for name, other in others.items():
        text, like_old, like_new, ari, lean = [], [], [], [], []
        for k, half in enumerate(halves):
            m = np.where(half[:, None, None], other, cached)
            o = order_of(query.score(m, bank["T"].T, "softmax"))
            text.append((half[o[:10]].mean(0) - half[ref[:10]].mean(0)).mean())
            if k >= 5:
                continue
            alike = np.stack([near(m, i) for i in range(len(m))], 1)
            share = half[order_of(alike)[:10]].mean(0)
            like_old.append(share[~half].mean())
            like_new.append(share[half].mean())
            lab = KMeans(10, n_init=10, random_state=0).fit(unit(m)).labels_
            ari.append(adjusted_rand_score(base, lab))
            n = np.bincount(lab, minlength=10)
            x = np.bincount(lab[half], minlength=10)
            lean.append((((x - n / 2) ** 2) / (n / 4)).sum())
        print(f"  {name:16} text top 10: new half's share {ci(np.array(text))} against "
              f"all-old\n{'':19}/similar top 10: share of new for an old query "
              f"{np.mean(like_old):.3f}, for a new one {np.mean(like_new):.3f}\n{'':19}"
              f"clusters (k=10): agreement with all-old {np.mean(ari):.2f}, old/new "
              f"imbalance chi2 {np.mean(lean):.1f} (10 expected by chance)")


def near(index, i):
    """/similar's scores for model `i`, pooled over both models' views as
    `src.api` does it, itself last."""
    s = query.pool_sims(query.score(index, index[i].T, "softmax"), "softmax", axis=-1)
    s[i] = -1
    return s


def crowding(index, rows, others, n_queries=1500):
    """A few new models among many old ones, the state a growing cache is in:
    how many of the old models' /similar places the new ones hold. Sharper than
    `mixing`, which only ranks the re-embedded models against each other."""
    rng = np.random.default_rng(0)      # its own: the same draw whatever ran before
    rows = rows[rng.permutation(len(rows))[:max(len(rows) // 2, 150)]]
    where = np.full(len(index), -1)
    where[rows] = np.arange(len(rows))
    old = np.flatnonzero(where < 0)
    ask = rng.choice(old, min(n_queries, len(old)), replace=False)
    print(f"\n## {len(rows)} new models in an index of {len(index)}: /similar top-10 places")
    held = {}
    for name, m in {"cached": index, **others}.items():
        if m is not index:
            m = np.where((where >= 0)[:, None, None], m, index)
        for who, qs in (("old", ask), ("new", rows)):
            top = np.concatenate([order_of(near(m, i))[:10] for i in qs])
            got = where[top]
            held[name, who] = np.bincount(got[got >= 0], minlength=len(rows))
    pick = rng.integers(0, len(rows), (4000, len(rows)))
    for who in ("old", "new"):
        ref = held["again (control)", who]
        for name in ("cached", *others):
            h = held[name, who]
            lo, hi = np.percentile(h[pick].sum(1) / np.maximum(ref[pick].sum(1), 1), [2.5, 97.5])
            print(f"  asked from {who} models: {name:16} {h.sum():5d} places, "
                  f"{h.sum() / ref.sum():.3f} [{lo:.3f}, {hi:.3f}] of the control's")
        if "against" in others:         # paired: both hold places for the same models
            d = held["new", who] - held["against", who]
            lo, hi = np.percentile(d[pick].sum(1) / np.maximum(ref[pick].sum(1), 1), [2.5, 97.5])
            print(f"  asked from {who} models: new - against   {d.sum():+5d} places, "
                  f"{d.sum() / ref.sum():+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--ridge", type=float,
                        help="cross-fit the head on --features at this strength")
    parser.add_argument("--recipe", help="or score a written head, for a collection "
                                         "it was not fitted on")
    parser.add_argument("--against", nargs=2, metavar=("FEATURES", "HEAD"),
                        help="another recipe's features of the same models, and its "
                             "ridge or its name, whichever `new` was given by")
    args = parser.parse_args()

    def vectors(z, head):
        if args.ridge is not None:
            return fvh.cross_fit(z, float(head))[0]
        from safetensors.torch import load_file
        from src.embedder import WEIGHTS, apply_head
        h = load_file(WEIGHTS / f"{head}.safetensors")
        return apply_head(fvh.flat(z["pooled"]).float(), *(h[k].float() for k in "msWb")
                          ).numpy().reshape(z["target"].shape)

    z = fvh.load_features(args.features)
    new = vectors(z, args.recipe if args.ridge is None else args.ridge)

    run = argparse.Namespace(**load_run_params(args.cache_dir), cache_dir=args.cache_dir)
    index, _, idents, _ = load_embedding_matrix_from_poses(
        pose.load_pose_cache(args.cache_dir), run, Path(run.collection_root))
    rels = [fvh.rel_of(i) for i in idents]
    where = {r: i for i, r in enumerate(rels)}
    rows = np.array([where[r] for r in z["rel"]])

    sample = json.loads((PILOT / "out/sample.json").read_text())
    cats = [l.strip() for l in (common.REPO / "categories.txt").open() if l.strip()]
    queries = list(dict.fromkeys([*sample["queries"], *cats, *NAMED, *UNLABELLED]))
    bank = text_bank(Path(args.features).parent / "text.npz", run.model, queries)

    def put(v):
        m = index.copy()
        m[rows] = v
        return m

    half = RNG.permutation(len(rows)) < len(rows) // 2
    arms = {"cached": index, "again (floor)": put(z["target"]), "new": put(new),
            "half new": put(np.where(half[:, None, None], new, z["cached"])),
            "other half new": put(np.where(half[:, None, None], z["cached"], new))}
    others = {"again (control)": z["target"], "new": new}
    if args.against:
        a = fvh.load_features(args.against[0])
        assert list(a["rel"]) == list(z["rel"]), "--against holds other models"
        others["against"] = vectors(a, args.against[1])
        arms["against"] = put(others["against"])
    print(f"{len(rows)} of {len(rels)} models re-embedded, {args.cache_dir}")
    in_pilot = {m["rel"] for m in sample["sample"]} & set(z["rel"])
    if in_pilot:
        pilot(arms, rels, bank)
    named(arms, rels, bank)
    if args.against:
        print("\n# `new`, measured from `against`")
        pair = {"against": arms["against"], "new": arms["new"]}
        if in_pilot:
            pilot(pair, rels, bank)
        named(pair, rels, bank)
    scores(z["cached"], z["target"], new, bank)
    probes(z["cached"], others, bank)
    mixing(z["cached"], others, bank)
    crowding(index, rows, {name: put(v) for name, v in others.items()})


if __name__ == "__main__":
    main()
