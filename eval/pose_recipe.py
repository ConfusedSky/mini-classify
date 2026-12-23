"""Calibrate and check a `pose.TileRecipe` against the hand-labelled up axes.

  python eval/pose_recipe.py                        # the shipped recipe
  python eval/pose_recipe.py --model NAME --px 384  # another tower
  python eval/pose_recipe.py --answers eval/out/gemini_206.json ...

Renders the full tile grid once per labelled model, embeds it both ways (the
six-way sweep through the processor, one azimuth resized to `--px`), caches the
embeddings under eval/out, and scores the vote `Poser._decide` takes against the
six-way sweep. Prints the median SigLIP range, the figure a new recipe's
`TileRecipe.siglip_range` is taken from; it moves by a few percent with the
sample and the render, so the shipped one will not reprint exactly. Then moves
each constant in turn: a recipe worth trusting is flat around the shipped value,
because every constant here is fitted on the rows it is scored on.

`--answers` replays an arbiter's recorded sheet answers (`gemini_vlm.py`'s
output) for whatever falls under the gate. It never makes a call.

This is the vote alone. What a real run does with it is
`compare_index_runs.py`'s job.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import common
import rig
from src import pose

POOLED = ("orig", "holdout", "expand", "expand2")       # labels/README.md
SHEET = "gemini-3.5-flash_sheet512"
GATE = pose.MARGIN_THRESHOLD       # kept while the sweep below moves the original


def grid(model, px, labels):
    """Geometry scores (n, 6) and SigLIP upright scores (n, 6), six-way and at
    `px`, for the labelled models the volume can reach."""
    cache = common.OUT / f"pose_recipe_{re.sub('[^A-Za-z0-9]+', '-', model)}_{px}.npz"
    if cache.exists():
        z = dict(np.load(cache))
        if list(z["stems"]) == [l["stem"] for l in labels]:
            return z["geo"], z["full"], z["small"]
    e, r = rig.embedder(model), rig.rig(512)
    geo, full, small = [], [], []
    for l in labels:
        lm = rig.load(l["path"])
        tiles = rig.pose_tiles(r, lm)
        geo.append(pose.up_axis_scores(lm.mesh))
        up = lambda v: pose.upright_scores(v, e.up_T, e.down_T).reshape(6, -1).mean(1)
        full.append(up(rig.embed(e, [t for row in tiles for t in row])))
        first = np.stack([row[0] for row in tiles])
        small.append(up(e._embed_resized(first, px).float().cpu().numpy()))
    np.savez(cache, stems=[l["stem"] for l in labels], geo=geo, full=full, small=small)
    return np.array(geo), np.array(full), np.array(small)


def decide(geo, sig, siglip_range):
    """(pick, margin, tiles rendered) — `Poser._decide` without an arbiter."""
    ups = pose.tile_candidates(geo)
    if not ups:
        return pose.rank_up_scores(geo)[0], pose.geometry_lead(geo), 0
    pick, margin = pose.combine_tiled(geo, {i: sig[i] for i in ups}, siglip_range)
    if pose.needs_arbiter_margin(margin, pose.MARGIN_THRESHOLD) and len(ups) < 6:
        ups = range(6)
        pick, margin = pose.combine_tiled(geo, dict(enumerate(sig)), siglip_range)
    return pick, margin, len(ups)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="google/siglip2-so400m-patch16-512")
    p.add_argument("--px", type=int, default=384)
    p.add_argument("--answers", nargs="*", default=[])
    p.add_argument("--root", type=Path, default=common.collection_root(),
                   help="a copy of the labelled files, when the volume is away")
    args = p.parse_args()
    labels = [dict(l, path=args.root / l["path"].relative_to(common.collection_root()))
              for l in common.load_labels() if l["set"] in POOLED]
    labels = [l for l in labels if l["path"].exists()]
    geo, full, small = grid(args.model, args.px, labels)
    gold = np.array([l["gold"] for l in labels])
    sets = np.array([l["set"] for l in labels])
    rare = ~np.isin(gold, pose.LIKELY_UPS)
    told = {}
    for f in args.answers:
        for row in json.load(open(f))["predictions"]:
            if row.get(SHEET) in common.IDX:
                told[row["stem"]] = common.IDX[row[SHEET]]
    replay = np.array([told.get(l["stem"], -1) for l in labels])

    sweep = np.array([pose.combine_up(g, s) for g, s in zip(geo, full)])
    fresh_range = float(np.median(np.ptp(small, axis=1)))
    shipped = pose.tile_recipe(args.model, 512)
    scale = (shipped.siglip_range if shipped and shipped.px == args.px
             else fresh_range)
    print(f"{len(labels)} labelled models, {args.model} at {args.px} px; median "
          f"SigLIP range {fresh_range:.4f}, scoring with {scale:.4f}")

    def report(name, siglip_range=scale, rows=None):
        rows = rows if rows is not None else np.array(
            [decide(g, s, siglip_range) for g, s in zip(geo, small)])
        ok, margin = rows[:, 0] == gold, rows[:, 1]
        was = sweep[:, 0] == gold
        line = (f"{name:28} {ok.sum()}/{len(ok)}  +{(ok & ~was).sum()} -{(was & ~ok).sum()}"
                f"  rare {ok[rare].sum()}/{rare.sum()}"
                f"  gate {(margin < GATE).sum()}"
                f"  wrong above it {(~ok & (margin >= GATE)).sum()}")
        if rows.shape[1] > 2:
            line += f"  tiles/model {rows[:, 2].mean():.2f}"
        for gate in (.45, .6, .69) if told else ():
            asked = (margin < gate) & (replay >= 0)
            right = np.where(asked, replay == gold, ok).sum()
            line += f" | @{gate}: {right}, {asked.sum()} calls"
        print(line)
        return ok

    ok = report("six-way sweep", rows=sweep)
    print("   ", {s: f"{ok[sets == s].sum()}/{(sets == s).sum()}" for s in POOLED})
    ok = report("recipe")
    print("   ", {s: f"{ok[sets == s].sum()}/{(sets == s).sum()}" for s in POOLED})
    for name, values in (("GEOMETRY_DECIDES", (.5, .6, .8, .9)),
                         ("GEOMETRY_ARGUES", (.3, .4, .6, .7)),
                         ("MARGIN_THRESHOLD", (0, .3, .6))):
        kept = getattr(pose, name)
        for v in values:
            setattr(pose, name, v)
            report(f"  {name} {v}")
        setattr(pose, name, kept)
    kept = pose.AXIS_PRIOR
    for k in (0, .5, 1.5, 2):
        pose.AXIS_PRIOR = kept * k
        report(f"  AXIS_PRIOR x{k}")
    pose.AXIS_PRIOR = kept
    for k in (.6, .8, 1.25, 1.6):
        report(f"  siglip_range x{k}", scale * k)


if __name__ == "__main__":
    main()
    rig.exit_without_teardown()
