"""`route()` — the whole decision is in the return value (interfaces.md I14).

Table-driven over the cache-state cube: pose cached (absent / geometry-only /
siglip / vlm / forced axis) x embedding `.npy` present or not x saved renders
present/partial/absent x `--skip-embed` / `--save-renders` / `--up-axis`
combinations x `pose_changed`, the driver's extra input on the re-route after
a fresh resolution. Cache states are fabricated on tmp_path; no GPU, no
models, no renderer.
"""
import argparse
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from src import cache_checker, pose
from src.cache_checker import route
from src.identity import cache_key_from_identity
from src.messages import (
    CacheContext,
    CachedHit,
    EmbedRenderTask,
    PoseRenderTask,
    Redraw,
    Retired,
)

REPO = Path(__file__).resolve().parent.parent

# Entry shapes as load_pose_cache leaves them (post-rename, current version).
ENTRIES = {
    "geo": {"up": [0.0, 0.0, 1.0], "confidence": 0.91, "source": "geometry",
            "margin": None, "v": pose.POSE_CACHE_VERSION},
    "siglip": {"up": [0.0, 1.0, 0.0], "confidence": 0.83, "source": "siglip",
               "margin": 0.61, "v": pose.POSE_CACHE_VERSION},
    # the same entry from *under* the gate: margin 0.61 clears MARGIN_THRESHOLD,
    # so it is the wrong fixture for anything about the escalation-owed states
    # (docs/archive/tri-state-pass-2.md, review 2 S1)
    "siglip-gated": {"up": [0.0, 1.0, 0.0], "confidence": 0.83,
                     "source": "siglip", "margin": 0.2,
                     "v": pose.POSE_CACHE_VERSION},
    "vlm": {"up": [1.0, 0.0, 0.0], "confidence": 1.0, "source": "vlm",
            "margin": None, "v": pose.POSE_CACHE_VERSION},
}


class ForbiddenPoses(dict):
    """A pose store that fails the test if consulted — pins the forced
    --up-axis shortcut (actors_proposal.md migration notes)."""

    def get(self, *a, **kw):
        raise AssertionError("pose cache consulted on forced --up-axis")

    def __getitem__(self, k):
        raise AssertionError("pose cache consulted on forced --up-axis")


def make_args(**over):
    # No up_ensemble: --no-up-ensemble/--up-conf are retired (actors_proposal.md
    # Migration notes) — the ensemble always runs, so route evaluates pose
    # sufficiency with it enabled unconditionally and reads no flag for it.
    d = dict(views=4, elevations=[20.0], render_size=512, model="test-model",
             compile=False, up_axis="auto", skip_embed=False,
             save_renders=False, cache_dir="embed-cache",
             # this run's escalation gate: route reads it for the four-state
             # sufficiency check (docs/archive/tri-state-pass-2.md, 2026-08-21)
             up_margin=pose.MARGIN_THRESHOLD)
    d.update(over)
    return argparse.Namespace(**d)


@dataclass
class Case:
    id: str
    expect: type
    up_axis: str = "auto"
    skip_embed: bool = False
    save_renders: bool = False
    cache_dir: bool = True          # False: caching off entirely (embeds_dir None)
    pose_state: str = "siglip"      # key into ENTRIES | "absent" | "forced"
    embed_cached: bool = False
    renders: str = "none"           # "none" | "partial" | "last-ring" | "all"
    elevations: list = field(default_factory=lambda: [20.0])
    pose_changed: bool = False      # the driver's second-call input
    arbiter_available: bool = True  # the driver's cfg.poser.can_arbitrate()
    needs_embed: bool | None = None  # asserted on EmbedRenderTask / Redraw.task
    retires: bool | None = None      # asserted on CachedHit


CASES = [
    # --- pose resolution owed: PoseRenderTask, whatever else is cached ------
    Case("pose-miss-cold", PoseRenderTask, pose_state="absent"),
    Case("pose-miss-under-skip-embed", PoseRenderTask, pose_state="absent",
         skip_embed=True),
    # geometry-only entries are always upgraded now: the ensemble always runs,
    # so sufficiency is never evaluated with it off (no ensemble-off arm left)
    Case("geo-only-always-upgraded", PoseRenderTask, pose_state="geo"),
    Case("geo-only-upgraded-even-when-warm", PoseRenderTask, pose_state="geo",
         embed_cached=True),
    # --- pose sufficient, embedding owed: EmbedRenderTask(needs_embed=True) -
    Case("vlm-sufficient-despite-ensemble", EmbedRenderTask, pose_state="vlm",
         needs_embed=True),
    Case("cold-embed", EmbedRenderTask, needs_embed=True),
    # renders missing too: the fresh render covers saving — no Redraw shape
    Case("cold-embed-renders-missing", EmbedRenderTask, save_renders=True,
         renders="none", needs_embed=True),
    Case("caching-off", EmbedRenderTask, cache_dir=False, needs_embed=True),
    # --- warm: CachedHit -----------------------------------------------------
    Case("warm-hit", CachedHit, embed_cached=True, retires=True),
    Case("warm-hit-renders-complete", CachedHit, embed_cached=True,
         save_renders=True, renders="all", retires=True),
    # --- redraw: embedding cached, a saved render missing --------------------
    Case("redraw-partial", Redraw, embed_cached=True, save_renders=True,
         renders="partial", needs_embed=False, retires=False),
    Case("redraw-none", Redraw, embed_cached=True, save_renders=True,
         renders="none", needs_embed=False, retires=False),
    # n_views spans every elevation ring (B-R1-2): with two elevations the
    # render set is views*len(elevations), and a gap in the *second* ring is
    # invisible to anything that counted only args.views
    Case("redraw-missing-view-in-second-ring", Redraw, embed_cached=True,
         save_renders=True, elevations=[20.0, -10.0], renders="last-ring",
         needs_embed=False, retires=False),
    # --- pose_changed: the driver's re-route after a fresh resolution --------
    # renders wanted + complete: forced anyway, exactly `route`'s
    # `pose_changed or not renders_ok` — the saved
    # renders show the old pose, while the embedding re-keyed itself
    Case("pose-changed-forces-redraw-despite-complete-renders", Redraw,
         embed_cached=True, save_renders=True, renders="all",
         pose_changed=True, needs_embed=False, retires=False),
    Case("pose-changed-forces-render-under-skip-embed", EmbedRenderTask,
         skip_embed=True, save_renders=True, renders="all", pose_changed=True,
         needs_embed=False),
    # no renders wanted: pose_changed changes nothing at all
    Case("pose-changed-no-renders-wanted-warm", CachedHit, embed_cached=True,
         pose_changed=True, retires=True),
    Case("pose-changed-no-renders-wanted-cold", EmbedRenderTask,
         pose_changed=True, needs_embed=True),
    Case("pose-changed-no-renders-wanted-skip-embed", Retired, skip_embed=True,
         pose_changed=True),
    # --save-renders without a cache dir wants no renders either
    Case("pose-changed-save-renders-without-cache-dir", Retired, skip_embed=True,
         save_renders=True, cache_dir=False, pose_changed=True),
    # --- --skip-embed warm paths (interfaces.md J1/Q2) ------------------------
    Case("skip-embed-nothing-wanted", Retired, skip_embed=True),
    Case("skip-embed-ignores-cached-npy", Retired, skip_embed=True,
         embed_cached=True),
    Case("skip-embed-renders-complete", Retired, skip_embed=True,
         save_renders=True, renders="all"),
    Case("skip-embed-renders-missing", EmbedRenderTask, skip_embed=True,
         save_renders=True, renders="partial", needs_embed=False),
    Case("skip-embed-save-renders-without-cache-dir", Retired, skip_embed=True,
         save_renders=True, cache_dir=False, renders="none"),
    # --- forced --up-axis: the pose-cache lookup is skipped ------------------
    Case("forced-z-cold", EmbedRenderTask, up_axis="z", pose_state="forced",
         needs_embed=True),
    Case("forced-z-warm", CachedHit, up_axis="z", pose_state="forced",
         embed_cached=True, retires=True),
    Case("forced-y-warm", CachedHit, up_axis="y", pose_state="forced",
         embed_cached=True, retires=True),
    Case("forced-z-skip-embed", Retired, up_axis="z", pose_state="forced",
         skip_embed=True),
    Case("forced-z-redraw", Redraw, up_axis="z", pose_state="forced",
         embed_cached=True, save_renders=True, renders="partial",
         needs_embed=False, retires=False),
]


def build(tmp_path, case):
    """Fabricate the cache state a Case describes; returns (f, ctx, expected)
    where expected carries the pose and cache_file route should emit."""
    root = tmp_path / "collection"
    (root / "kit").mkdir(parents=True)
    f = root / "kit" / "Baal_Flaming_Sword_L.stl"
    f.write_bytes(b"solid not-really\n")

    args = make_args(up_axis=case.up_axis, elevations=list(case.elevations),
                     skip_embed=case.skip_embed, save_renders=case.save_renders,
                     cache_dir=str(tmp_path / "cache") if case.cache_dir else None)

    if case.pose_state == "forced":
        poses = ForbiddenPoses()
        entry = None
        expected_pose = pose.Pose(up=pose.FORCED_UPS[case.up_axis],
                                  confidence=0.0, source="forced",
                                  v=pose.POSE_CACHE_VERSION)
    elif case.pose_state == "absent":
        poses, entry, expected_pose = {}, None, None
    else:
        entry = dict(ENTRIES[case.pose_state])
        poses = {pose.file_identity(f, root): entry}
        expected_pose = pose.Pose.from_cache(entry)

    embeds = None
    cache_file = None
    if case.cache_dir:
        embeds = tmp_path / "cache" / "embeds"
        embeds.mkdir(parents=True)
        token = pose.embed_cache_token(entry, case.up_axis)
        # only a warm case names a file: a miss carries none
        if token != "unresolved" and case.embed_cached:
            ident = pose.file_identity(f, root)
            key = cache_key_from_identity(ident, args, token)
            cache_file = embeds / f"{key}.npy"
            cache_file.touch()

    n_views = args.views * len(args.elevations)
    rkey = cache_checker.render_key(f, root)
    present = {"all": range(n_views),
               "partial": [i for i in range(n_views) if i != 2],
               # the only gap is the last ring's — present under a views-only
               # count, missing under views*len(elevations)
               "last-ring": range(n_views - 1),
               "none": ()}[case.renders]
    render_index = {f"{rkey}_view{i}": tmp_path / f"r{i}.jpg" for i in present}

    ctx = CacheContext(poses=poses, embeds_dir=embeds,
                       render_index=render_index, args=args, root=root)
    return f, ctx, expected_pose, cache_file


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_route_decision_table(tmp_path, case):
    f, ctx, expected_pose, cache_file = build(tmp_path, case)
    out = route(f, 7, ctx, case.pose_changed,
                arbiter_available=case.arbiter_available)

    assert type(out) is case.expect
    if isinstance(out, Redraw):
        task, hit = out.task, out.hit
        assert (task.file, task.index) == (f, 7)
        assert (hit.file, hit.index) == (f, 7)
        assert task.needs_embed is case.needs_embed
        assert hit.retires is case.retires
        assert task.pose == expected_pose and hit.pose == expected_pose
        assert hit.cache_file == cache_file
    else:
        assert (out.file, out.index) == (f, 7)
        if isinstance(out, EmbedRenderTask):
            assert out.needs_embed is case.needs_embed
            assert out.pose == expected_pose
        elif isinstance(out, CachedHit):
            assert out.retires is case.retires
            assert out.pose == expected_pose
            assert out.cache_file == cache_file


def test_route_keys_embed_cache_on_the_pose_up(tmp_path):
    """The embedding token is the up vector (P2.3-B): a warm hit's cache_file
    must sit under up_str(entry['up']), and a forced axis under the flag's
    vector — the same key when they agree on the same up."""
    case = Case("k", CachedHit, embed_cached=True, retires=True)
    f, ctx, _, cache_file = build(tmp_path, case)
    ident = pose.file_identity(f, ctx.root)
    expected = cache_key_from_identity(ident, ctx.args, "0,1,0")
    assert cache_file.name == f"{expected}.npy"
    assert route(f, 0, ctx, arbiter_available=True).cache_file == cache_file


@pytest.mark.parametrize("asked, held", [
    ("google/siglip2-so400m-patch16-512+p16-384-h1",
     "google/siglip2-so400m-patch16-512"),
    ("google/siglip2-so400m-patch16-512",
     "google/siglip2-so400m-patch16-512+p16-384-h1"),
])
def test_a_vector_from_the_same_space_is_a_hit(tmp_path, asked, held):
    """Switching the view recipe re-embeds nothing that is already there, in
    either direction, and a model holding both answers with the one asked for."""
    f, ctx, _, _ = build(tmp_path, Case("s", EmbedRenderTask))
    ctx.args.model = asked
    ident = pose.file_identity(f, ctx.root)

    def cache(model):
        p = ctx.embeds_dir / \
            f"{cache_key_from_identity(ident, ctx.args, '0,1,0', model)}.npy"
        p.touch()
        return p

    cache("google/siglip2-so400m-patch14-384")       # another space entirely
    assert type(route(f, 0, ctx, arbiter_available=True)) is EmbedRenderTask
    stand_in = cache(held)
    assert route(f, 0, ctx, arbiter_available=True).cache_file == stand_in
    own = cache(asked)
    assert route(f, 0, ctx, arbiter_available=True).cache_file == own


def test_pose_changed_defaults_to_false(tmp_path):
    """The first (cold) call passes no flag, so one complete render set is one
    decision either way: hit by default, redraw only when the driver says the
    pose moved. Same ctx, both calls — nothing else can explain the split."""
    case = Case("d", CachedHit, embed_cached=True, save_renders=True,
                renders="all", retires=True)
    f, ctx, _, _ = build(tmp_path, case)
    assert type(route(f, 0, ctx, arbiter_available=True)) is CachedHit
    assert type(route(f, 0, ctx, True, arbiter_available=True)) is Redraw


def test_settled_reroute_accepts_the_pose_a_cold_call_would_re_escalate(tmp_path):
    """The unbounded-loop regression (review, 2026-08-20): a rate-limited or
    cancelled arbiter call folds to `arbitrated: false` — "ask again on a
    later run" — and the driver then re-routes the Resolved through here.
    Cold, that entry is a miss (the later run's re-ask); on the re-route,
    `settled=True` says this run's decision is made, so the same entry must
    flow on to the embedding decision instead of a fresh PoseRenderTask,
    which would re-render, re-park, re-bill and never converge.

    The fixture is the **below-gate** entry, and that is load-bearing: under
    C4 a marked entry whose margin clears this run's gate is a hit anyway, so
    the pin on the old `ENTRIES["siglip"]` (margin 0.61 against a 0.45 gate)
    would pass without `settled` doing anything at all — asserting nothing
    (docs/archive/tri-state-pass-2.md, review 2 S1). `arbiter_available=True` on both
    calls for the same reason: an arbiterless run takes the same entry as a
    hit cold."""
    case = Case("s", PoseRenderTask, pose_state="siglip-gated")
    f, ctx, _, cache_file = build(tmp_path, case)
    ident = pose.file_identity(f, ctx.root)
    ctx.poses[ident] = dict(ctx.poses[ident], arbitrated=False)

    assert type(route(f, 0, ctx, arbiter_available=True)) is PoseRenderTask
    out = route(f, 0, ctx, settled=True, arbiter_available=True)  # the re-route
    assert type(out) is EmbedRenderTask and out.needs_embed
    # settled does not conjure a pose that was never resolved: no entry is
    # still a render, whatever the flag says
    ctx.poses.clear()
    assert type(route(f, 0, ctx, settled=True,
                      arbiter_available=True)) is PoseRenderTask


def marked(tmp_path, state, **entry_over):
    """A below-gate entry in one of the four `arbitrated` states."""
    f, ctx, _, _ = build(tmp_path, Case("m", PoseRenderTask,
                                        pose_state="siglip-gated"))
    ident = pose.file_identity(f, ctx.root)
    ctx.poses[ident] = dict(ctx.poses[ident], **entry_over)
    if state is not ...:
        ctx.poses[ident]["arbitrated"] = state
    else:
        ctx.poses[ident].pop("arbitrated", None)
    return f, ctx


def test_an_owed_escalation_is_a_miss_only_where_it_could_happen(tmp_path):
    """C4 (docs/archive/tri-state-pass-2.md, 2026-08-21). `false` and an absent key
    both say the escalation the margin asked for did not happen, and both are
    re-rendered — but only by a run that could do something about it.

    The two conditions each close a marker-losing hole. Without
    `arbiter_available`, a `--pose-vlm off` run (what production runs)
    re-rendered the marked model, re-resolved it with no gate and recorded the
    key absent: the marker erased and the entry settled forever. Without the
    gate check, lowering `--up-margin` would launder markers the same way."""
    for state in (False, ...):                          # false, absent
        f, ctx = marked(tmp_path / f"s{state}", state)
        assert type(route(f, 0, ctx, arbiter_available=True)) is PoseRenderTask
        assert type(route(f, 0, ctx, arbiter_available=False)) is EmbedRenderTask
        ctx.args.up_margin = 0.1                        # below the entry's 0.2
        assert type(route(f, 0, ctx, arbiter_available=True)) is EmbedRenderTask


def test_a_settled_entry_is_never_re_rendered(tmp_path):
    """`true` and `"rejected"` are settled: the call happened and either
    answered or was judged, so no run re-buys it. `"rejected"` must survive
    the round trip as a string — coerced to a bool it would read as `true`
    here and be indistinguishable from an answer (B1)."""
    for state in (True, "rejected"):
        f, ctx = marked(tmp_path / f"s{state}", state)
        assert type(route(f, 0, ctx, arbiter_available=True)) is EmbedRenderTask


def test_repose_reaches_route_through_the_namespace_attribute(tmp_path):
    """The seam `--repose` actually crosses (adversarial review finding 4,
    2026-08-31). `classify_stls.main` sets the attribute
    `cache_checker.REPOSE_ARBITER_ATTR` names; `route` reads it back with
    `getattr` off the same constant and passes it on as the `repose_arbiter=`
    keyword. Naming it once is what stops a rename on one side degrading
    silently into "the flag does nothing", which is indistinguishable from a
    cache with no foreign judgments in it — so this test goes through the
    constant too, and a rename that missed a side would fail here rather than
    pass against a hard-coded string.

    Both directions, because only the pair is evidence: the attribute present
    and naming a different judge re-opens a settled entry, and the attribute
    *absent* — every namespace built before the flag existed, the tools' and
    the tests' — still means off."""
    attr = cache_checker.REPOSE_ARBITER_ATTR
    f, ctx = marked(tmp_path, True, arbiter=pose.arbiter_id("glm", None))
    assert not hasattr(ctx.args, attr)         # a namespace predating the flag
    assert type(route(f, 0, ctx, arbiter_available=True)) is EmbedRenderTask

    setattr(ctx.args, attr, pose.arbiter_id("gemini", None))
    assert type(route(f, 0, ctx, arbiter_available=True)) is PoseRenderTask
    # ...and this run's own judge is not re-opened, or every run would re-buy
    # its own work
    setattr(ctx.args, attr, pose.arbiter_id("glm", None))
    assert type(route(f, 0, ctx, arbiter_available=True)) is EmbedRenderTask


def test_only_a_repose_reopen_forces_the_escalation(tmp_path):
    """`PoseRenderTask.force_escalate` — the convergence half of `--repose`
    (adversarial review pass 3, 2026-08-31).

    A re-opened entry is a miss for a reason the Poser cannot see: it holds no
    store (J6) and is handed a *fresh* ensemble margin. When that fresh margin
    clears the gate the Poser takes the ungated arm, makes no call, records
    `arbitrated=None` — and `Done.record_pose`'s guard refuses it, so the
    stored judgment survives, unchanged, foreign, and re-opened again by the
    next `--repose` run. Re-rendered every run, never re-judged, and silent
    about it. `route` is the only actor that knows *which* kind of miss this
    is, so it says so on the task.

    Precision is the whole point of the flag, so both halves are pinned here:
    the re-open sets it, and an ordinary miss — no entry, a geometry-only
    pass, an owed escalation, even in the same `--repose` run — does not. A
    forced call on those would be buying escalations nobody asked for, at a
    measured ~1227 calls per cold collection (`pose.MARGIN_THRESHOLD`)."""
    attr = cache_checker.REPOSE_ARBITER_ATTR
    gemini = pose.arbiter_id("gemini", None)

    f, ctx = marked(tmp_path / "reopen", True, arbiter=pose.arbiter_id("glm", None))
    setattr(ctx.args, attr, gemini)
    out = route(f, 0, ctx, arbiter_available=True)
    assert type(out) is PoseRenderTask and out.force_escalate

    # the same run, the same flag: a miss that --repose did not cause buys no
    # call. `marked(..., False)` is C3's marker — an escalation this run is
    # owed and will make on the margin's own account, not forced.
    for state, name in ((..., "absent"), (False, "marker")):
        f2, ctx2 = marked(tmp_path / name, state)
        setattr(ctx2.args, attr, gemini)
        out2 = route(f2, 0, ctx2, arbiter_available=True)
        assert type(out2) is PoseRenderTask and not out2.force_escalate, name

    # and a cold miss, where there is no entry to re-open at all
    f3, ctx3, _, _ = build(tmp_path / "cold", Case("c", PoseRenderTask,
                                                   pose_state="absent"))
    setattr(ctx3.args, attr, gemini)
    assert not route(f3, 0, ctx3, arbiter_available=True).force_escalate


def test_the_settled_reroute_re_reads_the_store(tmp_path):
    """The hinge the `Done.record_pose` guard rests on (adversarial review,
    2026-08-31). When that guard refuses a no-claim record — a `--repose`
    re-open whose replacement judgment never arrived — the store keeps the old
    judged entry while the Poser hands back a `Resolved` carrying a *different*
    ensemble answer. The run stays self-consistent only because `settled`
    skips the sufficiency **check** and not the store **read**: the re-route
    resolves the preserved entry, so the views, the embedding token and the
    CSV row all describe the judged pose and the fresh answer is discarded.

    Pinned here because it is invisible from `done.py`: an "optimization" that
    carried the Poser's pose through the re-route instead of re-reading, or
    that skipped the lookup under `settled`, would silently start rendering and
    embedding under an up the store never accepted."""
    case = Case("hinge", PoseRenderTask, pose_state="siglip-gated")
    f, ctx, _, _ = build(tmp_path, case)
    ident = pose.file_identity(f, ctx.root)
    judged_up = [1.0, 0.0, 0.0]
    ctx.poses[ident] = dict(ctx.poses[ident], up=judged_up, source="vlm",
                            arbitrated=True,
                            arbiter=pose.arbiter_id("glm", None))
    setattr(ctx.args, cache_checker.REPOSE_ARBITER_ATTR,
            pose.arbiter_id("gemini", None))
    # re-opened: this is the state the Poser is handed
    assert type(route(f, 0, ctx, arbiter_available=True)) is PoseRenderTask

    # the guard held, so the store still says "judged"; the driver re-routes
    # the Resolved the ensemble produced, which moved the pose
    out = route(f, 0, ctx, pose_changed=True, settled=True,
                arbiter_available=True)
    assert out.pose.up == tuple(judged_up)      # NOT the ensemble's answer
    assert out.pose.source == "vlm"
    assert pose.embed_cache_token(ctx.poses[ident], ctx.args.up_axis) == \
        pose.up_str(out.pose.up)                # the .npy keys on it too


def test_route_demands_the_arbiter_flag(tmp_path):
    """No default (the `Resolved.pose_changed` precedent): a caller that has
    not thought about it fails loudly rather than silently un-pinning W1."""
    f, ctx, _, _ = build(tmp_path, Case("d", PoseRenderTask))
    with pytest.raises(TypeError):
        route(f, 0, ctx)


def test_route_raises_on_vanished_file(tmp_path):
    """J3: the error boundary is the driver's — route raises, never guards."""
    case = Case("gone", PoseRenderTask, pose_state="absent")
    f, ctx, _, _ = build(tmp_path, case)
    f.unlink()
    with pytest.raises(OSError):
        route(f, 0, ctx, arbiter_available=True)
    ctx.args.up_axis = "z"          # the forced path stats too (embed key)
    ctx.poses = ForbiddenPoses()
    with pytest.raises(OSError):
        route(f, 0, ctx, arbiter_available=True)


# The key-composition pin that lived here (cache_checker's builders against
# classify_stls') is retired with the copies it pinned: `render_key`,
# `cache_key_from_identity` and `EMBED_CACHE_VERSION` are `src.identity`'s
# alone now (E-R1-5), imported by this module, by the child's renderer and by
# the CLI, so the assertion had become a thing compared with itself. What the
# keys actually *say* is pinned by tests/test_identity.py and
# tests/test_migrate_cache_keys.py.


def test_import_pulls_no_torch_and_no_renderer():
    """Fresh interpreter: importing route must not import torch, and must
    bring no renderer parent-side.

    B-R1-3 asked for `'open3d.visualization.rendering' not in sys.modules`.
    That cannot hold and never could: `src.pose` imports `open3d` for the
    geometry pass, and open3d's package `__init__` eagerly imports its whole
    visualization tree — the second subprocess below pins that cause, so the
    day open3d stops doing it (or `pose` stops needing open3d) this test says
    so and the stronger assertion can come back. What B-R1-3 was reaching for
    is pinned here instead: the rendering *module* being reachable is open3d's
    doing, not ours, and reaching a class is not constructing one — no
    `src.renderer` — and a constructed `OffscreenRenderer` would abort this
    subprocess on exit, which `check=True` catches, so "no renderer object"
    rests on that backstop (a gc scan cannot pin it: pybind11 instances are
    not GC-tracked, B-R2-1)."""
    code = (
        "import sys\n"
        "import src.cache_checker\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
        "assert 'classify_stls' not in sys.modules, 'classify_stls imported'\n"
        "assert 'src.renderer' not in sys.modules, 'renderer imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)

    why = (
        "import sys\n"
        "import open3d\n"
        "assert 'open3d.visualization.rendering' in sys.modules, (\n"
        "    'open3d no longer imports its rendering module eagerly — the "
        "stronger no-renderer-module assertion is available again')\n"
    )
    subprocess.run([sys.executable, "-c", why], cwd=REPO, check=True)
