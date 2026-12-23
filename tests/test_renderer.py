"""src/renderer.py: the resident LRU (byte budget, in_flight pinning, K1
release semantics), tile/view shapes, the rotated-copy view path (I11), and
the child-owned render saving — against a fake OffscreenRenderer, because the
real one needs the GPU and, once created, must live for the process lifetime
(CLAUDE.md). What the fake pins is the *op log*: which geometry is uploaded,
shown, and removed. The pixels are eval/views_camera_rotation.py's job."""
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from src import pose as pose_mod
from src import renderer as renderer_mod
from src.loader import LoadedMesh
from src.messages import RenderConfig
from src.renderer import (ROTATED_NAME, TIGHT_FIT_VERTS, Renderer,
                          render_key, tight_view_cams)


class FakeInnerScene:
    def set_sun_light(self, direction, color, intensity):
        pass


class FakeScene:
    def __init__(self, log):
        self.scene = FakeInnerScene()
        self.log = log
        self.geoms = {}                      # name -> visible
        self.uploaded = {}                   # name -> the mesh last handed over

    def add_geometry(self, name, mesh, mat):
        assert name not in self.geoms, f"double add of {name}"
        self.geoms[name] = True              # Open3D adds visible
        self.uploaded[name] = mesh
        self.log.append(("add", name))

    def show_geometry(self, name, visible):
        assert name in self.geoms, f"show of unknown {name}"
        self.geoms[name] = visible
        self.log.append(("show", name, visible))

    def remove_geometry(self, name):
        assert name in self.geoms, f"remove of unknown {name}"
        del self.geoms[name]
        self.log.append(("remove", name))


class FakeOffscreen:
    """What Renderer touches after construction — never destroyed, like the
    real one."""

    def __init__(self, log):
        self.scene = FakeScene(log)
        self.cams = []                       # not in the op log: framing is a
                                             # separate claim from what the
                                             # scene was asked to hold

    def setup_camera(self, fov, center, eye, up):
        self.cams.append((fov, np.asarray(center), np.asarray(eye),
                          np.asarray(up)))

    def render_to_image(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)


def make_cfg(tmp_path=None, **over):
    kw = dict(render_size=64, views=8, elevations=(20.0, -20.0),
              save_renders_dir=None, render_format="png",
              budget_bytes=1_000_000, collection_root=Path("/nowhere"))
    kw.update(over)
    return RenderConfig(**kw)


@pytest.fixture
def rig(monkeypatch):
    log = []
    monkeypatch.setattr(renderer_mod, "make_offscreen",
                        lambda size: FakeOffscreen(log))

    def make(cfg=None):
        return Renderer(cfg or make_cfg()), log
    return make


def lm(nbytes=100, name="a.stl"):
    return LoadedMesh(file=Path(f"/nowhere/{name}"),
                      mesh=o3d.geometry.TriangleMesh.create_box(),
                      nbytes=nbytes)


# --- shapes ------------------------------------------------------------------

def test_pose_tiles_is_the_six_by_azimuth_grid(rig):
    r, _ = rig()
    grid = r.pose_tiles(lm(), 0)
    assert len(grid) == 6                    # one row per UP_CANDIDATE
    assert all(len(row) == renderer_mod.UP_TILE_AZIMUTHS for row in grid)
    assert all(isinstance(t, np.ndarray) for row in grid for t in row)


def test_pose_tiles_n_az_defaults_to_production_and_is_a_camera_subset(rig):
    """`n_az` exists for eval/tile_count.py, which sweeps the tile count. The
    default must stay production's, and a smaller n_az must be an exact camera
    subset of a larger one — that is what lets the sweep slice a cached grid
    instead of re-rendering per n_az."""
    r, _ = rig()
    assert all(len(row) == renderer_mod.UP_TILE_AZIMUTHS
               for row in r.pose_tiles(lm(), 0))          # default = production
    assert all(len(row) == 4 for row in r.pose_tiles(lm(), 1, n_az=4))
    assert all(len(row) == 1 for row in r.pose_tiles(lm(), 2, n_az=1))
    # the oracle is `pose.view_angles` (it moved there 2026-08-19); what this
    # test claims is about `pose_tiles`' cameras, so it names the oracle's home
    four = pose_mod.view_angles(4, [renderer_mod.UP_TILE_ELEVATION])
    for n in (2, 1):
        want = pose_mod.view_angles(n, [renderer_mod.UP_TILE_ELEVATION])
        assert all(a in four for a in want), n


def test_pose_tiles_of_a_subset_shoots_the_cameras_the_full_grid_would(rig):
    r, _ = rig()
    r.pose_tiles(lm(), 0, n_az=1)
    full = list(r._renderer.cams)
    r._renderer.cams.clear()
    assert len(r.pose_tiles(lm(), 1, n_az=1, candidates=(0, 3))) == 2
    for got, want in zip(r._renderer.cams, (full[0], full[3]), strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_pose_tiles_of_no_candidates_pins_without_uploading(rig):
    r, log = rig()
    assert r.pose_tiles(lm(), 0, candidates=()) == []
    assert r.resident["m0"].in_flight and r.is_resident(0)
    assert log == [] and not r.resident["m0"].uploaded
    r.views(None, 0, (0, 0, 1))              # the revisit still needs no mesh
    assert ("add", "m0") not in log


# `rotation_to_z_up`'s pin moved to tests/test_pose.py with the function
# (2026-08-19). It asserts against Open3D directly now rather than against
# transcribed matrices, which is the stronger form of the same claim.


def test_views_count_is_views_times_elevations(rig):
    r, _ = rig()
    views = r.views(lm(), 0, (0.0, 0.0, 1.0))
    assert len(views) == 8 * 2
    assert all(isinstance(v, np.ndarray) for v in views)


# --- the tight per-view fit (LEARNINGS 2026-08-29, the renderer pilot) -------
#
# Pure numpy against `tight_view_cams`: the fit is geometry, and geometry is
# the half that can be checked without a GPU. What it buys in pixels is the
# pilot's measurement, not a unit test's.

FOV = 45.0                                   # what `_shoot` passes setup_camera
T = np.tan(np.radians(FOV / 2))


def cloud(sx, sy, sz, n=2000, seed=1):
    """A box-shaped vertex cloud, corners included so the extremes are real."""
    rng = np.random.default_rng(seed)
    half = np.array([sx, sy, sz], dtype=float) / 2
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1)
                        for c in (-1, 1)], dtype=float) * half
    return np.vstack([corners, rng.uniform(-1, 1, (n, 3)) * half])


def old_radius(verts):
    """The framing this replaced: 1.4x the norm of the AABB extent."""
    return float(np.linalg.norm(verts.max(0) - verts.min(0)) * 1.4)


def worst_fill(verts, center, cams, angles):
    """Largest fraction of the half-frustum any vertex reaches, per view.

    1.0 means a vertex sits exactly on the frame edge; above 1.0 it is cropped.
    """
    out = []
    for (_, eye, up, _), (az, elev) in zip(cams, angles):
        d = (eye - center) / np.linalg.norm(eye - center)
        right = np.cross(-d, up)
        right /= np.linalg.norm(right)
        rel = verts - center
        depth = np.linalg.norm(eye - center) - rel @ d      # camera -> vertex
        half = np.maximum(np.abs(rel @ right), np.abs(rel @ up))
        out.append(float(np.max(half / (T * depth))))
    return out


def test_tight_fit_frames_a_thin_model_closer_than_the_orbit_it_replaced():
    """A 1x1x10 tower: the extent norm is set by the long axis, so the old
    single radius pushed the side views far enough back to fit a diagonal
    nothing in them was ever going to show. The pilot's ~1.7x pixels is this."""
    verts = cloud(1, 1, 10)
    center = np.zeros(3)
    angles = [(a, 0.0) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    dists = [np.linalg.norm(eye - center)
             for _, eye, _, _ in tight_view_cams(verts, center, angles)]
    assert max(dists) < old_radius(verts)
    assert min(dists) > 0


def test_the_fit_crops_nothing_and_the_margin_is_the_only_reason():
    """Safety and its price in one assertion. The distance formula is exactly
    tangent: at margin 1.0 the extreme vertex lands *on* the frame edge in
    every view, so the 5% is the whole of the tolerance rather than a
    decoration on slack the formula already had — and a mesh is only as safe
    from cropping as the margin makes it."""
    verts = cloud(1, 1, 10)
    center = np.array([0.3, -0.2, 1.0])      # off-origin: rel is what matters
    verts = verts + center
    angles = [(a, e) for e in (0.0, np.deg2rad(20), np.deg2rad(-20))
              for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]

    bare = worst_fill(verts, center,
                      tight_view_cams(verts, center, angles, margin=1.0), angles)
    assert np.allclose(bare, 1.0, atol=1e-12)             # exactly on the edge

    fills = worst_fill(verts, center,
                       tight_view_cams(verts, center, angles), angles)
    assert max(fills) < 1.0                               # nothing cropped
    # the slack is bounded by 5% and slightly under it: backing off scales the
    # camera distance, not the model's depth, so the near half of the mesh
    # gains a little more room than the far half
    assert max(fills) <= 1 / 1.05
    assert min(fills) > 0.9


def test_distance_follows_the_silhouette_not_one_radius():
    """A 10x1x1 bar seen end-on presents a 1x1 square and seen broadside a
    10x1 slab, so the two views cannot share a distance — which is the whole
    difference from `rotated_cams`' single radius."""
    verts = cloud(10, 1, 1)
    center = np.zeros(3)
    angles = [(0.0, 0.0), (np.pi / 2, 0.0)]               # end-on, broadside
    end_on, broadside = [np.linalg.norm(eye - center)
                         for _, eye, _, _ in tight_view_cams(verts, center, angles)]
    assert end_on < broadside
    assert broadside / end_on > 2                          # not a rounding wobble


def test_the_subsample_is_seeded_so_a_repeat_frames_identically(rig):
    """Above TIGHT_FIT_VERTS the fit runs on a sample, and an unseeded sample
    would move the cameras between two visits to the same mesh — a second
    source of render drift under one cache key, on top of the draw-history
    dependence there is no fixing (CLAUDE.md)."""
    # 3x the cap, not a hair over it: at a 98% sampling fraction two draws
    # keep the same extreme vertices and the test would pass unseeded
    rng = np.random.default_rng(7)
    big = o3d.geometry.TriangleMesh()
    big.vertices = o3d.utility.Vector3dVector(
        rng.normal(size=(3 * TIGHT_FIT_VERTS, 3)))
    r, _ = rig()
    r.views(LoadedMesh(file=Path("/nowhere/big.stl"), mesh=big, nbytes=100),
            0, (0.0, 1.0, 0.0))
    first = r._renderer.cams
    r._renderer.cams = []
    r.views(None, 0, (0.0, 1.0, 0.0))        # residency hit: same geometry
    assert len(first) == 8 * 2
    for a, b in zip(first, r._renderer.cams):
        assert a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))


def test_the_subsample_never_drops_an_axis_extremity(rig):
    """A sparse extremity can be sampled away outright — a 40-vertex antenna on
    a 3M-vertex mesh is drawn at 1-in-15 — and a fit that never saw it crops it
    in every view, which the 5% margin does not begin to cover. So `views`
    unions the per-axis extreme vertices back into the sample: the view looking
    down the antenna's own axis must be framed exactly as the full vertex array
    would frame it (adversarial review, 2026-08-31)."""
    rng = np.random.default_rng(7)
    verts = np.vstack([rng.normal(size=(3 * TIGHT_FIT_VERTS, 3)),
                       [[30.0, 0.0, 0.0]]])           # the antenna: one vertex
    # the test claims nothing unless the seeded sample really does miss it
    assert verts.shape[0] - 1 not in np.random.default_rng(0).choice(
        len(verts), TIGHT_FIT_VERTS, replace=False)
    spiked = o3d.geometry.TriangleMesh()
    spiked.vertices = o3d.utility.Vector3dVector(verts)
    r, _ = rig()
    r.views(LoadedMesh(file=Path("/nowhere/antenna.stl"), mesh=spiked, nbytes=100),
            0, (0.0, 0.0, 1.0))                       # +Z up: the copy is unrotated
    cams = r._renderer.cams
    center = cams[0][1]
    # the view aimed most directly down +x, where the antenna alone decides the
    # distance — everything else in the cloud is behind it and lands nearer
    i = int(np.argmax([(eye - center)[0] / np.linalg.norm(eye - center)
                       for _, _, eye, _ in cams]))
    angles = pose_mod.view_angles(8, [20.0, -20.0])
    exact = tight_view_cams(verts, center, angles)[i]
    assert np.isclose(np.linalg.norm(cams[i][2] - center),
                      np.linalg.norm(exact[1] - center))


def test_views_fits_the_rotated_copy_not_the_mesh_as_loaded(rig):
    """The fit reads `rot.vertices`, so the resolved up moves the framing — the
    same reason the copy is what gets rotated at all (I11). A 1x2x4 box, not a
    cube: an axis permutation maps a cube onto itself and the two framings
    would agree for the wrong reason."""
    slab = LoadedMesh(file=Path("/nowhere/slab.stl"), nbytes=100,
                      mesh=o3d.geometry.TriangleMesh.create_box(1.0, 2.0, 4.0))
    r, _ = rig()
    r.views(slab, 1, (0.0, 0.0, 1.0))
    z_up = [np.linalg.norm(e - c) for _, c, e, _ in r._renderer.cams]
    r._renderer.cams = []
    r.views(None, 1, (0.0, 1.0, 0.0))
    y_up = [np.linalg.norm(e - c) for _, c, e, _ in r._renderer.cams]
    assert len(z_up) == len(y_up)
    assert not np.allclose(z_up, y_up)


def test_the_pose_path_keeps_the_fixed_framing(rig):
    """Pose accuracy was tuned on the 1.4x extent-norm pixels and measures
    insensitive to framing, so `pose_tiles` must not inherit the view path's
    fit: one radius for all six candidates is what lets them share an upload."""
    r, _ = rig()
    r.pose_tiles(lm(), 0)
    rm = r.resident["m0"]
    dists = {round(float(np.linalg.norm(eye - center)), 9)
             for _, center, eye, _ in r._renderer.cams}
    assert dists == {round(rm.radius, 9)}


# --- residency and pinning ---------------------------------------------------

def test_pose_tiles_pins_and_views_is_the_consuming_clear(rig):
    r, _ = rig()
    r.pose_tiles(lm(), 3)
    assert r.resident["m3"].in_flight        # awaiting a pose answer
    r.views(None, 3, (0.0, 0.0, 1.0))        # the EmbedRenderTask consumes it
    assert not r.resident["m3"].in_flight    # K1: clear #1


def test_release_is_clear_number_two_and_unknown_is_a_noop(rig):
    r, _ = rig()
    r.pose_tiles(lm(), 3)
    r.release(3)
    assert not r.resident["m3"].in_flight
    r.release(3)                             # already cleared: no-op
    r.release(999)                           # unknown: no-op (K1)


def test_revisit_skips_the_loader_and_uploads_a_rotated_copy(rig):
    """The residency win after I11: the pose->embed revisit needs no
    LoadedMesh (no re-parse), and the original mesh `m5` is never re-uploaded
    — but the rotated copy is uploaded per visit, by design."""
    r, log = rig()
    r.pose_tiles(lm(), 5)
    assert r.is_resident(5)
    del log[:]
    r.views(None, 5, (0.0, 1.0, 0.0))        # residency hit: no LoadedMesh
    assert [e for e in log if e[0] == "add"] == [("add", ROTATED_NAME)]


def test_views_without_mesh_on_a_miss_raises(rig):
    r, _ = rig()
    assert not r.is_resident(7)
    with pytest.raises(ValueError):          # the child loop converts to
        r.views(None, 7, (0.0, 0.0, 1.0))    # Failure


# --- the view path: a rotated copy, never the resident original (I11) --------

def test_views_renders_a_copy_and_removes_it_again(rig):
    r, log = rig()
    r.views(lm(), 1, (0.0, 1.0, 0.0))
    assert [e for e in log if e[0] in ("add", "remove")] == [
        ("add", ROTATED_NAME), ("remove", ROTATED_NAME)]
    assert r._renderer.scene.geoms == {}      # nothing left in the scene
    assert r.is_resident(1)                   # but the mesh stays resident


def test_views_hides_the_resident_geometry_while_the_copy_shoots(rig):
    r, log = rig()
    r.pose_tiles(lm(), 1)                     # uploads and shows m1
    del log[:]
    r.views(None, 1, (0.0, 1.0, 0.0))
    assert log.index(("show", "m1", False)) < log.index(("add", ROTATED_NAME))
    assert not r._renderer.scene.geoms["m1"]
    assert r._visible is None                 # the copy is gone; nothing shows


def test_views_never_mutates_the_resident_mesh(rig):
    """The copy is what gets rotated — otherwise a second visit at another up
    would rotate an already-rotated mesh."""
    r, _ = rig()
    r.views(lm(), 1, (0.0, 1.0, 0.0))
    before = np.asarray(r.resident["m1"].mesh.vertices).copy()
    rotated = np.asarray(
        r._renderer.scene.uploaded[ROTATED_NAME].vertices).copy()
    r.views(None, 1, (0.0, 1.0, 0.0))
    after_copy = np.asarray(r._renderer.scene.uploaded[ROTATED_NAME].vertices)
    assert not np.allclose(before, rotated)   # the copy really was rotated
    assert np.allclose(np.asarray(r.resident["m1"].mesh.vertices), before)
    assert np.allclose(after_copy, rotated)   # same up, same pixels-to-be


# --- the byte-budgeted LRU ---------------------------------------------------

def test_over_budget_evicts_the_least_recently_used(rig):
    r, log = rig(make_cfg(budget_bytes=100))
    r.views(lm(60, "a.stl"), 1, (0.0, 0.0, 1.0))
    r.views(lm(60, "b.stl"), 2, (0.0, 0.0, 1.0))
    assert list(r.resident) == ["m2"]
    # an embed-only visit never uploads the original, so eviction has no
    # geometry to remove — only the rotated copies were ever in the scene
    assert not any(e[0] == "remove" and e[1] != ROTATED_NAME for e in log)


def test_eviction_removes_the_geometry_the_pose_path_uploaded(rig):
    r, log = rig(make_cfg(budget_bytes=100))
    r.pose_tiles(lm(60, "a.stl"), 1)
    r.release(1)                             # unpinned: normal LRU eligibility
    r.views(lm(60, "b.stl"), 2, (0.0, 0.0, 1.0))
    assert ("remove", "m1") in log
    assert list(r.resident) == ["m2"]


def test_lru_order_follows_touches_not_insertion(rig):
    r, _ = rig(make_cfg(budget_bytes=120))
    r.views(lm(50, "a.stl"), 1, (0.0, 0.0, 1.0))
    r.views(lm(50, "b.stl"), 2, (0.0, 0.0, 1.0))
    r.views(None, 1, (0.0, 0.0, 1.0))        # touch m1: m2 is now LRU
    r.views(lm(50, "c.stl"), 3, (0.0, 0.0, 1.0))
    assert set(r.resident) == {"m1", "m3"}   # m2 evicted, not m1


def test_in_flight_meshes_are_never_evicted(rig):
    r, log = rig(make_cfg(budget_bytes=100))
    r.pose_tiles(lm(60, "a.stl"), 1)         # pinned
    r.views(lm(60, "b.stl"), 2, (0.0, 0.0, 1.0))
    assert "m1" in r.resident                # soft bound: budget exceeded
    assert not any(e == ("remove", "m1") for e in log)
    r.release(1)                             # dropped to LRU eligibility
    r.views(lm(60, "c.stl"), 3, (0.0, 0.0, 1.0))
    assert "m1" not in r.resident


def test_evicting_the_visible_mesh_keeps_the_scene_consistent(rig):
    r, _ = rig(make_cfg(budget_bytes=100))
    r.pose_tiles(lm(60, "a.stl"), 1)         # pinned, skipped by eviction
    r.pose_tiles(lm(30, "b.stl"), 2)
    r.release(2)                             # visible, and now evictable
    r.pose_tiles(lm(60, "c.stl"), 3)         # forces m2 out
    assert set(r.resident) == {"m1", "m3"}
    assert r._visible == "m3"                # no dangling reference to m2


# --- saving (the child owns writing renders) ---------------------------------

def test_save_renders_writes_under_the_render_key(rig, tmp_path):
    root = tmp_path / "collection"
    (root / "kit").mkdir(parents=True)
    f = root / "kit" / "model.stl"
    f.write_bytes(b"")                       # rel_path resolves real paths
    cfg = make_cfg(save_renders_dir=tmp_path / "renders",
                   render_format="png", collection_root=root)
    r, _ = rig(cfg)
    images = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3
    r.save_renders(f, images)
    key = render_key(f, root)
    written = sorted(p.name for p in (tmp_path / "renders").iterdir())
    assert written == [f"{key}_view{i}.png" for i in range(3)]


def test_save_renders_is_a_noop_without_a_directory(rig):
    r, _ = rig()                             # save_renders_dir=None
    r.save_renders(Path("/nowhere/a.stl"),
                   [np.zeros((4, 4, 3), dtype=np.uint8)])   # must not raise


def test_save_renders_never_fails_the_run(rig, tmp_path, capsys):
    """Parity with today's save_renders: an OSError is reported, not raised —
    these files exist for a human, and the caller still sends its ack after
    this returns (K6)."""
    blocker = tmp_path / "renders"
    blocker.write_bytes(b"not a directory")
    cfg = make_cfg(save_renders_dir=blocker, collection_root=tmp_path)
    r, _ = rig(cfg)
    r.save_renders(tmp_path / "a.stl", [np.zeros((4, 4, 3), dtype=np.uint8)])
    assert "could not save renders" in capsys.readouterr().out
