"""src/renderer.py: the resident LRU (byte budget, in_flight pinning, K1
release semantics), tile/view shapes, the turned-geometry view path (I11), and
the child-owned render saving — against a fake OffscreenRenderer, because the
real one needs the GPU and, once created, must live for the process lifetime
(CLAUDE.md). What the fake pins is the *op log*: which geometry is uploaded,
shown, turned, and removed. The pixels are the eval harnesses' job."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from src import filament_scene
from src import pose as pose_mod
from src import renderer as renderer_mod
from src.loader import LoadedMesh, from_open3d
from src.messages import RenderConfig
from src.renderer import (FIT_CHUNK, Renderer, render_key, tensor_mesh,
                          tight_view_cams)


class FakeInnerScene:
    def set_sun_light(self, direction, color, intensity):
        pass


class FakeScene:
    def __init__(self, log):
        self.scene = FakeInnerScene()
        self.log = log
        self.geoms = {}                      # name -> visible
        self.uploaded = {}                   # name -> the mesh last handed over
        self.turned = {}                     # name -> 4x4, while in the scene

    def add_geometry(self, name, mesh, mat):
        assert name not in self.geoms, f"double add of {name}"
        self.geoms[name] = True              # Open3D adds visible
        self.uploaded[name] = mesh
        self.log.append(("add", name))

    def show_geometry(self, name, visible):
        assert name in self.geoms, f"show of unknown {name}"
        self.geoms[name] = visible
        self.log.append(("show", name, visible))

    def set_geometry_transform(self, name, transform):
        assert name in self.geoms, f"transform of unknown {name}"
        self.turned[name] = np.array(transform)
        self.log.append(("turn", name))

    def remove_geometry(self, name):
        assert name in self.geoms, f"remove of unknown {name}"
        del self.geoms[name]
        self.turned.pop(name, None)
        self.log.append(("remove", name))


class FakeOffscreen:
    """What Renderer touches after construction — never destroyed, like the
    real one."""

    def __init__(self, log):
        self.scene = FakeScene(log)
        self.cams = []                       # not in the op log: framing is a
                                             # separate claim from what the
                                             # scene was asked to hold
        self.fars = []
        self.shots = []                      # what each frame showed, and how
                                             # it was turned

    def setup_camera(self, fov, center, eye, up, near_clip=-1.0, far_clip=-1.0):
        self.cams.append((fov, np.asarray(center), np.asarray(eye),
                          np.asarray(up)))
        self.fars.append(far_clip)

    def render_to_image(self):
        shown = [n for n, visible in self.scene.geoms.items() if visible]
        self.shots.append((shown, [self.scene.turned.get(n) for n in shown]))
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
    monkeypatch.setenv("MINI_RENDERER", "open3d")
    monkeypatch.setattr(renderer_mod, "make_offscreen",
                        lambda size: FakeOffscreen(log))

    def make(cfg=None):
        return Renderer(cfg or make_cfg()), log
    return make


def lm(nbytes=100, name="a.stl", size=(1.0, 1.0, 1.0)):
    mesh = from_open3d(o3d.geometry.TriangleMesh.create_box(*size),
                       f"/nowhere/{name}")
    return replace(mesh, nbytes=nbytes)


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
    full = list(r.scene._renderer.cams)
    r.scene._renderer.cams.clear()
    assert len(r.pose_tiles(lm(), 1, n_az=1, candidates=(0, 3))) == 2
    for got, want in zip(r.scene._renderer.cams, (full[0], full[3]), strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_pose_tiles_of_no_candidates_pins_without_uploading(rig):
    r, log = rig()
    assert r.pose_tiles(lm(), 0, candidates=()) == []
    assert r.resident["m0"].in_flight and r.is_resident(0)
    assert log == [] and not r.resident["m0"].uploaded
    r.views(None, 0, (0, 0, 1))              # the revisit still needs no mesh,
    assert [e for e in log if e[0] == "add"] == [("add", "m0")]    # and uploads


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
Z_UP = np.eye(3)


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
             for _, eye, _, _ in tight_view_cams(Z_UP, verts, center, angles)]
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
                      tight_view_cams(Z_UP, verts, center, angles, margin=1.0), angles)
    assert np.allclose(bare, 1.0, atol=1e-5)    # on the edge, to the float32 fit

    fills = worst_fill(verts, center,
                       tight_view_cams(Z_UP, verts, center, angles), angles)
    assert max(fills) < 1.0                               # nothing cropped
    # the slack is bounded by 5% and slightly under it: backing off scales the
    # camera distance, not the model's depth, so the near half of the mesh
    # gains a little more room than the far half
    assert max(fills) <= 1 / 1.05 + 1e-5
    assert min(fills) > 0.9


def test_distance_follows_the_silhouette_not_one_radius():
    """A 10x1x1 bar seen end-on presents a 1x1 square and seen broadside a
    10x1 slab, so the two views cannot share a distance — which is the whole
    difference from `rotated_cams`' single radius."""
    verts = cloud(10, 1, 1)
    center = np.zeros(3)
    angles = [(0.0, 0.0), (np.pi / 2, 0.0)]               # end-on, broadside
    end_on, broadside = [np.linalg.norm(eye - center)
                         for _, eye, _, _ in tight_view_cams(Z_UP, verts, center, angles)]
    assert end_on < broadside
    assert broadside / end_on > 2                          # not a rounding wobble


def fit_by_projection(verts, center, angles, margin=1.05):
    """The fit written the long way: project every vertex into every view."""
    out = []
    for az, elev in angles:
        eye, up, _ = renderer_mod.orbit_camera(np.zeros(3), 1.0, az, elev)
        right = np.cross(-eye, up)
        right /= np.linalg.norm(right)
        rel = verts - center
        half = np.maximum(np.abs(rel @ right), np.abs(rel @ up))
        out.append(float(np.max(rel @ eye + half / T)) * margin)
    return out


@pytest.mark.parametrize("up", pose_mod.UP_CANDIDATES)
def test_the_fit_equals_projecting_the_turned_mesh(up):
    """The fit never turns the mesh; it turns its directions back instead. So
    the oracle is the thing it avoids: rotate every vertex, then project. The
    cloud trails off to one side of each axis: R and its transpose differ by a
    half turn, which a cloud with box corners fits equally well. It sits far
    from the origin, where float32 coordinates would lose the shape."""
    R = pose_mod.rotation_to_z_up(up)
    verts = (np.random.default_rng(1).exponential(size=(2000, 3)) * (1, 2, 5)
             + (4e5, -7e4, 3e4))
    center = (verts.min(0) + verts.max(0)) / 2
    angles = pose_mod.view_angles(8, [20.0, -20.0])
    turned = verts @ R.T
    turned_center = (turned.min(0) + turned.max(0)) / 2
    cams = tight_view_cams(R, verts, center, angles)
    assert all(np.allclose(c, turned_center) for c, _, _, _ in cams)
    assert np.allclose([np.linalg.norm(eye - c) for c, eye, _, _ in cams],
                       fit_by_projection(turned, turned_center, angles), rtol=1e-5)


def test_the_fit_reads_every_vertex_across_chunks():
    """One off-axis vertex decides the framing wherever it sits in the array:
    in the last, partial chunk, or on either side of a chunk boundary. It is off
    every axis because an extreme of the AABB is the easy case."""
    rng = np.random.default_rng(7)
    base = rng.normal(size=(3 * FIT_CHUNK + 5, 3)) * 0.1
    base[:6] = 4 * np.vstack([np.eye(3), -np.eye(3)])
    angles = pose_mod.view_angles(8, [20.0])
    plain = fit_by_projection(base, np.zeros(3), angles)
    for at in (len(base) - 1, FIT_CHUNK - 1, FIT_CHUNK, 2 * FIT_CHUNK):
        verts = base.copy()
        verts[at] = (3.9, 3.9, 3.9)
        want = fit_by_projection(verts, np.zeros(3), angles)
        assert not np.allclose(want, plain, rtol=1e-2)
        got = [np.linalg.norm(eye) for _, eye, _, _ in
               tight_view_cams(Z_UP, verts, np.zeros(3), angles)]
        assert np.allclose(got, want, rtol=1e-5)


def test_views_fits_the_turned_mesh_not_the_mesh_as_loaded(rig):
    """The resolved up moves the framing. A 1x2x4 box, not a cube: an axis
    permutation maps a cube onto itself and the two framings would agree for
    the wrong reason."""
    slab = lm(name="slab.stl", size=(1.0, 2.0, 4.0))
    r, _ = rig()
    r.views(slab, 1, (0.0, 0.0, 1.0))
    z_up = [np.linalg.norm(e - c) for _, c, e, _ in r.scene._renderer.cams]
    r.scene._renderer.cams = []
    r.views(None, 1, (0.0, 1.0, 0.0))
    y_up = [np.linalg.norm(e - c) for _, c, e, _ in r.scene._renderer.cams]
    assert len(z_up) == len(y_up)
    assert not np.allclose(z_up, y_up)


def test_views_fits_every_vertex_of_a_large_mesh(rig):
    """A fit over part of the mesh crops whatever the rest of it holds."""
    verts = np.random.default_rng(2).uniform(-1, 1, (300_000, 3))
    verts[:6] = 4 * np.vstack([np.eye(3), -np.eye(3)])
    # a vertex that no 200k draw of this seed holds, so a seeded sample misses it
    sampled = np.random.default_rng(0).choice(len(verts), 200_000, replace=False)
    verts[np.setdiff1d(np.arange(len(verts)), sampled)[-1]] = (3.9, 3.9, 3.9)
    big = LoadedMesh(file=Path("/nowhere/big.stl"), nbytes=100,
                     tris=verts.reshape(-1, 3, 3).astype(np.float32))
    r, _ = rig()
    r.views(big, 1, (0.0, 0.0, 1.0))
    got = [np.linalg.norm(e - c) for _, c, e, _ in r.scene._renderer.cams]
    angles = pose_mod.view_angles(8, [20.0, -20.0])
    assert np.allclose(got, fit_by_projection(verts, np.zeros(3), angles), rtol=1e-5)


# --- the far plane -----------------------------------------------------------

def test_every_shot_sets_its_own_far_plane(rig):
    """Left to Open3D, the far plane carries every mesh drawn before (the
    docstring of `far_plane`). So the same mesh must get the same planes in company
    as alone, on both paths."""
    def fars(r, index):
        r.scene._renderer.fars = []
        r.pose_tiles(lm(size=(1.0, 2.0, 4.0)), index)
        r.views(None, index, (0.0, 1.0, 0.0))
        return r.scene._renderer.fars

    alone, _ = rig()
    company, _ = rig()
    company.pose_tiles(lm(size=(900.0, 900.0, 900.0)), 1)
    want = fars(alone, 2)
    assert len(want) == 12 + 16
    assert all(far > 0 for far in want)          # non-positive means "default"
    assert fars(company, 2) == want


@pytest.mark.parametrize("size", [(1, 1, 60), (60, 1, 1), (40, 40, 0.1), (1e-3,) * 3])
@pytest.mark.parametrize("offset", [0.0, 5e3])
def test_the_far_plane_clears_the_mesh(rig, size, offset):
    """The rig's worst cases are long, thin and lying along the view. The upper
    bound matters as much: a plane too far out drops cast shadows."""
    r, _ = rig()
    mesh = lm(size=size)
    mesh.tris[..., 0] += offset
    r.pose_tiles(mesh, 1)
    r.views(None, 1, (0.0, 1.0, 0.0))
    reach = np.linalg.norm(size)                 # the whole diagonal, for slack
    for (_, center, eye, _), far in zip(r.scene._renderer.cams, r.scene._renderer.fars):
        dist = np.linalg.norm(eye - center)
        assert dist + reach < far < 30 * dist + 1
        assert far > 1                           # past the near plane


def test_the_pose_path_keeps_the_fixed_framing(rig):
    """Pose accuracy was tuned on the 1.4x extent-norm pixels and measures
    insensitive to framing, so `pose_tiles` must not inherit the view path's
    fit: one radius for all six candidates is what lets them share an upload."""
    r, _ = rig()
    r.pose_tiles(lm(), 0)
    rm = r.resident["m0"]
    dists = {round(float(np.linalg.norm(eye - center)), 9)
             for _, center, eye, _ in r.scene._renderer.cams}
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


def test_the_views_reuse_the_pose_passes_upload(rig):
    """The pose->embed revisit needs no LoadedMesh and no second upload: one
    `add` over the mesh's whole life."""
    r, log = rig()
    r.pose_tiles(lm(), 5)
    assert r.is_resident(5)
    r.views(None, 5, (0.0, 1.0, 0.0))        # residency hit: no LoadedMesh
    assert [e for e in log if e[0] == "add"] == [("add", "m5")]


def test_views_uploads_a_mesh_the_pose_pass_never_saw(rig):
    """A pose that came from the cache: nothing is resident, and `views` is the
    mesh's first and only visit."""
    r, log = rig()
    assert len(r.views(lm(), 6, (0.0, 1.0, 0.0))) == 16
    assert [e for e in log if e[0] == "add"] == [("add", "m6")]


def test_what_goes_up_is_the_tensor_mesh(rig):
    r, _ = rig()
    r.pose_tiles(lm(), 1)
    assert isinstance(r.scene._renderer.scene.uploaded["m1"], o3d.t.geometry.TriangleMesh)


def test_views_after_the_upload_was_evicted_uploads_again(rig):
    """The pose pass's mesh can be gone by the time its views come: released,
    then evicted for another. The child loop then hands over a fresh load."""
    r, log = rig(make_cfg(budget_bytes=100))
    r.pose_tiles(lm(60, "a.stl"), 1)
    r.release(1)
    r.pose_tiles(lm(60, "b.stl"), 2)
    assert not r.is_resident(1)
    del log[:]
    r.views(lm(60, "a.stl"), 1, (0.0, 1.0, 0.0))
    assert [e for e in log if e[0] == "add"] == [("add", "m1")]


def test_views_without_mesh_on_a_miss_raises(rig):
    r, _ = rig()
    assert not r.is_resident(7)
    with pytest.raises(ValueError):          # the child loop converts to
        r.views(None, 7, (0.0, 0.0, 1.0))    # Failure


# --- the view path: turned geometry, never a turned camera (I11) -------------

def test_views_turns_the_geometry_and_only_it_shows(rig):
    r, _ = rig()
    r.pose_tiles(lm(name="other.stl"), 1)     # in the scene, and visible
    r.scene._renderer.shots = []
    r.views(lm(), 2, (0.0, 1.0, 0.0))
    want = np.eye(4)
    want[:3, :3] = pose_mod.rotation_to_z_up((0.0, 1.0, 0.0))
    assert len(r.scene._renderer.shots) == 16
    for shown, turns in r.scene._renderer.shots:
        assert shown == ["m2"]
        assert np.array_equal(turns[0], want)


def test_pose_tiles_shoots_the_mesh_as_loaded_even_after_views(rig):
    """`pose_tiles` carries its rotations in the cameras, so a turn left on the
    geometry would rotate every candidate twice."""
    r, _ = rig()
    r.pose_tiles(lm(), 1)
    r.views(None, 1, (0.0, 1.0, 0.0))
    r.scene._renderer.shots = []
    r.pose_tiles(lm(), 1)
    assert r.scene._renderer.shots == [(["m1"], [None])] * 12


def test_views_frees_the_scene_geometry_and_keeps_the_mesh(rig):
    r, _ = rig()
    mesh = lm(size=(1.0, 2.0, 4.0))
    before = mesh.tris.copy()
    r.pose_tiles(mesh, 1)
    r.views(None, 1, (0.0, 1.0, 0.0))
    assert r.scene._renderer.scene.geoms == {}
    assert r.scene._visible is None
    assert r.is_resident(1)
    assert np.array_equal(r.resident["m1"].mesh.tris, before)
    r.scene._renderer.shots = []
    r.views(None, 1, (0.0, 0.0, 1.0))         # and can be visited at another up
    assert all(np.array_equal(t[0], np.eye(4)) for _, t in r.scene._renderer.shots)


def test_a_shot_that_raises_leaves_no_turned_geometry_behind(rig, monkeypatch):
    """The child loop turns the exception into a Failure and carries on, so the
    next mesh must not share the scene with this one."""
    r, _ = rig()
    r.pose_tiles(lm(), 1)
    with monkeypatch.context() as m:
        m.setattr(r.scene._renderer, "render_to_image", lambda: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            r.views(None, 1, (0.0, 1.0, 0.0))
    assert r.scene._renderer.scene.geoms == {}
    r.scene._renderer.shots = []
    r.views(lm(), 2, (0.0, 1.0, 0.0))
    assert all(shown == ["m2"] for shown, _ in r.scene._renderer.shots)


def test_the_open3d_upload_carries_the_loaders_arrays():
    mesh = lm(size=(1.0, 2.0, 4.0))
    t = tensor_mesh(mesh)
    # Filament takes the buffers as they are, so the dtype is part of the upload
    assert t.vertex.positions.dtype == o3d.core.float32
    assert t.vertex.normals.dtype == o3d.core.float32
    assert np.array_equal(t.vertex.positions.numpy(), mesh.tris.reshape(-1, 3))
    assert np.array_equal(t.vertex.normals.numpy(), mesh.normals.reshape(-1, 3))
    assert np.array_equal(t.triangle.indices.numpy().ravel(), np.arange(36))
    # a triangle attribute would make Open3D duplicate every vertex on upload
    assert "normals" not in t.triangle


def test_flat_normals_are_open3ds_for_a_soup():
    """What a binary STL uploads when Open3D draws it: the normals
    `compute_vertex_normals` used to give, down to the last bit, with a
    triangle of no area among them."""
    tris = np.random.default_rng(0).normal(size=(500, 3, 3)).astype(np.float32)
    tris[7] = tris[7, 0]
    soup = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(tris.reshape(-1, 3).astype(float)),
        o3d.utility.Vector3iVector(np.arange(1500).reshape(-1, 3)))
    soup.compute_vertex_normals()
    want = np.asarray(soup.vertex_normals).astype(np.float32)
    assert np.array_equal(renderer_mod.flat_normals(tris), want)


def test_bounds_are_open3ds_nans_included():
    rng = np.random.default_rng(0)
    for nans in ([], [(3, 1, 2)], [(0, 0, 1)], [(0, 0, 0), (5, 2, 1)]):
        tris = rng.normal(size=(50, 3, 3)).astype(np.float32)
        for at in nans:
            tris[at] = np.nan
        points = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(tris.reshape(-1, 3).astype(float)))
        low, high = renderer_mod.bounds(tris)
        assert np.array_equal(low, points.get_min_bound(), equal_nan=True)
        assert np.array_equal(high, points.get_max_bound(), equal_nan=True)


@pytest.mark.parametrize("where, value", [
    (..., 3.0), (..., np.nan), ((..., 0), np.nan), ((0, 0, 0), np.nan)])
def test_a_mesh_without_bounds_is_an_error_before_it_is_uploaded(rig, where, value):
    """Each made Filament or Open3D raise when the bounds were Open3D's."""
    r, log = rig()
    mesh = lm()
    mesh.tris[where] = value
    with pytest.raises(ValueError, match="bounds"):
        r.pose_tiles(mesh, 0)
    assert not r.resident and not log


# --- which scene -------------------------------------------------------------

@pytest.mark.parametrize("problem", [filament_scene.Unavailable, PermissionError,
                                     AttributeError])
def test_without_the_module_open3d_draws_and_one_line_says_so(
        monkeypatch, capsys, problem):
    """The module is optional: no compiler, no build, or another Open3D must
    leave a renderer that works."""
    def unavailable(*args):
        raise problem("not built")
    monkeypatch.delenv("MINI_RENDERER", raising=False)
    monkeypatch.setattr(filament_scene, "FilamentScene", unavailable)
    monkeypatch.setattr(renderer_mod, "make_offscreen", lambda size: FakeOffscreen([]))
    r = Renderer(make_cfg())
    assert isinstance(r.scene, renderer_mod.Open3DScene)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "not built" in out
    assert len(r.views(lm(), 1, (0.0, 1.0, 0.0))) == 16


# --- the byte-budgeted LRU ---------------------------------------------------

def test_over_budget_evicts_the_least_recently_used(rig):
    r, log = rig(make_cfg(budget_bytes=100))
    r.views(lm(60, "a.stl"), 1, (0.0, 0.0, 1.0))
    r.views(lm(60, "b.stl"), 2, (0.0, 0.0, 1.0))
    assert list(r.resident) == ["m2"]
    # `views` already took m1 out of the scene; eviction must not try again
    assert log.count(("remove", "m1")) == 1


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
    assert r.scene._visible == "m3"                # no dangling reference to m2


@pytest.mark.parametrize("fails_in", ["views", "eviction"])
def test_a_remove_that_fails_costs_one_file(rig, monkeypatch, fails_in):
    """The entry has to be gone from the bookkeeping by then, or every later
    mesh that needs the room fails on it too."""
    r, _ = rig(make_cfg(budget_bytes=100))
    real, broken = r.scene.remove, []

    def remove(name):
        if name == "m1":
            broken.append(name)
            raise RuntimeError("Filament")
        real(name)
    monkeypatch.setattr(r.scene, "remove", remove)
    up = (0.0, 0.0, 1.0)
    if fails_in == "views":
        with pytest.raises(RuntimeError):
            r.views(lm(60, "a.stl"), 1, up)
    else:
        r.pose_tiles(lm(60, "a.stl"), 1)
        r.release(1)
        with pytest.raises(RuntimeError):
            r.views(lm(60, "b.stl"), 2, up)
    r.views(lm(60, "c.stl"), 3, up)
    assert broken == ["m1"] and list(r.resident) == ["m3"]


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
