"""The render child's Renderer: pose tiles, classification views, and the
byte-budgeted resident-mesh LRU (docs/actor-refactor/interfaces.md §Render
child, data_structures.md §Renderer-child mesh residency).

Hard constraints this module is built around (CLAUDE.md):

* The scene is created once and **never destroyed**, whichever `make_scene`
  picks: our Filament module when it has been built (`src/filament_scene.py`),
  Open3D's `OffscreenRenderer` when not. Filament throws from the latter's
  destructor, so teardown aborts. The child exits via `os._exit(0)`
  (render_child.py) precisely so interpreter teardown never reaches it. There
  is no `close()` here on purpose.
* The classification views turn **the geometry**, never the camera (I11). The
  ambient fill is a world-fixed environment map and this Open3D build exposes
  no `set_indirect_light_rotation`, so carrying the rotation in the cameras
  changes what the fill illuminates: up to 75/255 on half the pixels
  (`eval/views_camera_rotation.py`,
  `docs/learnings/2026-08-17-camera-rotation-and-the-world-fixed-fill.md`).
  `views` turns the uploaded geometry through its scene transform, so the
  pose pass's upload serves both passes and the host mesh is never touched.
* `pose_tiles` keeps the camera-carried rotation. Production
  (`render_up_candidate_grid`) has always rendered the pose tiles that way,
  the pose cache's provenance is those pixels, and `pose_tiles` reproduces
  the path exactly. Its *framing* is exact — resolved ups are the six signed
  axis candidates (pose.UP_CANDIDATES), and a signed axis permutation maps
  the AABB to the permuted box, so the rotated centre is `R @ center` with
  the radius unchanged. It also keeps the fixed 1.4x extent-norm radius that
  `views` gave up for a per-view tight fit (`tight_view_cams`, 2026-08-31):
  one radius across all six candidates is what lets them share an upload, and
  pose accuracy measures insensitive to framing where classification does not.

Rendering extraction source: `classify_stls.py` (make_renderer, orbit_camera,
view_angles, render_up_candidate_grid's camera trick, save_renders,
RENDER_FORMATS). This module is the one home for all of it except
`view_angles` and `rotation_to_z_up`, which moved on to `src/pose.py`
(2026-08-19) so a consumer can name a camera angle, or the rotation a pose
implies, without importing open3d — both are pure numpy and neither ever
touched a mesh. `Renderer` calls them through `pose.` rather than importing
the names, so that `renderer.view_angles` does not resolve and this module
cannot become a re-export of them (review, 2026-08-19) — the CLI's
parallel single-process render path was deleted in the eval-debt cleanup
(2026-08-18) and `eval/rig.py` drives the `Renderer` below instead — and
`render_key` moved down to `identity` (the parent's cache checker needs it
too). The child owns saving renders (data_structures Q2): the pixels are
already in its memory. The CLI still reads `RENDER_FORMATS` for
`--render-format`'s choices, inside `main()` so that its module scope stays
open3d-free (interfaces.md's import table).
"""
import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering
from PIL import Image

from src import filament_scene, pose
from src.identity import render_key
from src.loader import LoadedMesh
from src.messages import RenderConfig

# The vertical FOV every shot is set up with, and the one `tight_view_cams`
# fits against. One constant because a fit computed at one FOV and shot at
# another is not tight — it is wrong in whichever direction the two differ.
FOV_DEG = 45.0

CLAY_GREY = 0.7
SUN_INTENSITY = 90000.0
# Ambient fill. The sun is the only light Filament gives us here —
# add_directional_/point_/spot_light all return True and then render as a
# <0.1/255 no-op — so with indirect light off, every surface facing away from
# the key falls to pure black and swallows detail (an 11% of object pixels
# under 25/255 on a hat brim shading a face). The built-in environment map is
# world-fixed and does not orbit with the camera, so it is deliberately kept
# far below the key: at 10k the crushed-black fraction is 0, while the
# brightness it adds still swings ~30/255 across azimuths.
FILL_INTENSITY = 10000.0

UP_TILE_ELEVATION = 20.0  # pose contact sheet: fixed, independent of --elevations
# Views per up candidate for the ensemble; 2, not 4: measured on all 49 labels
# at production pixels, halving the azimuths flips zero ensemble picks and
# costs one extra escalation, for half of pose-embed — the run's largest GPU
# item (eval/tile_count.py, LEARNINGS 2026-08-13). 1 is not safe: it breaks
# three models including 32mm_Gate_L. That is for the six-way sweep; a
# calibrated tower uses `pose.TileRecipe.azimuths` instead.
UP_TILE_AZIMUTHS = 2

# Vertices per matmul in `tight_view_cams`: small enough that a chunk and its
# projections stay in cache, and that a mesh in the tens of millions never
# needs its projections in memory at once.
FIT_CHUNK = 16_384

# Encodings for saved renders. Written and never read back — the classifier
# always embeds the in-memory render — so a lossy format costs only what a
# human eye needs. Measured at 2048 px: jpg 0.13 s / 205 KB, png 3.83 s /
# 3.9 MB, webp 1.02 s / 100 KB; compress_level=1 is byte-identical to PIL's
# default 6 and 6.1x faster.
RENDER_FORMATS = {
    "jpg": (".jpg", {"quality": 92}),
    "png": (".png", {"compress_level": 1}),
    "webp": (".webp", {"quality": 90}),
}


def orbit_camera(center, radius, az, elev):
    """(eye, camera-up, sun direction) for one turntable position, Z-up world."""
    eye = center + radius * np.array(
        [np.cos(az) * np.cos(elev), np.sin(az) * np.cos(elev), np.sin(elev)]
    )
    # Camera 'up' is world +Z carried along the orbit, not +Z itself: the two
    # frame the image identically, but past |elev| 87.44 (|up . view| > 0.999)
    # Filament calls +Z degenerate and swaps in a fixed fallback up, which
    # freezes the image orientation so azimuth stops changing the render.
    up = np.array([-np.cos(az) * np.sin(elev), -np.sin(az) * np.sin(elev), np.cos(elev)])
    # headlight: key light shines from the camera, tilted downward in world
    # space so shading is consistent with "up" from every orbit angle
    sun = (center - eye) / np.linalg.norm(center - eye) + np.array([0, 0, -0.6])
    return eye, up, sun / np.linalg.norm(sun)


def tight_view_cams(R, verts, center, angles, fov_deg=FOV_DEG, margin=1.05):
    """Per-view camera tuples framed to the silhouette of the mesh R turns.

    One orbit distance per (az, elev): back the camera off until the widest of
    |x|,|y| over every vertex just fits the frustum. `verts` and `center` are
    the mesh as loaded, like `rotated_cams`' arguments, and R is a signed axis
    permutation for the same reason; the cameras come back in the frame R takes
    the mesh to. A caller that overrides `fov_deg` must shoot at
    that FOV too: a fit computed at one FOV and shot at another is wrong in
    whichever direction the two differ.

    A vertex at (x, y) with depth z toward the camera needs a distance of
    z + max(|x|, |y|) / t, the largest of four linear functions of the vertex.
    So the whole fit is a maximum over four directions per view, and turning
    those directions back by R saves turning the mesh.

    Pure numpy, and `verts` is an array rather than a mesh: the fit is
    geometry, not rendering, so it is testable without a GPU."""
    t = np.tan(np.radians(fov_deg / 2))
    turned_center = R @ center
    directions = []
    for az, elev in angles:
        eye, up, _ = orbit_camera(np.zeros(3), 1.0, az, elev)  # eye: unit, out
        right = np.cross(-eye, up)
        right /= np.linalg.norm(right)
        directions += [eye + right / t, eye - right / t, eye + up / t, eye - up / t]
    directions = (np.array(directions) @ R).astype(np.float32)
    reach = np.full(len(directions), -np.inf)
    for i in range(0, len(verts), FIT_CHUNK):
        rel = (verts[i:i + FIT_CHUNK] - center).astype(np.float32)
        reach = np.maximum(reach, (directions @ rel.T).max(axis=1))
    cams = []
    for (az, elev), dist in zip(angles, reach.reshape(-1, 4).max(axis=1) * margin):
        eye, up, sun = orbit_camera(turned_center, float(dist), az, elev)
        cams.append((turned_center, eye, up, sun))
    return cams


def rotated_cams(R, center, radius, angles):
    """The camera-carried rotation: each camera computed in the frame R takes
    the mesh to, then carried back with R.T so the geometry never moves.

    Exact as *framing* when R is a signed axis permutation — the rotated AABB
    is the permuted box, so its centre is R @ center and the framing radius is
    unchanged — which is why the pose path (`_shoot_rotated`) can shoot six
    candidate ups from one upload. Exact as *framing*, not as pixels: the
    ambient fill is world-fixed, which is why the classification views turn
    the geometry instead (I11, module docstring)."""
    c_rot = R @ center
    cams = []
    for az, elev in angles:
        eye, cam_up, sun = orbit_camera(c_rot, radius, az, elev)
        cams.append((R.T @ c_rot, R.T @ eye, R.T @ cam_up, R.T @ sun))
    return cams


def far_plane(center, eye):
    """Open3D's default far plane is not a function of the shot: it reads the
    camera's previous position and the bounds of every mesh ever added, and a
    far enough one drops cast shadows. Ten orbit distances clears any mesh the
    camera frames; a hundred already loses some shadows. The + 1 keeps it past
    the near plane for a degenerate mesh."""
    return 10 * float(np.linalg.norm(eye - center)) + 1


def bounds(tris):
    """(low, high) corners of the box around the triangles. One axis at a time,
    which is several times faster than numpy's `min(axis=0)`. A NaN counts only
    in the first corner, as in Open3D's `get_min_bound`."""
    axes = tris.reshape(-1, 3).T
    low = [np.minimum(x[0], np.fmin.reduce(x)) for x in axes]
    high = [np.maximum(x[0], np.fmax.reduce(x)) for x in axes]
    return np.array(low, float), np.array(high, float)


def make_offscreen(size):
    """The one `OffscreenRenderer`, scene rig included (key light from above
    plus ambient fill — meshes are rotated into Z-up world space before
    rendering, so the rig is correct for any --up-axis choice). Module-level so
    tests can substitute a fake without touching the GPU. The returned renderer
    is kept for the process lifetime and never destroyed (CLAUDE.md)."""
    renderer = rendering.OffscreenRenderer(size, size)
    scene = renderer.scene.scene
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    scene.enable_indirect_light(True)
    scene.set_indirect_light_intensity(FILL_INTENSITY)
    scene.enable_sun_light(True)  # direction is set per view in _shoot
    return renderer


def flat_normals(tris):
    """Each triangle's unit normal at its three corners, as Open3D's
    `compute_vertex_normals` gives a mesh that shares no vertices."""
    a, b, c = tris.astype(np.float64).transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    return np.repeat(n.astype(np.float32), 3, axis=0)


def tensor_mesh(lm: LoadedMesh):
    """The mesh as float32 tensors, which is what gets uploaded. Open3D packs a
    legacy mesh into one interleaved vertex buffer and a tensor mesh into one
    buffer per attribute, and the second draws faster."""
    tensor = o3d.core.Tensor.from_numpy
    out = o3d.t.geometry.TriangleMesh(
        tensor(lm.tris.reshape(-1, 3)),
        tensor(np.arange(3 * len(lm.tris), dtype=np.uint32).reshape(-1, 3)))
    out.vertex.normals = tensor(flat_normals(lm.tris) if lm.normals is None
                                else lm.normals.reshape(-1, 3))
    return out


class Open3DScene:
    """The meshes on the GPU and the one that shows, through Open3D's
    `OffscreenRenderer`. `filament_scene.FilamentScene` has the same methods
    and draws the same images in under half the time, but has to be compiled;
    this one always runs."""

    def __init__(self, size: int):
        self._renderer = make_offscreen(size)               # never destroyed
        self._material = rendering.MaterialRecord()
        self._material.shader = "defaultLit"
        self._material.base_color = [CLAY_GREY] * 3 + [1.0]
        self._visible: str | None = None

    def add(self, name: str, lm: LoadedMesh) -> None:
        self._renderer.scene.add_geometry(name, tensor_mesh(lm), self._material)

    def show(self, name: str) -> None:
        """Show this mesh and hide the last. Hidden, never removed: re-showing
        is about ten times cheaper than uploading again."""
        if self._visible not in (None, name):
            self._renderer.scene.show_geometry(self._visible, False)
        self._renderer.scene.show_geometry(name, True)
        self._visible = name

    def turn(self, name: str, R) -> None:
        transform = np.eye(4)
        transform[:3, :3] = R
        self._renderer.scene.set_geometry_transform(name, transform)

    def remove(self, name: str) -> None:
        self._renderer.scene.remove_geometry(name)
        if self._visible == name:
            self._visible = None

    def shoot(self, cams, fars, fov: float) -> list[np.ndarray]:
        images = []
        for (center, eye, up, sun), far in zip(cams, fars):
            self._renderer.setup_camera(fov, center, eye, up, far_clip=far)
            self._renderer.scene.scene.set_sun_light(sun, [1.0, 1.0, 1.0], SUN_INTENSITY)
            images.append(np.asarray(self._renderer.render_to_image()).copy())
        return images


def make_scene(size: int):
    """Our Filament module's scene, or Open3D's when that cannot be had.
    MINI_RENDERER=open3d asks for the second, to compare the two."""
    if os.environ.get("MINI_RENDERER") != "open3d":
        try:
            return filament_scene.FilamentScene(size, CLAY_GREY, SUN_INTENSITY,
                                                FILL_INTENSITY)
        except Exception as e:      # optional, so no failure of it ends the run
            print(f"Drawing with Open3D, about twice as slow: {e}", flush=True)
    return Open3DScene(size)


@dataclass
class ResidentMesh:
    mesh: LoadedMesh               # host-side, never mutated. Holding it is
                                   # what saves the parse on a residency hit,
                                   # and what `nbytes` accounts for
    center: np.ndarray             # of the mesh as loaded; both passes frame on it
    radius: float                  # the pose tiles' orbit
    nbytes: int
    in_flight: bool                # awaiting a pose answer — exempt from eviction
    uploaded: bool = False         # in the scene: from the first pass that shows
                                   # it until `views` consumes it or eviction


class Renderer:
    """Owns the scene and residency (single-writer, invariant 3). Geometry is
    added under a unique name per admitted index and hidden rather than
    destroyed on a switch: re-showing it is about ten times cheaper than
    uploading it again."""

    def __init__(self, cfg: RenderConfig):
        self.cfg = cfg
        self.scene = make_scene(cfg.render_size)            # never destroyed
        self.resident: OrderedDict[str, ResidentMesh] = OrderedDict()

    # --- residency -----------------------------------------------------------

    @staticmethod
    def _name(index: int) -> str:
        return f"m{index}"

    def is_resident(self, index: int) -> bool:
        """True when `views` can run without a `LoadedMesh` — the child loop
        skips `loader.get` on the pose->embed revisit, which is the residency
        win: no re-parse, and no second upload if the pose pass made one."""
        return self._name(index) in self.resident

    def release(self, index: int) -> None:
        """The `Release` control message: drop the mesh to normal LRU
        eligibility. Unknown or already-cleared indices are a no-op — what
        lets the parent send it unconditionally (K1)."""
        rm = self.resident.get(self._name(index))
        if rm is not None:
            rm.in_flight = False

    def _admit(self, lm: LoadedMesh | None, index: int, pin: bool) -> ResidentMesh:
        """Register `index` in the resident LRU (evicting as needed) and set
        its pin, without uploading it (`_show` does). `pin` sets `in_flight`
        (the pose pass); `pin=False` is the consuming clear — the
        `EmbedRenderTask` that uses the mesh is one of `in_flight`'s two
        clears, `release` the other (K1)."""
        name = self._name(index)
        rm = self.resident.get(name)
        if rm is None:
            if lm is None:
                raise ValueError(f"index {index} not resident and no mesh given")
            self._evict_for(lm.nbytes)
            low, high = bounds(lm.tris)
            if not ((high >= low).all() and (high > low).any()):
                raise ValueError("the mesh's bounds are a point or not a number")
            rm = ResidentMesh(
                mesh=lm,
                center=(low + high) * 0.5,
                # The pose path's framing, and only its: fixed 1.4x extent
                # norm, deliberately not the tight fit `views` uses. Pose
                # accuracy was tuned on these pixels and measures insensitive
                # to framing, so there is nothing to buy and a cache to lose.
                radius=float(np.linalg.norm(high - low) * 1.4),
                nbytes=lm.nbytes, in_flight=False)
            self.resident[name] = rm
        rm.in_flight = pin
        self.resident.move_to_end(name)                     # LRU touch (D14)
        return rm

    def _show(self, lm: LoadedMesh | None, index: int, pin: bool):
        """`_admit`, then make the mesh *as loaded* the visible geometry,
        uploading it unless it is in the scene already, and return its framing."""
        rm = self._admit(lm, index, pin)
        name = self._name(index)
        if not rm.uploaded:
            self.scene.add(name, rm.mesh)
            rm.uploaded = True
        self.scene.show(name)
        return rm.center, rm.radius

    def _evict_for(self, incoming: int) -> None:
        """Evict from the LRU front until the budget holds the incoming mesh.
        `in_flight` entries are never evicted, so `budget_bytes` is a soft
        bound — the hard worst case is the admission window x the heaviest
        mesh (D14)."""
        total = sum(rm.nbytes for rm in self.resident.values()) + incoming
        for name in list(self.resident):
            if total <= self.cfg.budget_bytes:
                break
            rm = self.resident[name]
            if rm.in_flight:
                continue
            # Out of the LRU before the scene, or a remove that raises is met
            # again by every later mesh that needs the room.
            del self.resident[name]
            total -= rm.nbytes
            if rm.uploaded:                                 # `views` may have
                self.scene.remove(name)                     # removed it already

    # --- rendering -----------------------------------------------------------

    def _shoot(self, cams) -> list[np.ndarray]:
        """One image per (center, eye, up, sun) of what is visible. Arrays,
        not PIL: arrays are what cross the boundary (data_structures.md)."""
        cams = list(cams)
        return self.scene.shoot(cams, [far_plane(center, eye) for center, eye, _, _ in cams],
                                FOV_DEG)

    def _shoot_rotated(self, R, center, radius, angles) -> list[np.ndarray]:
        """The pose path's shot (`pose_tiles`): `rotated_cams`, then fire. The
        rotation is carried by the cameras, not the geometry — one upload for
        all six candidates — and `views` deliberately does not use it (I11)."""
        return self._shoot(rotated_cams(R, center, radius, angles))

    def pose_tiles(self, lm: LoadedMesh | None, index: int,
                   n_az: int = UP_TILE_AZIMUTHS,
                   candidates: Sequence[int] = range(len(pose.UP_CANDIDATES)),
                   ) -> list[list[np.ndarray]]:
        """[candidate][n_az] tiles — each candidate up (all six by default)
        seen from `n_az` azimuths, one upload total. Pins the mesh resident
        (`in_flight=True`): it is awaiting a pose answer, and the pose->embed
        revisit is the one revisit residency exists for. With no candidates it
        only pins, and `views` makes the upload.

        The azimuths are `view_angles(n_az, [UP_TILE_ELEVATION])`, so a smaller
        n_az is an exact camera subset of a larger one, which is what lets
        eval/tile_count.py sweep the count over one cached grid."""
        if not candidates:
            self._admit(lm, index, pin=True)
            return []
        center, radius = self._show(lm, index, pin=True)
        angles = pose.view_angles(n_az, [UP_TILE_ELEVATION])
        return [self._shoot_rotated(pose.rotation_to_z_up(pose.UP_CANDIDATES[i]),
                                    center, radius, angles)
                for i in candidates]

    def views(self, lm: LoadedMesh | None, index: int, up) -> list[np.ndarray]:
        """The classification views: cfg.views azimuths per elevation, with the
        geometry turned to `up` by its scene transform, never the camera (I11;
        module docstring). `lm` may be None when the mesh is already resident
        (`is_resident`). A mesh the pose pass uploaded is shot from that
        upload; one whose pose came from the cache is uploaded here.

        Consuming the mesh clears `in_flight` (K1) and frees its scene geometry,
        since the pipeline never visits a file again after its views. The host
        mesh stays resident, unturned, so a further visit still works."""
        center, _ = self._show(lm, index, pin=False)
        name = self._name(index)
        rm = self.resident[name]
        R = pose.rotation_to_z_up(up)
        angles = pose.view_angles(self.cfg.views, list(self.cfg.elevations))
        # Tight per-view fit, not one orbit radius: the mesh's own silhouette
        # sets each view's distance, so an elongated model is seen close end-on
        # and far broadside (LEARNINGS 2026-08-29, the renderer pilot).
        cams = tight_view_cams(R, rm.mesh.tris.reshape(-1, 3), center, angles)
        try:
            self.scene.turn(name, R)
            return self._shoot(cams)
        finally:
            rm.uploaded = False      # first: a remove that raises must not be retried
            self.scene.remove(name)

    # --- saving (the child owns writing renders — data_structures Q2) --------

    def save_renders(self, file: Path, images: list[np.ndarray]) -> None:
        """Write the debug renders under a render_key() prefix into
        cfg.save_renders_dir (already the per-config directory — the parent
        derives it, the child never reads args). Never fails the run — like
        today's save_renders, these exist for a human to look at, not for the
        classifier — but the caller must still send its ack only after this
        returns (K6)."""
        rdir = self.cfg.save_renders_dir
        if rdir is None:
            return
        key = render_key(file, self.cfg.collection_root)
        ext, opts = RENDER_FORMATS[self.cfg.render_format]
        try:
            rdir.mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(images):
                Image.fromarray(im).save(rdir / f"{key}_view{i}{ext}", **opts)
        except OSError as e:
            print(f"  could not save renders for {key}: {e}")
