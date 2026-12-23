"""`renderer.Open3DScene`'s interface over our own Filament module
(`filament_scene.cpp`), when it has been built for the Open3D that is installed.

The module is optional. `FilamentScene` raises `Unavailable` when there is no
module to load, and `renderer.make_scene` draws through Open3D instead.

What ties a build to a wheel is its file name. The module links the wheel's
libc++ and loads its compiled material, whose format has to match the Filament
version exactly, so the name is a digest of those files, this module's source
and the way it is compiled. Change any of them and `library_path` names a file
that does not exist yet.
"""
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path

import numpy as np

# The Open3D whose Filament (1.9.19) and view settings the source copies.
OPEN3D_VERSION = "0.19.0"
SOURCE = Path(__file__).with_suffix(".cpp")
COMPILE = ("-std=c++17", "-O3", "-fopenmp", "-fPIC", "-shared",
           "-fvisibility=hidden", "-w")
# Loaded before the module, which then finds them by name.
RUNTIME = ("libc++abi.so.1", "libc++.so.1")
NEAR = 0.1                                           # Open3D's `CalcNearPlane`
RESOURCES = ("defaultLit.filamat", "unlitBackground.filamat", "default_ibl.ktx")


class Unavailable(Exception):
    """No module to draw with. The message says why and what to do."""


def open3d_dir() -> Path:
    """The installed wheel. Raises `Unavailable` for any version but the one
    the source was written against."""
    version = importlib.metadata.version("open3d")
    if version != OPEN3D_VERSION:
        raise Unavailable(f"the Filament module is written for Open3D "
                          f"{OPEN3D_VERSION}, and {version} is installed")
    return Path(importlib.util.find_spec("open3d").origin).parent


def build_dir() -> Path:
    """Outside the checkout, so that worktrees share one build."""
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "mini-classify" / "filament"


def library_path(wheel: Path) -> Path:
    digest = hashlib.sha256(" ".join(COMPILE).encode())
    for f in (SOURCE, *(wheel / n for n in RUNTIME),
              *(wheel / "resources" / n for n in RESOURCES)):
        digest.update(f.read_bytes())
    return build_dir() / f"scene-{digest.hexdigest()[:16]}.so"


def load():
    """(the module, the wheel's resource directory)."""
    wheel = open3d_dir()
    path = library_path(wheel)
    if not path.exists():
        raise Unavailable("the Filament module is not built for this checkout "
                          "and Open3D (python build_filament.py)")
    try:
        for name in RUNTIME:
            ctypes.CDLL(str(wheel / name))
        lib = ctypes.CDLL(str(path))
    except OSError as e:
        raise Unavailable(f"the Filament module does not load: {e}") from e
    ptr, u32, f32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float
    for name, result, args in (
            ("fs_error", ctypes.c_char_p, []),
            ("fs_open", ptr, [ctypes.c_char_p, u32, f32, f32, f32]),
            ("fs_add", ptr, [ptr, ptr, ptr, u32]),
            ("fs_remove", ctypes.c_bool, [ptr, ptr]),
            ("fs_shoot", ctypes.c_bool, [ptr, ptr, ptr, ctypes.c_double,
                                         ctypes.c_double, ptr, u32, ptr])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib, wheel / "resources"


class FilamentScene:
    """Its own Filament engine, with one grey material, one sun and any number
    of uploaded meshes, of which each `shoot` draws one.

    Kept for the process lifetime like the `OffscreenRenderer`, and it owns no
    destructor that could say otherwise: the engine is never torn down, and the
    child leaves through `os._exit`."""

    def __init__(self, size: int, grey: float, sun: float, fill: float):
        self._lib, resources = load()
        self._size = size
        self._rig = self._lib.fs_open(str(resources).encode(), size, grey, sun, fill)
        if not self._rig:
            raise Unavailable(f"the Filament module did not start: {self._error()}")
        self._meshes = {}                            # name -> the module's handle
        self._turns = {}                             # name -> 3x3
        self._shown = None

    def _error(self) -> str:
        return self._lib.fs_error().decode(errors="replace")

    def add(self, name: str, lm) -> None:
        corners = np.ascontiguousarray(lm.tris, np.float32)
        normals = None if lm.normals is None else np.ascontiguousarray(lm.normals, np.float32)
        mesh = self._lib.fs_add(self._rig, corners.ctypes.data,
                                None if normals is None else normals.ctypes.data,
                                len(corners))
        if not mesh:
            raise RuntimeError(self._error())
        self._meshes[name] = mesh
        self._turns[name] = np.eye(3)

    def show(self, name: str) -> None:
        self._shown = name

    def turn(self, name: str, R) -> None:
        self._turns[name] = np.array(R, np.float64, order="C")

    def remove(self, name: str) -> None:
        del self._turns[name]
        if self._shown == name:
            self._shown = None
        if not self._lib.fs_remove(self._rig, self._meshes.pop(name)):
            raise RuntimeError(self._error())

    def shoot(self, cams, fars, fov: float) -> list[np.ndarray]:
        shots = np.array([[*np.concatenate(cam), far] for cam, far in zip(cams, fars)],
                         np.float64)
        images = np.empty((len(shots), self._size, self._size, 3), np.uint8)
        if not self._lib.fs_shoot(self._rig, self._meshes[self._shown],
                                  self._turns[self._shown].ctypes.data, fov, NEAR,
                                  shots.ctypes.data, len(shots), images.ctypes.data):
            raise RuntimeError(self._error())
        return list(images)
