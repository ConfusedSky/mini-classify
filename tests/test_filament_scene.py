"""src/filament_scene.py: finding the module, and refusing one that does not
belong to the installed Open3D. The pixels are the gpu test's, and the eval
harnesses'."""
import subprocess
import sys
from pathlib import Path

import pytest

from src import filament_scene as fs

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    """A stand-in for the installed Open3D, with an empty build directory."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "open3d"
    (root / "resources").mkdir(parents=True)
    for f in (*fs.RUNTIME, *(f"resources/{n}" for n in fs.RESOURCES)):
        (root / f).write_bytes(f.encode())
    monkeypatch.setattr(fs, "open3d_dir", lambda: root)
    return root


def test_an_unbuilt_module_is_unavailable_and_says_how_to_build(wheel):
    with pytest.raises(fs.Unavailable, match="build_filament.py"):
        fs.load()


def test_a_file_that_is_no_library_is_unavailable(wheel):
    path = fs.library_path(wheel)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a library")
    with pytest.raises(fs.Unavailable, match="does not load"):
        fs.load()


@pytest.mark.parametrize("name", [*fs.RUNTIME, *(f"resources/{n}" for n in fs.RESOURCES)])
def test_a_build_belongs_to_one_wheel(wheel, name):
    before = fs.library_path(wheel)
    (wheel / name).write_bytes(b"another version's")
    assert fs.library_path(wheel) != before


def test_a_build_belongs_to_one_source(wheel, tmp_path, monkeypatch):
    before = fs.library_path(wheel)
    edited = tmp_path / "scene.cpp"
    edited.write_bytes(fs.SOURCE.read_bytes() + b"\n")
    monkeypatch.setattr(fs, "SOURCE", edited)
    assert fs.library_path(wheel) != before


def test_another_open3d_is_unavailable(monkeypatch):
    monkeypatch.setattr(fs.importlib.metadata, "version", lambda name: "0.20.0")
    with pytest.raises(fs.Unavailable, match="0.20.0 is installed"):
        fs.open3d_dir()


@pytest.mark.gpu
def test_the_module_draws_what_open3d_draws():
    """Both scenes, each on its own engine in one process, over the pipeline's
    two passes. A subprocess, because it has to leave without teardown."""
    try:
        fs.load()
    except fs.Unavailable as e:
        pytest.skip(str(e))
    code = """
import os, sys
from pathlib import Path
import numpy as np
from src import loader
from src.filament_scene import FilamentScene
from src.messages import RenderConfig
from src.renderer import Open3DScene, Renderer
cfg = RenderConfig(render_size=256, views=8, elevations=(20.0,), save_renders_dir=None,
                   render_format='png', budget_bytes=1 << 29, collection_root=Path('/'))
arms, alive = [], []
for name, kind in (('open3d', Open3DScene), ('', FilamentScene)):
    os.environ['MINI_RENDERER'] = name
    r = Renderer(cfg)
    alive.append(r)                 # collecting Open3D's takes EGL down with it
    assert isinstance(r.scene, kind)
    shots = []
    for i, f in enumerate(sorted(Path('test-stls').glob('*.stl'))):
        shots += [t for row in r.pose_tiles(loader.get(f), i) for t in row]
        shots += r.views(None, i, (0.0, 1.0, 0.0))
    arms.append(np.array(shots))
off = np.abs(arms[0].astype(int) - arms[1])
print(arms[0].shape, arms[0].min(), off.max(), (off > 2).mean())
ok = arms[0].min() < 100 and (off > 2).mean() < 1e-3
sys.stdout.flush()
os._exit(0 if ok else 1)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
