"""Build the optional Filament module that draws the render child's images in
under half of Open3D's time (src/filament_scene.py). Without it, or after an
Open3D upgrade, everything still runs through Open3D.

  .venv/bin/python build_filament.py

Needs g++, the EGL, OpenGL and X11 libraries, and once a 20 MB download: the
Filament 1.9.19 that Open3D 0.19 is built from, by the URL and checksum in
Open3D's own filament_download.cmake.
Everything lands in ~/.cache/mini-classify/filament, shared by every checkout.
Run it again after changing src/filament_scene.cpp.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from src import filament_scene

SDK_URL = ("https://github.com/isl-org/open3d_downloads/releases/download/"
           "filament/filament-v1.9.19-linux-20.04.tgz")
SDK_SHA256 = "c756fd76f5c6a40ca554f8c3cca424354a2a22ea6fce3c8ea893d4c4aa39514c"
LIBRARIES = ("filament", "backend", "bluegl", "bluevk", "filabridge", "filaflat",
             "utils", "geometry", "smol-v", "vkshaders", "image", "ibl")


def sdk(cache: Path) -> Path:
    """The unpacked Filament libraries and headers, downloaded once."""
    root = cache / f"sdk-{SDK_SHA256[:16]}"
    if root.exists():
        return root
    print(f"downloading {SDK_URL}")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "sdk.tgz"
        with urllib.request.urlopen(SDK_URL) as src, open(archive, "wb") as dst:
            shutil.copyfileobj(src, dst)
        found = hashlib.sha256(archive.read_bytes()).hexdigest()
        if found != SDK_SHA256:
            sys.exit(f"the download's checksum is {found}, not {SDK_SHA256}")
        unpacked = Path(tmp) / "sdk"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        os.replace(unpacked / "filament", root)
    return root


def main():
    try:
        wheel = filament_scene.open3d_dir()
    except filament_scene.Unavailable as e:
        sys.exit(str(e))
    compiler = shutil.which("g++")
    if not compiler:
        sys.exit("g++ is not installed")
    out = filament_scene.library_path(wheel)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = sdk(out.parent)
    building = out.with_suffix(f".{os.getpid()}")
    subprocess.run(
        [compiler, *filament_scene.COMPILE, f"-I{root / 'include'}",
         str(filament_scene.SOURCE), "-o", str(building), f"-L{root / 'lib'}",
         "-Wl,--exclude-libs,ALL", "-Wl,--no-undefined", "-Wl,--start-group",
         *(f"-l{name}" for name in LIBRARIES), "-Wl,--end-group",
         *(str(wheel / name) for name in reversed(filament_scene.RUNTIME)),
         "-lEGL", "-lGL", "-lX11", "-ldl", "-lpthread"], check=True)
    os.replace(building, out)
    print(f"built {out}")


if __name__ == "__main__":
    main()
