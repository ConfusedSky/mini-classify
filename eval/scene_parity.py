"""Does the render child still see the same mesh, fail on the same files and
stay the same size, now that it holds triangles and may draw them through our
own Filament module?

  python eval/scene_parity.py geometry DIR     scores, normals and bounds of
        every STL under DIR against an Open3D mesh of it (CPU)
  python eval/scene_parity.py broken CHECKOUT  broken, ASCII and odd STLs
        through CHECKOUT's child and through this one, with both scenes
  python eval/scene_parity.py cost DIR [--rounds N]  stage times and memory of
        one child over every STL under DIR, on the scene MINI_RENDERER picks

The pixels' own check is `render_drift.py`, run once per scene.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def stls(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() == ".stl")


# --- geometry ----------------------------------------------------------------

def open3d_mesh(file):
    """The mesh `loader.get` used to return: Open3D's own reader for what
    `read_binary_stl` refuses, a soup of its vertices for the rest."""
    import open3d as o3d
    from src import loader
    tris = loader.read_binary_stl(file)
    if tris is None:
        mesh = o3d.io.read_triangle_mesh(str(file))
    else:
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(tris.reshape(-1, 3).astype(np.float64)),
            o3d.utility.Vector3iVector(np.arange(3 * len(tris), dtype=np.int32).reshape(-1, 3)))
    mesh.compute_vertex_normals()
    return mesh


def open3d_scores(mesh):
    """`pose.up_axis_scores` as it was on that mesh."""
    import open3d as o3d
    from src import pose
    o3d.utility.random.seed(pose.SAMPLE_SEED)
    pcd = mesh.sample_points_uniformly(4000, use_triangle_normal=True)
    pts, normals = np.asarray(pcd.points), np.asarray(pcd.normals)
    out = []
    for up in pose.UP_CANDIDATES:
        h = pts @ up
        extent = h.max() - h.min()
        out.append(0.0 if extent <= 0 else float(np.mean(
            (h < h.min() + 0.02 * extent) & (normals @ up < -0.9))))
    return np.array(out)


def geometry(args):
    from src import loader, pose
    from src.renderer import bounds, flat_normals
    files, off, soups = stls(args.dir), {}, 0
    for f in files:
        mesh, lm = open3d_mesh(f), loader.get(f)
        corners = np.asarray(mesh.triangles).ravel()
        normals = flat_normals(lm.tris) if lm.normals is None else lm.normals
        points = lm.tris.reshape(-1, 3)
        box = mesh.get_axis_aligned_bounding_box()
        soups += lm.normals is None
        for what, same in (
                ("scores", np.array_equal(pose.up_axis_scores(lm.tris), open3d_scores(mesh))),
                ("corners", np.array_equal(points, np.asarray(mesh.vertices)[corners])),
                ("normals", np.array_equal(normals.reshape(-1, 3), np.asarray(
                    mesh.vertex_normals).astype(np.float32)[corners])),
                ("bounds", np.array_equal(bounds(lm.tris),
                                          (box.min_bound, box.max_bound)))):
            if not same:
                off.setdefault(what, []).append(f)
    print(f"{len(files)} files, {soups} of them read by read_binary_stl")
    for what in ("scores", "corners", "normals", "bounds"):
        print(f"  {what:8s} identical on {len(files) - len(off.get(what, []))}/{len(files)}",
              *off.get(what, [])[:5], sep="\n    " if what in off else "")


# --- broken input ------------------------------------------------------------

def binary(tris, count=None, header=b"made by scene_parity"):
    tris = np.asarray(tris, "<f4").reshape(-1, 3, 3)
    records = np.zeros(len(tris), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    records["v"] = tris
    return (header.ljust(80, b"\0") + struct.pack("<I", len(tris) if count is None else count)
            + records.tobytes())


def ascii_stl(tris):
    return ("solid s\n" + "".join(
        "facet normal 0 0 0\nouter loop\n"
        + "".join("vertex {} {} {}\n".format(*v) for v in tri)
        + "endloop\nendfacet\n" for tri in np.asarray(tris).tolist()) + "endsolid s\n").encode()


def broken_files(root):
    from src import loader
    building = loader.read_binary_stl(REPO / "test-stls/blocky_building.stl")
    flat = building.copy()
    flat[:, :, 2] = 0
    one = building.copy()
    one[len(one) // 2, 1] = np.nan
    first = building.copy()
    first[0, 0, 0] = np.nan
    whole = building.copy()
    whole[0, 0] = np.nan
    axis = building.copy()
    axis[..., 0] = np.nan
    far = building.copy()
    far[-1, 2, 0] = np.inf
    files = {
        "good": binary(building),
        "ascii": ascii_stl(building),
        "ascii-one-triangle": ascii_stl(building[:1]),
        "header-too-high": binary(building, count=10 ** 6),
        "header-too-low": binary(building, count=3),
        "header-zero": binary(building, count=0),
        "header-lies-and-nan": binary(one, count=3),
        "header-lies-and-huge": binary(building * 1e12, count=3),
        "cut-at-a-record": binary(building)[:84 + 50 * 40],
        "cut-inside-a-record": binary(building)[:-13],
        "empty": b"",
        "no-triangles": binary(np.zeros((0, 3, 3))),
        "junk": b"x" * 300,
        "ascii-no-facets": b"solid s\nendsolid s\n",
        "nan-corner": binary(one),
        "nan-first": binary(first),
        "nan-first-point": binary(whole),
        "nan-axis": binary(axis),
        "infinite-corner": binary(far),
        "all-nan": binary(np.full((4, 3, 3), np.nan)),
        "one-triangle": binary(building[:1]),
        "one-point": binary(np.full((4, 3, 3), 3.0)),
        "one-line": binary([[(0, 0, 0), (1, 1, 1), (2, 2, 2)]] * 4),
        "flat": binary(flat),
        "tiny": binary(building * 1e-4),
        "vast": binary(building * 1e6),
        "beyond-float-squares": binary(building * 1e25),
        "far-from-origin": binary(building + 1e5),
    }
    for name, data in files.items():
        (root / f"{name}.stl").write_bytes(data)
    return list(files)


def one_file(file, out):
    """The child's two tasks over one file, as `run_child` answers them."""
    sys.path.insert(0, os.getcwd())
    from src import pose, render_child
    from src.messages import EmbedRenderTask, PoseRenderTask, RenderConfig
    renderer = render_child.Renderer(RenderConfig(
        render_size=256, views=8, elevations=(20.0,), save_renders_dir=None,
        render_format="png", budget_bytes=1 << 29, collection_root=Path("/")))
    result = {}
    up = pose.Pose(up=(0.0, 1.0, 0.0), confidence=1.0, source="geometry", v=4)
    for name, task in (("pose", PoseRenderTask(Path(file), 0)),
                       ("views", EmbedRenderTask(Path(file), 0, up, needs_embed=True))):
        try:
            answer = render_child._handle(task, renderer)
        except Exception as e:
            result[f"{name}-error"] = str(e)
            continue
        if name == "pose":
            result["scores"] = answer.geo_scores
            result["tiles"] = np.array(answer.tiles)
        else:
            result["views"] = np.array(answer.views)
    np.savez(out, **result)
    sys.stdout.flush()
    os._exit(0)


def broken(args):
    arms = {"before": (args.checkout, ""), "open3d": (REPO, "open3d"), "module": (REPO, "")}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in broken_files(tmp):
            got = {}
            for arm, (checkout, scene) in arms.items():
                out = tmp / f"{name}-{arm}.npz"
                try:
                    rc = subprocess.run(
                        [sys.executable, __file__, "one-file", str(tmp / f"{name}.stl"), str(out)],
                        cwd=checkout, env={**os.environ, "MINI_RENDERER": scene},
                        capture_output=True, timeout=60).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
                got[arm] = dict(np.load(out)) if out.exists() else {"died": rc}
            print(f"{name:22s}", *(f"{arm}: {versus(got['before'], got[arm])}"
                                   for arm in ("open3d", "module")), sep="  ", flush=True)


def versus(a, b):
    if a.keys() != b.keys():
        return f"DIFFERS {summary(a)} -> {summary(b)}"
    notes = []
    for k in a:
        if k in ("tiles", "views"):
            off = np.abs(a[k].astype(int) - b[k])
            blank = " blank" if a[k].min() > 250 else ""
            notes.append(f"{k} max {off.max()}/255 over-2 {(off > 2).mean():.2%}{blank}")
        elif not np.array_equal(a[k], b[k], equal_nan=k == "scores"):
            notes.append(f"{k} DIFFERS {a[k]} -> {b[k]}")
        else:
            notes.append(f"{k} same" + ("" if k == "scores" else f" {a[k]}"))
    return ", ".join(notes)


def summary(result):
    return {k: (str(v) if v.ndim == 0 else v.shape) if hasattr(v, "ndim") else v
            for k, v in result.items()}


# --- cost --------------------------------------------------------------------

def memory():
    """(resident, GPU) MB of this process. The iGPU's buffers are host memory
    the kernel counts apart, once per open file on the device."""
    rss = int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1])
    gpu = {}
    for fd in Path("/proc/self/fdinfo").iterdir():
        try:
            info = dict(l.split(":", 1) for l in fd.read_text().splitlines() if ":" in l)
        except OSError:
            continue
        if info.get("drm-driver", "").strip() == "amdgpu":
            gpu[info["drm-client-id"]] = sum(
                int(info.get(f"drm-memory-{pool}", "0").split()[0]) for pool in ("gtt", "vram"))
    return rss / 1024, sum(gpu.values()) / 1024


def cost(args):
    sys.path.insert(0, os.getcwd())
    from src import instrument, pose, render_child
    from src.messages import EmbedRenderTask, PoseRenderTask, RenderConfig
    print(f"src from {Path(pose.__file__).parent}")
    instrument.enable("unused", sample=False)
    renderer = render_child.Renderer(RenderConfig(
        render_size=512, views=8, elevations=(20.0,), save_renders_dir=None,
        render_format="png", budget_bytes=512 << 20, collection_root=Path("/")))
    print(type(getattr(renderer, "scene", renderer)).__name__)
    files, index, before = stls(args.dir), 0, {}
    for f in files:
        f.read_bytes()                          # from the page cache, every time
    for round_ in range(args.rounds):
        # The same models in another order: growth would show at equal work.
        order = np.random.default_rng(round_).permutation(len(files))
        track, start = [], time.perf_counter()
        for i in order:
            tiles = render_child._handle(PoseRenderTask(files[i], index), renderer)
            up = pose.UP_CANDIDATES[int(np.argmax(tiles.geo_scores))]
            render_child._handle(EmbedRenderTask(files[i], index, pose.Pose(
                up=tuple(up), confidence=1.0, source="geometry", v=4), needs_embed=True), renderer)
            index += 1
            track.append(memory())
        seconds = time.perf_counter() - start
        track = np.array(track)
        total = {stage: s for _, stage, s, _ in instrument.stage_totals()}
        spent = {k: 1000 * (v - before.get(k, 0)) / len(files) for k, v in total.items()}
        before = total
        print(f"round {round_}: {len(files)} models, {1000 * seconds / len(files):.0f} ms/model  "
              + "  ".join(f"{k} {v:.0f}" for k, v in spent.items() if v >= 0.5))
        for what, column in zip(("RSS", "GPU"), track.T):
            tenth = max(1, len(files) // 10)
            print(f"  {what} MB: mean of each tenth",
                  *(f"{column[j:j + tenth].mean():.0f}" for j in range(0, len(files), tenth)),
                  f" max {column.max():.0f}  end {column[-1]:.0f}", flush=True)
    sys.stdout.flush()
    os._exit(0)                     # never tear the renderer down (CLAUDE.md)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("geometry").add_argument("dir")
    sub.add_parser("broken").add_argument("checkout")
    c = sub.add_parser("cost")
    c.add_argument("dir")
    c.add_argument("--rounds", type=int, default=1)
    one = sub.add_parser("one-file")
    one.add_argument("file")
    one.add_argument("out")
    args = p.parse_args()
    if args.cmd == "one-file":
        one_file(args.file, args.out)
    if args.cmd != "cost":
        sys.path.insert(0, str(REPO))
    {"geometry": geometry, "broken": broken, "cost": cost}[args.cmd](args)


if __name__ == "__main__":
    main()
