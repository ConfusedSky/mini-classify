"""The TensorRT view engine: when it is used, when it is not, and what it says.

GPU-free except the last test, which needs the optional packages
(`trt_engine.PACKAGES`) and skips without them.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

import src.embedder
from src import trt_engine
from src.embedder import VisionTower, ViewTower
from src.identity import VIEW_RECIPES

TOWER = "org/tower-384"


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A GPU, a TensorRT version and a cache directory, all changeable."""
    trt = types.SimpleNamespace(__version__="11.5")
    gpu = types.SimpleNamespace(name="RTX 4060")
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: gpu.name)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return types.SimpleNamespace(trt=trt, gpu=gpu)


@pytest.fixture
def builds(monkeypatch):
    """Stand in for the build and the load; the engine is its plan's path."""
    built = []

    def build(path, load_model):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"plan")
        built.append(path)

    monkeypatch.setattr(trt_engine, "_build", build)
    monkeypatch.setattr(trt_engine, "Engine", lambda path: path)
    return built


def _engine():
    return trt_engine.engine_for(TOWER, "abc", None)


def test_an_engine_is_built_once_per_gpu_and_tensorrt_version(machine, builds):
    first = _engine()
    assert _engine() == first
    assert len(builds) == 1

    machine.trt.__version__ = "11.6"
    second = _engine()
    machine.gpu.name = "RTX 5090"
    third = _engine()
    trt_engine.engine_for(TOWER, "new weights", None)
    assert len(set(builds)) == 4
    assert [first, second, third] == builds[:3]


@pytest.mark.parametrize("setting", ["BUILD", "MAX_BATCH", "TUNED_BATCH"])
def test_a_setting_that_shapes_the_engine_is_in_its_name(machine, monkeypatch, setting):
    before = trt_engine.plan_path(TOWER, "abc")
    monkeypatch.setattr(trt_engine, setting, 99)
    assert trt_engine.plan_path(TOWER, "abc") != before


def test_without_tensorrt_it_says_how_to_install_it(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tensorrt", None)      # import raises
    assert _engine() is None
    said = capsys.readouterr().out
    assert said.count("\n") == 1
    assert trt_engine.INSTALL in said


@pytest.mark.parametrize("step", ["_build", "Engine"])
def test_a_failure_is_one_message_and_no_engine(machine, builds, monkeypatch,
                                                capsys, step):
    def fail(*a):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(trt_engine, step, fail)
    assert _engine() is None
    said = capsys.readouterr().out
    assert said.count("\n") == 1
    assert "view tower: torch" in said and "out of memory" in said


def test_a_missing_exporter_fails_before_the_tower_loads(machine, monkeypatch,
                                                         capsys):
    """onnx is the package someone installing by hand forgets."""
    monkeypatch.setitem(sys.modules, "onnx", None)
    loads = []
    assert trt_engine.engine_for(TOWER, "abc", lambda: loads.append(1)) is None
    assert not loads
    assert "onnx" in capsys.readouterr().out


class FakeTower:
    """What `_build` needs of a loaded tower."""
    config = types.SimpleNamespace(image_size=4)
    device, dtype = torch.device("cpu"), torch.float32

    def __call__(self, pixel_values):
        return types.SimpleNamespace(pooler_output=pixel_values.flatten(1))


@pytest.fixture
def toolchain(machine, monkeypatch):
    """`_build` for real, with the export, the compile and the load faked."""
    monkeypatch.setitem(sys.modules, "onnx", types.ModuleType("onnx"))
    monkeypatch.setattr(trt_engine, "_export", lambda *a: None)
    monkeypatch.setattr(trt_engine, "_compile", lambda *a: b"plan")
    monkeypatch.setattr(trt_engine, "Engine", lambda path: lambda x: x.flatten(1))


def test_a_new_engine_replaces_the_towers_old_ones_and_no_others(machine, toolchain):
    other = trt_engine.plan_path("org/tower-384-b", "abc")
    old = trt_engine.plan_path(TOWER, "abc")
    for path in (old, other):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"plan")
    machine.trt.__version__ = "11.6"
    trt_engine.engine_for(TOWER, "abc", FakeTower)
    new = trt_engine.plan_path(TOWER, "abc")
    assert set(new.parent.iterdir()) == {new, other}


def test_a_kept_engine_that_will_not_load_says_what_to_delete(machine, builds,
                                                              monkeypatch, capsys):
    path = _engine()
    capsys.readouterr()

    def torn(path):
        raise RuntimeError("bad magic")

    monkeypatch.setattr(trt_engine, "Engine", torn)
    assert _engine() is None
    said = capsys.readouterr().out
    assert str(path) in said and "delete that file" in said


@pytest.mark.parametrize("wrong", [lambda x: x * float("nan"), lambda x: x.flip(0)],
                         ids=["overflow", "rows mixed up"])
def test_an_engine_that_disagrees_with_torch_is_not_kept(machine, toolchain,
                                                         monkeypatch, capsys, wrong):
    """An fp16 overflow is NaN, and would be cached as every view's vector."""
    monkeypatch.setattr(trt_engine, "Engine",
                        lambda path: lambda x: wrong(x.flatten(1)))
    assert trt_engine.engine_for(TOWER, "abc", FakeTower) is None
    assert "does not match torch" in capsys.readouterr().out
    assert list(trt_engine.plan_path(TOWER, "abc").parent.iterdir()) == []


# --- the tower that uses it --------------------------------------------------

@pytest.fixture
def tower(monkeypatch, tmp_path):
    """`ViewTower("space+toy")` with the GPU, the engine and the weights faked.
    Returns a maker and the list of torch loads."""
    from safetensors.torch import save_file
    save_file({"m": torch.zeros(3), "s": torch.ones(3),
               "W": torch.zeros(3, 3).half(), "b": torch.zeros(3)},
              tmp_path / "toy.safetensors", metadata={"tower": TOWER, "space": "space",
                                                     "render_size": "512"})
    monkeypatch.setattr(src.embedder, "WEIGHTS", tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda name, local_files_only:
                                         types.SimpleNamespace(_commit_hash="abc"))))
    loads = []

    def load(self, checkpoint):
        loads.append(checkpoint)
        self.device = "cpu"
        return FakeTower()

    monkeypatch.setattr(VisionTower, "_load", load)
    monkeypatch.setattr(torch, "compile", lambda m: m)

    class Cuda(str):
        """A device that is a GPU to `ViewTower` and the CPU to torch."""
        def startswith(self, prefix):
            return prefix == "cuda"

    return lambda **kw: ViewTower("space+toy", Cuda("cpu"), **kw), loads


def _engine_like(forward):
    forward.size = 4
    return forward


@pytest.mark.parametrize("compiled", [False, True])
def test_the_engine_stands_in_for_the_torch_tower(tower, monkeypatch, compiled):
    """Under --compile too: that is how the real caches are built."""
    make, loads = tower
    asked = []

    def engine_for(checkpoint, commit, load_model):
        asked.append((checkpoint, commit))
        return _engine_like(lambda pixels: pixels.mean((2, 3)))

    monkeypatch.setattr(trt_engine, "engine_for", engine_for)
    view = np.broadcast_to(np.uint8([255, 0, 0]), (8, 8, 3))
    got = make(compile_forward=compiled)([view, view])
    assert asked == [(TOWER, "abc")]
    assert not loads                            # its weights stay off the GPU
    want = torch.tensor([1., -1., -1.]) / 3 ** .5
    assert torch.allclose(got.float(), want.expand(2, 3), atol=1e-3)


@pytest.mark.parametrize("compiled", [False, True])
def test_torch_runs_when_there_is_no_engine(tower, monkeypatch, compiled):
    make, loads = tower
    compiles = []
    monkeypatch.setattr(torch, "compile", lambda m: compiles.append(m) or m)
    monkeypatch.setattr(trt_engine, "engine_for", lambda *a: None)
    make(compile_forward=compiled)
    assert loads == [TOWER]
    assert len(compiles) == compiled


# --- the real thing ----------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the 4060")
@torch.no_grad()
def test_the_engine_matches_torch_with_two_forwards_in_flight():
    pytest.importorskip("tensorrt")
    pytest.importorskip("onnx")
    (space, (recipe, *_)), = VIEW_RECIPES.items()
    engine = ViewTower(f"{space}+{recipe}", "cuda").forward
    assert isinstance(engine, trt_engine.Engine)
    eager = VisionTower("google/siglip2-so400m-patch16-384", "cuda").forward

    # What `_build` checks with must tell rows apart, or it checks nothing.
    checked = trt_engine._blobs(trt_engine.TUNED_BATCH, engine.size).half().cuda()
    unit = torch.nn.functional.normalize(eager(checked).float(), dim=-1)
    alike = (unit @ unit.T).fill_diagonal_(-1).max()
    assert alike < trt_engine.MIN_COSINE

    pixels = trt_engine._blobs(40, engine.size).half().cuda()
    first, second = pixels[:20], pixels[20:]    # 20 also crosses MAX_BATCH
    alone = []
    for x in (first, second):
        alone.append(engine(x))
        torch.cuda.synchronize()
        cosine = torch.cosine_similarity(alone[-1].float(), eager(x).float())
        assert cosine.min() > trt_engine.MIN_COSINE

    # On the GPU already, so nothing waits in between, and each input is freed
    # with its forward still queued. The fill takes over that memory.
    a = engine(first.clone())
    done = torch.cuda.Event()
    done.record()
    b = engine(second.clone())
    assert not done.query()         # the second launch did not wait for the first
    torch.full_like(first, 9)
    assert torch.equal(a, alone[0]) and torch.equal(b, alone[1])
