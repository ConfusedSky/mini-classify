"""A vision tower as a TensorRT fp16 engine, for `embedder.ViewTower`.

Optional. `engine_for` answers None, after one line saying why, whenever there
is no engine to be had, and the caller then runs the same checkpoint in torch.

An engine only runs on the kind of GPU and the TensorRT version it was built
with, so it is built here on first use and kept in the user's cache directory
rather than under `--cache-dir`: it belongs to the machine, not to a
collection. An engine file is executable code; never load one from elsewhere.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
import warnings
from pathlib import Path

import torch

PACKAGES = "tensorrt-cu12 onnx"
INSTALL = f"uv pip install --python .venv/bin/python {PACKAGES}"

# Part of an engine's file name: bump when `_export` or `_build` changes what
# it produces, so that engines already built are replaced.
BUILD = 1
MAX_BATCH = 16      # longer view lists run in pieces
TUNED_BATCH = 8     # the batch kernels are timed at; production's view count

# What the builder may allocate to time a kernel. Its default is the whole
# card, which already holds the text and pose tower.
WORKSPACE = 1 << 30

# Below this the build is wrong, not merely rounded differently.
MIN_COSINE = 0.995


def engine_for(checkpoint, commit, load_model):
    """The `Engine` for one checkpoint, or None to run it in torch.

    `commit` names the weights. `load_model` is called only to build, and
    returns the torch module on the GPU."""
    try:
        import tensorrt  # noqa: F401 - the optional dependency itself
    except ImportError:
        print(f"view tower: torch, TensorRT is not installed. It embeds "
              f"views faster for 6.3 GB of disk: {INSTALL}")
        return None
    path = plan_path(checkpoint, commit)
    try:
        if not path.exists():
            _build(path, load_model)
        engine = Engine(path)
    except Exception as e:
        stale = "; delete that file to rebuild it" if path.exists() else ""
        print(f"view tower: torch, no TensorRT engine at {path} "
              f"({type(e).__name__}: {e}){stale}")
        return None
    print(f"view tower: TensorRT engine {path}")
    return engine


def plan_path(checkpoint, commit) -> Path:
    import tensorrt as trt

    made_of = (BUILD, commit, trt.__version__, torch.cuda.get_device_name(),
               TUNED_BATCH, MAX_BATCH)
    digest = hashlib.sha1("|".join(map(str, made_of)).encode()).hexdigest()[:12]
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (root / "mini-classify" / "tensorrt"
            / f"{checkpoint.replace('/', '--')}@{digest}.plan")


class Engine:
    """Called like the torch forward: fp16 pixels in, pooled output out, both on
    the GPU, returning once the work is queued."""

    def __init__(self, path):
        import tensorrt as trt

        self._log = _log(trt)           # has to outlive the runtime
        self._runtime = trt.Runtime(self._log)
        self._engine = self._runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self._context = self._engine and self._engine.create_execution_context()
        if not self._context:
            raise RuntimeError(self._log.why("the engine did not load"))
        self.size = self._engine.get_tensor_shape("pixels")[-1]
        self._dim = self._engine.get_tensor_shape("pooled")[-1]
        # On torch's default stream TensorRT blocks the caller to synchronise.
        self._stream = torch.cuda.Stream()

    def __call__(self, pixels):
        return torch.cat([self._run(p) for p in pixels.split(MAX_BATCH)])

    def _run(self, pixels):
        pixels = pixels.contiguous()
        out = torch.empty((len(pixels), self._dim), dtype=torch.float16,
                          device=pixels.device)
        caller = torch.cuda.current_stream()
        self._stream.wait_stream(caller)
        self._context.set_input_shape("pixels", tuple(pixels.shape))
        self._context.set_tensor_address("pixels", pixels.data_ptr())
        self._context.set_tensor_address("pooled", out.data_ptr())
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError(self._log.why("the engine did not run"))
        # Everything the caller queues from here waits for the engine. That
        # includes whatever torch puts in `pixels`' memory once it is freed.
        caller.wait_stream(self._stream)
        return out


def _log(trt):
    class Log(trt.ILogger):
        """Keeps TensorRT's errors for the one message a failure prints."""

        def __init__(self):
            super().__init__()
            self.errors = []

        def log(self, severity, message):
            if severity <= trt.ILogger.Severity.ERROR:
                self.errors.append(message.strip())

        def why(self, otherwise):
            return self.errors[0] if self.errors else otherwise

    return Log()


@torch.no_grad()
def _build(path, load_model):
    import onnx  # noqa: F401 - torch's exporter needs it; fail before the load

    print("view tower: building its TensorRT engine, half a minute, once per "
          "GPU and TensorRT version ...", flush=True)
    start = time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        model = load_model()
        size = model.config.image_size
        images = _blobs(TUNED_BATCH, size).to(model.device, model.dtype)
        want = model(pixel_values=images).pooler_output.float()
        _export(model, images, f"{tmp}/tower.onnx")
        del model
        torch.cuda.empty_cache()        # TensorRT allocates outside torch's pool

        plan = Path(tmp) / "plan"
        with plan.open("wb") as f:
            f.write(_compile(f"{tmp}/tower.onnx", size))
            f.flush()
            os.fsync(f.fileno())    # a torn file would never be rebuilt
        engine = Engine(plan)
        cosine = torch.cosine_similarity(engine(images).float(), want).min().item()
        if not cosine >= MIN_COSINE:    # NaN fails too
            raise RuntimeError(f"its output does not match torch's: cosine {cosine:.4f}")
        os.replace(plan, path)
    for old in path.parent.glob(f"{path.name.partition('@')[0]}@*.plan"):
        if old != path:
            old.unlink(missing_ok=True)     # another run may be building too
    print(f"view tower: built in {time.monotonic() - start:.0f} s, "
          f"{path.stat().st_size / 1e6:.0f} MB, cosine to torch {cosine:.4f}")


def _blobs(n, size):
    """`n` smooth random images in [-1, 1]. Noise would not do: the tower sees
    every noise image as nearly the same one, so mixed-up rows would pass."""
    coarse = torch.rand((n, 3, 6, 6), generator=torch.Generator().manual_seed(0))
    return torch.nn.functional.interpolate(
        coarse * 2 - 1, (size, size), mode="bicubic").clamp(-1, 1)


class _Pooled(torch.nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def forward(self, pixels):
        return self.tower(pixel_values=pixels).pooler_output


class _Fp32Norm(torch.nn.LayerNorm):
    """torch's own fp16 LayerNorm accumulates in fp32, and this states that in
    the graph. It does not change how close the engine is to torch; the engine
    is slightly faster with it."""

    def forward(self, x):
        return torch.nn.functional.layer_norm(
            x.float(), self.normalized_shape, self.weight.float(),
            self.bias.float(), self.eps).to(x.dtype)


def _export(tower, pixels, path):
    for m in tower.modules():
        if type(m) is torch.nn.LayerNorm:
            m.__class__ = _Fp32Norm
    assert any(isinstance(m, _Fp32Norm) for m in tower.modules())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # tracer notes, on every first run
        # dynamo=False: the newer exporter needs onnxscript as well.
        torch.onnx.export(_Pooled(tower).eval(), (pixels[:2],), path,
                          opset_version=19, dynamo=False,
                          input_names=["pixels"], output_names=["pooled"],
                          dynamic_axes={"pixels": {0: "n"}, "pooled": {0: "n"}})


def _compile(onnx_path, size):
    import tensorrt as trt

    log = _log(trt)
    builder = trt.Builder(log)
    network = builder.create_network()
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError(log.why("the exported tower did not parse"))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE)
    profile = builder.create_optimization_profile()
    profile.set_shape("pixels", *((n, 3, size, size)
                                  for n in (1, TUNED_BATCH, MAX_BATCH)))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(log.why("the engine did not build"))
    return plan
