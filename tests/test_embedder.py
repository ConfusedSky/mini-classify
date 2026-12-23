"""Embedder tests, two tiers (docs/actor-refactor/interfaces.md §Embedder).

Tier (a): GPU-free contract tests — the transformers stack is faked through
sys.modules, so __init__ runs for real (text embeds, prompt banks) against a
deterministic toy model. These pin the return shapes/dtypes, the
normalisation, the read-only text_embeds, and the batch behaviour of the two
entry points.

Tier (b): one @pytest.mark.gpu test that loads real SigLIP on the 4060 and
pins the **eval rig** against the Embedder — `eval/rig.py`'s `embedder()` and
`embed()`, which is what every harness in `eval/` now calls, against
`embed_tiles`/`embed_views`, which is what the pipeline calls. Same instance,
same inputs: bitwise equality plus dtype and norm equality, and
byte-compatibility of the .npy cache write.

That assertion is the one `eval/README.md` has always claimed and could not
prove. It used to point at `classify_stls.embed_images` instead — a second
arrangement of the same forward, kept in the CLI for the harnesses. The
harnesses stopped needing it (2026-08-18), so the parity that matters is no
longer CLI-vs-Embedder but harness-vs-Embedder.

The text half no longer crosses to the CLI either: `embed_raw`/`embed_texts`
moved into `src/embedder.py` as free functions and the Embedder's methods
delegate to them, so what those assertions now pin is the *binding* — that
`__init__` really ran the shared forward with this instance's model,
processor and device.
"""
from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import src.embedder
from src import pose
from src.embedder import (DEFAULT_MODEL, JOIN_RESERVE, PROMPT_TEMPLATES,
                          Embedder, Preprocessor, count_tokens, load_siglip,
                          query_budget, text_seam)
from src.messages import Embedded, EmbedTilesRequest, EmbedViews, TileEmbeds
from src.pose import Pose

DIM = 6  # the fake model's embedding width


class _WordTokenizer:
    """A tokenizer's one behaviour `count_tokens` uses: ids for a string, with
    the trailing EOS every real one appends."""
    def __call__(self, text):
        return {"input_ids": text.split() + ["</s>"]}


# --- tier (a): the faked stack ----------------------------------------------

class FakeBatch(dict):
    """Mimics transformers' BatchFeature: a dict with .to(device)."""
    def to(self, device):
        return self


class FakeProcessor:
    def __init__(self):
        self.image_calls: list[int] = []   # images per call, in call order
        self.tokenizer = _WordTokenizer()

    def __call__(self, images=None, text=None, padding=None, truncation=None,
                 return_tensors="pt"):
        self.truncation = truncation
        if images is not None:
            self.image_calls.append(len(images))
            px = torch.stack([
                torch.as_tensor(np.asarray(im), dtype=torch.float32).mean(dim=(0, 1))
                for im in images])                       # (n, 3) channel means
            return FakeBatch(pixel_values=px)
        seeds = torch.tensor([float(sum(t.encode()) % 997) for t in text])
        return FakeBatch(input_ids=seeds)


class FakeModel:
    """Deterministic per-input features, fp16 like the real fp16 load."""
    # the width `query_budget` reads, in the place a real config keeps it
    config = types.SimpleNamespace(
        text_config=types.SimpleNamespace(max_position_embeddings=64))
    dtype = torch.float16

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_text_features(self, input_ids=None, **kw):
        base = torch.arange(1, DIM + 1, dtype=torch.float32)
        return ((input_ids[:, None] + 1.0) * base).to(torch.float16)

    def get_image_features(self, pixel_values=None, **kw):
        feat = torch.cat([pixel_values + 1.0, (pixel_values + 1.0) * 0.5], dim=1)
        return feat.to(torch.float16)                    # (n, 6)


@pytest.fixture
def fake(monkeypatch):
    """An Embedder built over the fake stack, on cpu."""
    proc = FakeProcessor()
    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda name, torch_dtype=None, local_files_only=False: FakeModel())
    mod.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda name, local_files_only=False: proc)
    monkeypatch.setitem(sys.modules, "transformers", mod)
    emb = Embedder(["dragon", "terrain"], device="cpu")
    return emb, proc


def _tiles(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 8, 8, 3), dtype=np.uint8)


def _land(launched):
    launched.wait()
    return launched.message


def _pose():
    return Pose(up=(0.0, 0.0, 1.0), confidence=0.9, source="geometry",
                v=pose.POSE_CACHE_VERSION)


def test_embed_tiles_contract(fake):
    emb, _ = fake
    req = EmbedTilesRequest(file=Path("m.stl"), index=7, tiles=_tiles(4))
    out = _land(emb.embed_tiles(req))
    assert isinstance(out, TileEmbeds)
    assert (out.file, out.index) == (req.file, req.index)
    assert isinstance(out.embeds, torch.Tensor)
    assert out.embeds.shape == (4, DIM)
    assert out.embeds.dtype == torch.float32             # whatever the model's
    norms = out.embeds.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=5e-3)  # row-normalised


def test_embed_tiles_at_px_resizes_and_skips_the_processor(fake):
    emb, proc = fake
    seen = []
    emb._eager_image_features = lambda pixel_values, **kw: (
        seen.append((pixel_values, kw)) or pixel_values.flatten(1)[:, :DIM])
    tiles = _tiles(3)
    proc.image_calls.clear()
    out = _land(emb.embed_tiles(EmbedTilesRequest(Path("m.stl"), 7, tiles, px=4)))
    ((x, kw),) = seen
    # PIL's bilinear filters before it shrinks, as the processor's does. Random
    # tiles, so a swapped axis or an unfiltered resize cannot come out the same.
    small = np.stack([np.asarray(Image.fromarray(t).resize((4, 4), Image.BILINEAR))
                      for t in tiles])
    want = torch.from_numpy(small / 127.5 - 1).permute(0, 3, 1, 2).float()
    assert torch.allclose(x.float(), want, atol=0.02)         # [-1, 1], CHW
    assert kw == {"interpolate_pos_encoding": True}
    assert out.embeds.shape == (3, DIM) and not proc.image_calls
    assert torch.allclose(out.embeds.float().norm(dim=-1), torch.ones(3), atol=5e-3)


def test_embed_views_contract(fake):
    emb, _ = fake
    p = _pose()
    m = EmbedViews(file=Path("m.stl"), index=3, pose=p, views=list(_tiles(3, seed=1)))
    out = _land(emb.embed_views(m))
    assert isinstance(out, Embedded)
    assert (out.file, out.index) == (m.file, m.index)
    assert out.pose is p                                 # rides through untouched
    assert isinstance(out.embeds, torch.Tensor)
    assert out.embeds.shape == (3, DIM)
    assert out.embeds.dtype == torch.float32
    norms = out.embeds.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=5e-3)


def test_order_preserved(fake):
    emb, _ = fake
    tiles = _tiles(3, seed=2)
    fwd = _land(emb.embed_tiles(EmbedTilesRequest(Path("a"), 0, tiles))).embeds
    rev = _land(emb.embed_tiles(
        EmbedTilesRequest(Path("a"), 0, tiles[::-1].copy()))).embeds
    assert torch.equal(fwd.flip(0), rev)
    assert not torch.equal(fwd[0], fwd[1])               # distinct inputs, distinct rows


def test_text_embeds_read_only(fake):
    emb, _ = fake
    with pytest.raises(AttributeError):
        emb.text_embeds = torch.zeros(1)


def test_text_embeds_shape_and_norm(fake):
    emb, _ = fake
    assert isinstance(emb.text_embeds, torch.Tensor)
    assert emb.text_embeds.shape == (2, DIM)             # one row per category
    assert emb.text_embeds.dtype == torch.float32
    norms = emb.text_embeds.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=5e-3)


def test_query_budget_subtracts_the_worst_template_from_the_towers_width(fake):
    """The number `/query` refuses against and `/status` publishes.

    It is derived, not written down: the tower's own width minus the room the
    templates take, so a checkpoint with different positions or a fourth
    template reports its own budget instead of drifting from a constant here.
    The `+ 1` is the EOS an empty template counts and a bare text pays anyway —
    without it every query loses a token to arithmetic."""
    emb, proc = fake
    tok = _WordTokenizer()
    proc.tokenizer = tok
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            text_config=types.SimpleNamespace(max_position_embeddings=64)))
    worst = max(count_tokens(proc, t.format("")) for t in PROMPT_TEMPLATES)
    assert query_budget(model, proc) == 64 - worst + 1 - JOIN_RESERVE


def test_the_budget_bounds_the_templated_text_it_is_computed_for(fake):
    """What the subtraction is *for*: a text at the budget must still fit after
    the templates wrap it. Checked against every template rather than the one
    the max came from — the point is that no template can overflow the tower
    for a text this module said was small enough."""
    _, proc = fake
    proc.tokenizer = _WordTokenizer()
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            text_config=types.SimpleNamespace(max_position_embeddings=64)))
    budget = query_budget(model, proc)
    text = " ".join(["orc"] * (budget - 1))              # budget tokens, +EOS
    assert count_tokens(proc, text) == budget
    for t in PROMPT_TEMPLATES:
        assert count_tokens(proc, t.format(text)) <= 64


def test_the_text_pass_clips_to_the_towers_64_positions(fake):
    """Issue #5. `padding="max_length"` pads *to* the tower's 64 positions but
    does not clip past them, so a longer text arrived as a 122-token batch and
    `SiglipTextModel` raised. Every text forward in the project goes through
    here, so the flag belongs here and not at the one caller that noticed: the
    API's 422 bounds what a *query* may say, while this is what stops the model
    from being handed a sequence it has no positions for."""
    emb, proc = fake
    emb._embed_raw(["a dragon " * 200])
    assert proc.truncation is True


def test_prompt_banks_numpy(fake):
    emb, _ = fake
    for bank, prompts in [(emb.up_T, pose.UPRIGHT_PROMPTS),
                          (emb.down_T, pose.TOPPLED_PROMPTS),
                          (emb.front_T, pose.FRONT_PROMPTS),
                          (emb.back_T, pose.BACK_PROMPTS)]:
        assert isinstance(bank, np.ndarray)              # plain numpy, off the GPU
        assert bank.dtype == np.float32                  # .float().cpu().numpy()
        assert bank.shape == (len(prompts), DIM)
        assert np.allclose(np.linalg.norm(bank, axis=-1), 1.0, atol=5e-3)


@pytest.mark.parametrize("cached, expected", [
    (True, [("processor", True), ("model", True)]),
    # Uncached, the offline attempt dies on the processor — which loads first,
    # so the model is only ever built once, and never on the GPU twice.
    (False, [("processor", True), ("processor", False), ("model", False)]),
])
def test_load_siglip_tries_the_local_cache_first(monkeypatch, cached, expected):
    """Both halves load out of the local cache with no hub round-trip; an
    uncached model still downloads, which is what the retry buys over a bare
    local_files_only. Asserting the processor too: it is half the round-trip,
    and dropping its flag is a silent regression the model call cannot catch."""
    proc = FakeProcessor()
    seen = []

    def offline_raises(what, name, local_files_only):
        seen.append((what, local_files_only))
        if local_files_only and not cached:
            raise OSError(f"{name} is not in the local cache")

    def model_from_pretrained(name, torch_dtype=None, local_files_only=False):
        offline_raises("model", name, local_files_only)
        return FakeModel()

    def proc_from_pretrained(name, local_files_only=False):
        offline_raises("processor", name, local_files_only)
        return proc

    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(from_pretrained=model_from_pretrained)
    mod.AutoProcessor = types.SimpleNamespace(from_pretrained=proc_from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", mod)

    model, processor = load_siglip(DEFAULT_MODEL, "cpu")
    assert seen == expected          # all-True = the network was never touched
    assert isinstance(model, FakeModel) and processor is proc


def test_an_oserror_moving_the_model_is_not_a_cache_miss(monkeypatch):
    """The retry answers "the snapshot is not on disk", and only that. An
    `OSError` out of the device transfer is a different fault entirely, and
    retrying it re-enters the loader online — hiding the real cause behind a
    download, or behind a second failure on a machine with no network."""
    seen = []

    class Immovable(FakeModel):
        def to(self, device):
            raise OSError("device transfer failed")

    def model_from_pretrained(name, torch_dtype=None, local_files_only=False):
        seen.append(local_files_only)
        return Immovable()

    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(from_pretrained=model_from_pretrained)
    mod.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda name, local_files_only=False: FakeProcessor())
    monkeypatch.setitem(sys.modules, "transformers", mod)

    with pytest.raises(OSError, match="device transfer failed"):
        load_siglip(DEFAULT_MODEL, "cpu")
    assert seen == [True]            # loaded once, offline, and never re-tried


@pytest.mark.parametrize("device, expected", [
    ("cpu", torch.float32), ("cuda", torch.float16), ("cuda:0", torch.float16),
])
def test_load_siglip_picks_the_dtype_by_device(monkeypatch, device, expected):
    """fp16 is the 4060's dtype; on a CPU it runs 3.7x slower and peaks at
    7.7 GB converting the fp32 checkpoint (LEARNINGS, "fp16 on a CPU"). An
    explicit dtype still wins, which is how the harness reproduces both."""
    seen = []

    def model_from_pretrained(name, torch_dtype=None, local_files_only=False):
        seen.append(torch_dtype)
        return FakeModel()

    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(from_pretrained=model_from_pretrained)
    mod.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda name, local_files_only=False: FakeProcessor())
    monkeypatch.setitem(sys.modules, "transformers", mod)

    load_siglip(DEFAULT_MODEL, device)
    load_siglip(DEFAULT_MODEL, device, torch_dtype=torch.bfloat16)
    assert seen == [expected, torch.bfloat16]


def test_views_batching_matches_whole_and_tiles_ignore_it(monkeypatch):
    proc = FakeProcessor()
    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda name, torch_dtype=None, local_files_only=False: FakeModel())
    mod.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda name, local_files_only=False: proc)
    monkeypatch.setitem(sys.modules, "transformers", mod)
    emb = Embedder(["dragon"], device="cpu", embed_batch=2)

    views = list(_tiles(5, seed=3))
    m = EmbedViews(Path("m.stl"), 0, _pose(), views)
    proc.image_calls.clear()
    batched = _land(emb.embed_views(m)).embeds
    assert proc.image_calls == [2, 2, 1]                 # --embed-batch honoured

    emb.embed_batch = 0
    proc.image_calls.clear()
    whole = _land(emb.embed_views(m)).embeds
    assert proc.image_calls == [5]                       # 0 = whole list at once
    assert torch.equal(batched, whole)                   # split changes nothing

    # the tile path never batches, matching today's score_upright closure
    proc.image_calls.clear()
    emb.embed_batch = 2
    emb.embed_tiles(EmbedTilesRequest(Path("m.stl"), 0, _tiles(5, seed=4)))
    assert proc.image_calls == [5]


# --- the preprocessing table ------------------------------------------------

class FakeImageProcessor:
    """Native 16 px. `px_of(images)` stands in for the per-pixel maths."""
    def __init__(self, px_of=lambda chw: chw / 127.5 - 1, extra=()):
        self.image_processor = types.SimpleNamespace(size={"height": 16, "width": 16})
        self.px_of, self.extra, self.calls = px_of, extra, 0

    def __call__(self, images, return_tensors="pt"):
        self.calls += 1
        chw = torch.stack([torch.as_tensor(np.asarray(im)).permute(2, 0, 1)
                           for im in images]).float().contiguous()
        return FakeBatch(pixel_values=self.px_of(chw), **dict.fromkeys(self.extra))


def _native(n, seed=0, px=16):
    return list(np.random.default_rng(seed).integers(
        0, 256, size=(n, px, px, 3), dtype=np.uint8))


def test_images_the_table_does_not_cover_go_through_the_processor():
    proc = FakeImageProcessor()
    pre = Preprocessor(proc, "cpu")
    good = _native(2)
    want = proc(good)["pixel_values"]
    proc.calls = 0
    got = pre(good)["pixel_values"]
    assert proc.calls == 0                               # the table's own path
    assert torch.equal(got, want)
    assert got.dtype == want.dtype and got.stride() == want.stride()
    for bad in (_native(2, px=8),                        # needs the resize
                [im.astype(np.float32) for im in good],  # not a byte
                [im[..., :1] for im in good]):           # not RGB
        proc.calls = 0
        got = pre(bad)["pixel_values"]
        assert proc.calls == 1
        assert torch.equal(got, proc(bad)["pixel_values"])
    # one stray image takes its whole batch with it
    assert pre.upload([good[0], good[1].astype(np.float32)]) is None


@pytest.mark.parametrize("proc", [
    # per-channel means, as CLIP's processor has
    FakeImageProcessor(lambda chw: chw - torch.tensor([1., 2., 3.])[:, None, None]),
    # by row: an unshuffled probe's rows differ by a constant, which hides this
    FakeImageProcessor(lambda chw: chw.roll(1, dims=-2)),
    FakeImageProcessor(lambda chw: chw[..., 1:, 1:]),
    FakeImageProcessor(extra=["pixel_attention_mask"]),
    FakeProcessor(),                                     # states no size
    types.SimpleNamespace(image_processor=types.SimpleNamespace(size=None)),
], ids=["channel", "neighbour", "crop", "extra-output", "no-size", "naflex"])
def test_a_processor_that_is_not_one_function_of_a_byte_gets_no_table(proc):
    pre = Preprocessor(proc, "cpu")
    assert pre.table is None and pre.upload(_native(1)) is None


@pytest.mark.parametrize("name", [DEFAULT_MODEL, "google/siglip2-so400m-patch16-512"])
def test_the_table_is_the_real_processors_output_exactly(name):
    """Values, dtype and strides: given all three, the forward behind it cannot
    tell which path ran. The strides are the part that looks optional."""
    from PIL import Image
    from transformers import AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name}'s processor is not in the local HF cache")
    pre = Preprocessor(proc, "cpu")
    px = proc.image_processor.size["height"]
    images = _native(3, seed=5, px=px)
    want = proc(images=images, return_tensors="pt")["pixel_values"]
    for batch in (images, [Image.fromarray(im) for im in images]):
        assert pre.upload(batch) is not None             # not the fallback
        got = pre(batch)["pixel_values"]
        assert got.dtype == want.dtype and got.stride() == want.stride()
        assert torch.equal(got, want)


# --- tier (b): real SigLIP on the 4060 --------------------------------------

def test_the_real_tokenizers_budget_and_what_it_promises():
    """The number itself, and the promise behind it, for the real tokenizer.

    54: the tower's 64 positions, less the 9 the longest template costs around
    a text, less `JOIN_RESERVE`. `patch14-384` and the `patch16-512` that built
    embed-cache512 agree — they differ in the image tower, not the text one.
    A change here is a change to a published contract (`/status`'s
    `text_budget`, surface.md).

    The promise is the second half: a text *at* the budget still fits the tower
    after every template wraps it, the leading-space case included. That case
    is why the reserve exists — `" nü …"` re-segments at the join and wraps a
    token wider than it measures alone, so an unreserved budget let a 65-token
    prompt into a 64-position tower and the clip silently ate the template's
    last word.

    Needs the model's processor and config in the local HF cache and nothing
    else — no weights, no GPU — so it skips rather than downloads."""
    from transformers import AutoConfig, AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(DEFAULT_MODEL, local_files_only=True)
        cfg = AutoConfig.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    except OSError:
        pytest.skip("the model is not in the local HF cache")
    positions = cfg.text_config.max_position_embeddings
    assert positions == 64
    assert query_budget(types.SimpleNamespace(config=cfg), proc) == 54


def test_a_text_at_the_budget_still_fits_after_the_templates_wrap_it():
    """The promise the budget makes, against the real tokenizer and the
    derived number rather than the pinned one.

    The leading-space prefixes are the point: `" nü …"` re-segments at the join
    — the template's own whitespace piece absorbs the space and splits the word
    behind it — so it wraps a token wider than it measures alone. Without
    `JOIN_RESERVE` this builds a 65-token prompt for a 64-position tower, and
    the clip that keeps it from raising eats the template's last word instead.
    """
    from transformers import AutoConfig, AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(DEFAULT_MODEL, local_files_only=True)
        cfg = AutoConfig.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    except OSError:
        pytest.skip("the model is not in the local HF cache")
    positions = cfg.text_config.max_position_embeddings
    budget = query_budget(types.SimpleNamespace(config=cfg), proc)

    def at_budget(prefix):
        """`prefix` padded with words until one more would break the budget."""
        text = prefix
        while count_tokens(proc, text + " orc") <= budget:
            text += " orc"
        return text

    for prefix in ["orc", " nü", " y", "龍", "🐉"]:
        text = at_budget(prefix)
        assert count_tokens(proc, text) <= budget
        for t in PROMPT_TEMPLATES:
            assert count_tokens(proc, t.format(text)) <= positions


def test_the_seam_never_lets_two_threads_into_the_tokenizer(fake, monkeypatch):
    """The lock `text_seam` exists for.

    A fast tokenizer reconfigures its Rust backend on every call, so two
    threads inside it raise `RuntimeError: Already borrowed` — and the API
    calls the counter outside its GPU lock, in Starlette's threadpool, while
    the forward runs. Four counting threads against two embedding threads on
    the real tokenizer produced 117,725 of those in 8 seconds (2026-09-08);
    unhandled, each is the 500 issue #5 exists to remove.

    The fake tokenizer cannot raise that, so what is asserted is the property
    that prevents it: no two threads in the shared processor at once. The sleep
    is what makes an unlocked seam fail this rather than pass it by luck."""
    emb, proc = fake
    seen = {"in": 0, "overlap": 0}

    def watch(fn):
        def wrapped(*a, **kw):
            seen["in"] += 1
            seen["overlap"] += seen["in"] > 1
            time.sleep(0.002)
            try:
                return fn(*a, **kw)
            finally:
                seen["in"] -= 1
        return wrapped

    monkeypatch.setattr(FakeProcessor, "__call__", watch(FakeProcessor.__call__))
    proc.tokenizer = watch(proc.tokenizer)
    embed, tokens, budget = text_seam(emb.model, proc, "cpu")
    assert budget == 64 - max(count_tokens(proc, t.format(""))
                              for t in PROMPT_TEMPLATES) + 1 - JOIN_RESERVE

    stop = time.monotonic() + 0.4

    def hammer(fn):
        while time.monotonic() < stop:
            fn()

    threads = ([threading.Thread(target=hammer, args=(lambda: tokens("a dragon"),))
                for _ in range(4)]
               + [threading.Thread(target=hammer, args=(lambda: embed(["a dragon"], True),))
                  for _ in range(2)])
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen["overlap"] == 0


def test_the_clip_is_the_tokenizers_and_not_just_a_flag():
    """`truncation=True` is asserted against the fake above; this is the real
    tokenizer actually clipping, which is the behaviour issue #5 turns on. 402
    tokens without it — and that is what reached the tower and raised."""
    from transformers import AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    except OSError:
        pytest.skip("the model's processor is not in the local HF cache")
    long = "dragon knight " * 200
    clipped = proc(text=[long], padding="max_length", truncation=True,
                   return_tensors="pt")["input_ids"]
    loose = proc(text=[long], padding="max_length", return_tensors="pt")["input_ids"]
    assert clipped.shape[1] == 64 < loose.shape[1]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the 4060")
def test_gpu_parity_of_the_eval_rig_with_the_embedder():
    """eval/rig.py's embedding path vs the Embedder's message-shaped ones."""
    from PIL import Image
    from src.embedder import embed_raw, embed_texts

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    import rig

    categories = ["dragon", "terrain"]
    emb = rig.embedder(categories=categories)            # real load, cuda
    assert isinstance(emb, Embedder)
    assert emb.device == "cuda"
    # One copy since the dedup pass: every templated query in the project goes
    # through src.embedder, so the old cross-copy assertion would now ask
    # classify_stls for a name it no longer defines (F-1).
    assert PROMPT_TEMPLATES is src.embedder.PROMPT_TEMPLATES

    # -- text binding: category embeddings and the numpy prompt banks came off
    #    the shared free functions, with this instance's model/processor/device
    old_text = embed_texts(emb.model, emb.processor, categories, emb.device)
    assert old_text.dtype == torch.float16
    old_text = old_text.float().cpu()
    text_diff = (emb.text_embeds - old_text).abs().max().item()
    print(f"\ntext_embeds max|diff| = {text_diff:.3e}")
    assert torch.equal(emb.text_embeds, old_text)

    # All four banks, not just up_T (D-R1-3): each is handed to a different
    # consumer — up/down to the Poser's ensemble, front/back to Done's
    # front_view — so a drift in any one of them moves cached results.
    for name, prompts in (("up_T", pose.UPRIGHT_PROMPTS),
                          ("down_T", pose.TOPPLED_PROMPTS),
                          ("front_T", pose.FRONT_PROMPTS),
                          ("back_T", pose.BACK_PROMPTS)):
        old_bank = embed_raw(emb.model, emb.processor, prompts,
                             emb.device).float().cpu().numpy()
        new_bank = getattr(emb, name)
        assert new_bank.dtype == old_bank.dtype == np.float32, name
        assert np.array_equal(new_bank, old_bank), name

    # -- image parity: the harnesses' call against the pipeline's two
    rng = np.random.default_rng(42)
    arrays = [rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
              for _ in range(3)]
    # what every harness in eval/ runs: float32 numpy off the same forward
    rig_embeds = rig.embed(emb, arrays)
    assert isinstance(rig_embeds, np.ndarray)
    assert rig_embeds.dtype == np.float32                # .float().cpu().numpy()

    # two forwards in flight, landed oldest first as the driver does: each
    # reads its own result, not the one launched behind it
    tiles = emb.embed_tiles(EmbedTilesRequest(Path("m.stl"), 0, np.stack(arrays)))
    views = emb.embed_views(EmbedViews(Path("m.stl"), 0, _pose(), arrays[::-1]))
    out, viewed = _land(tiles), _land(views)
    assert out.embeds.dtype == torch.float32
    assert out.embeds.is_pinned()    # else the copy ran at launch and the
                                     # launch waited for the forward
    tile_diff = np.abs(rig_embeds - out.embeds.numpy()).max()
    print(f"rig.embed vs embed_tiles max|diff| = {tile_diff:.3e}")
    assert np.array_equal(rig_embeds, out.embeds.numpy())
    print(f"row norms: {out.embeds.norm(dim=-1).numpy()}")

    # -- views path + the .npy cache write stays byte-compatible with what a
    #    harness reads back, which is what makes a harness number comparable to
    #    a cached one
    assert np.array_equal(viewed.embeds.numpy(), rig.embed(emb, arrays[::-1]))

    # -- harnesses hand PIL Images (they read cached tiles off disk) where the
    #    child sends arrays: the processor converts both to the same pixels, so
    #    this pins the crossing that every disk-cached tile set depends on
    pils = [Image.fromarray(a) for a in arrays]
    pil_embeds = rig.embed(emb, pils)
    pil_diff = np.abs(pil_embeds - rig_embeds).max()
    print(f"PIL-input vs array-input max|diff| = {pil_diff:.3e}")
    assert np.allclose(pil_embeds, rig_embeds, rtol=0, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the 4060")
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
def test_gpu_the_table_moves_no_embedding(compiled):
    """The cache's numbers, not the pixels': byte-identical through the forward
    on both of the regimes a cache can be keyed under."""
    emb = Embedder(["dragon"], compile_image_forward=compiled)
    images = _native(8, seed=6, px=emb.preprocess.shape[0])
    calls, processor = [], emb.processor
    emb.preprocess.processor = lambda **kw: calls.append(1) or processor(**kw)
    looked_up = emb.embed_images(images)
    assert not calls
    emb.preprocess.table = None                          # the processor's path
    assert torch.equal(emb.embed_images(images), looked_up)
    assert len(calls) == 1


# --- view recipes ------------------------------------------------------------

SPACE = "google/siglip2-so400m-patch16-512"


@pytest.fixture
def recipe(monkeypatch, tmp_path):
    """An Embedder on `SPACE+toy`: a tower that pools to each image's channel
    means, twice over, and a head that only shifts. Returns it, the processor
    the plain model preprocesses with, and the names each load asked for."""
    from safetensors.torch import save_file
    save_file({"m": torch.zeros(DIM), "s": torch.ones(DIM),
               "W": torch.zeros(DIM, DIM).half(), "b": torch.arange(DIM).float()},
              tmp_path / "toy.safetensors",
              metadata={"tower": "tower/384", "space": SPACE,
                        "render_size": "512"})
    monkeypatch.setattr(src.embedder, "WEIGHTS", tmp_path)
    proc, asked = FakeProcessor(), []

    class Tower:
        config = types.SimpleNamespace(image_size=4)
        to = eval = lambda self, *a: self

        def __call__(self, pixel_values):
            assert pixel_values.shape[-2:] == (4, 4)     # resized to the tower's
            means = pixel_values.mean((2, 3))
            return types.SimpleNamespace(pooler_output=torch.cat([means, means], 1))

    def model(name, torch_dtype=None, local_files_only=False):
        asked.append(name)
        return FakeModel()

    def tower(name, dtype=None, local_files_only=False):
        asked.append(name)
        return Tower()

    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(from_pretrained=model)
    mod.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda name, local_files_only=False: proc)
    mod.SiglipVisionModel = types.SimpleNamespace(from_pretrained=tower)
    monkeypatch.setitem(sys.modules, "transformers", mod)
    return Embedder(["dragon"], f"{SPACE}+toy", device="cpu"), proc, asked


def test_a_recipe_embeds_the_views_and_nothing_else(recipe):
    """Text and pose tiles stay on the checkpoint named before the "+": the
    pose gate's threshold was measured on its scores."""
    emb, proc, asked = recipe
    assert asked == [SPACE, "tower/384"]
    tiles = _tiles(3)
    emb.embed_tiles(EmbedTilesRequest(Path("m.stl"), 0, tiles))
    assert proc.image_calls == [3]
    # Flat colours, so the resize cannot move a channel mean.
    colours = np.random.default_rng(0).integers(0, 256, (3, 1, 1, 3), np.uint8)
    views = list(np.broadcast_to(colours, (3, 8, 8, 3)))
    got = _land(emb.embed_views(EmbedViews(Path("m.stl"), 0, _pose(), views))).embeds
    assert proc.image_calls == [3]                       # not through the model

    p = torch.from_numpy(colours[:, 0, 0]).float() / 127.5 - 1
    l2 = torch.nn.functional.normalize
    want = l2(l2(torch.cat([p, p], 1), dim=-1) + torch.arange(DIM), dim=-1)
    assert torch.allclose(got, want, atol=1e-5)          # order, scaling, head

    emb.embed_batch = 2
    again = _land(emb.embed_views(EmbedViews(Path("m.stl"), 0, _pose(), views))).embeds
    assert torch.allclose(again, got)


def test_every_image_upload_is_the_pinned_one(recipe, monkeypatch):
    """`driver.AHEAD` is worth nothing if one path copies from pageable memory:
    that copy waits for the forward in progress."""
    emb, _, _ = recipe
    sent, to_device = [], src.embedder.to_device
    monkeypatch.setattr(src.embedder, "to_device",
                        lambda t, device: sent.append(tuple(t.shape)) or to_device(t, device))
    native = Preprocessor(FakeImageProcessor(), "cpu")
    native(_native(2))                                   # the table
    native(_native(2, px=8))                             # the processor
    emb.view_tower(list(_tiles(4)))
    emb._eager_image_features = \
        lambda pixel_values, interpolate_pos_encoding: pixel_values.mean((2, 3))
    emb.embed_tiles(EmbedTilesRequest(Path("m.stl"), 0, _tiles(3), px=4))
    assert sent == [(2, 16, 16, 3), (2, 3, 8, 8), (4, 8, 8, 3), (3, 8, 8, 3)]


def test_a_query_tool_loads_only_the_text_space(recipe):
    """The REPL and the server hand `load_siglip` whatever run-params.json
    names, recipe included."""
    _, _, asked = recipe
    asked.clear()
    load_siglip(f"{SPACE}+toy", "cpu")
    assert asked == [SPACE]


@pytest.mark.parametrize("name, why", [
    (f"{SPACE}+nope", "no view recipe 'nope'"),
    (f"{DEFAULT_MODEL}+toy", "maps into"),
])
def test_a_recipe_that_cannot_answer_is_refused(recipe, name, why):
    """A head fitted into one space is noise in another, with no error of its
    own: the shapes match."""
    with pytest.raises(ValueError, match=why):
        Embedder(["dragon"], name, device="cpu")


def test_a_recipe_refuses_a_render_size_it_was_not_fitted_at(recipe):
    """At startup, where nothing has been written yet."""
    Embedder(["dragon"], f"{SPACE}+toy", device="cpu", render_size=512)
    with pytest.raises(ValueError, match="fitted at --render-size 512, not 384"):
        Embedder(["dragon"], f"{SPACE}+toy", device="cpu", render_size=384)


# --- skipping blank patches --------------------------------------------------

@pytest.fixture
def sparse(monkeypatch):
    """`make(blanks, floor, order)`: a VisionTower on a tiny random SigLIP, 8 x 8
    patches of 4 px, so the forward under test is transformers' own."""
    from transformers import SiglipVisionConfig, SiglipVisionModel
    torch.manual_seed(0)
    model = SiglipVisionModel(SiglipVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, image_size=32, patch_size=4))
    monkeypatch.setattr(SiglipVisionModel, "from_pretrained",
                        lambda *a, **k: model)

    def make(blanks=None, floor=0, order=None):
        if blanks is None:
            return src.embedder.VisionTower("tiny", "cpu")
        order = torch.arange(64) if order is None else order
        return src.embedder.VisionTower("tiny", "cpu", order=order, blanks=blanks,
                                        floor=floor)
    return make


def _on_backdrop(*boxes, size=32, level=235):
    """Dithered backdrop with one textured (top, left, height, width) box each."""
    rng = np.random.default_rng(0)
    out = []
    for top, left, h, w in boxes:
        x = np.repeat(level + rng.integers(-1, 2, (size, size, 1)), 3, 2).astype(np.uint8)
        x[top:top + h, left:left + w] = rng.integers(0, 200, (h, w, 3))
        out.append(x)
    return out


VIEWS = ((4, 4, 24, 24), (8, 8, 4, 4), (8, 12, 8, 4), (4, 4, 20, 8), (12, 12, 1, 1))


def _kept(tower, images, batch=0):
    """The patches each image's encoder pass got, by image."""
    where, kept = tower.tokens(images)[0], {}
    real = tower.model.encoder.forward

    def spy(inputs_embeds, **k):
        for x in inputs_embeds:
            hits = (x[:, None, None] == where).all(-1).nonzero()
            i = int(hits[:, 1].mode().values)
            kept[i] = set(hits[hits[:, 1] == i][:, 2].tolist())
            assert len(kept[i]) == len(x)
        return real(inputs_embeds=inputs_embeds, **k)
    tower.model.encoder.forward = spy
    try:
        return tower.pooled(images, batch), [kept[i] for i in range(len(images))]
    finally:
        del tower.model.encoder.forward


@pytest.mark.parametrize("floor, length", [(0, 36 + 5), (50, 50), (99, 64)])
def test_the_encoder_gets_the_mesh_and_the_first_blanks_of_the_order(
        sparse, floor, length):
    order = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    _, kept = _kept(sparse(5, floor, order), _on_backdrop(*VIEWS))
    for (top, left, h, w), got in zip(VIEWS, kept):
        shows = {8 * r + c for r in range(top // 4, -(-(top + h) // 4))
                 for c in range(left // 4, -(-(left + w) // 4))}
        blanks = [p for p in order.tolist() if p not in shows]
        assert got == shows | set(blanks[:length - len(shows)])
        assert len(got) == length


def test_nothing_to_drop_is_the_whole_tower(sparse):
    images = _on_backdrop(*VIEWS)
    whole = sparse().pooled(images)
    assert torch.allclose(sparse(64).pooled(images), whole, atol=1e-5)
    assert not torch.allclose(sparse(5).pooled(images), whole, atol=1e-3)


@pytest.mark.parametrize("batch", [1, 2, 0])
def test_embed_batch_does_not_change_what_a_view_keeps(sparse, batch):
    """The batch size is not in the cache key."""
    images = _on_backdrop(*VIEWS)
    want, kept = _kept(sparse(5), images)
    got, again = _kept(sparse(5), images, batch)
    assert again == kept and torch.allclose(got, want, atol=1e-5)
    assert sparse(5).pooled(images[:1]).shape == (1, 16)


@pytest.mark.parametrize("level", [254, 240, 232, 1])
def test_a_moved_backdrop_is_an_error(sparse, level):
    """Not a run that quietly keeps every patch, or drops the mesh's."""
    with pytest.raises(ValueError, match="backdrop is not 235"):
        sparse(5).pooled(_on_backdrop(*VIEWS, level=level))


@pytest.mark.parametrize("where, bad", [
    (np.s_[:, :1], True), (np.s_[:, -1:], True), (np.s_[:1], True),
    (np.s_[-1:], True), (np.s_[:1, :4], False), (np.s_[1:-1, 1:-1], False)])
def test_every_side_of_every_view_is_checked(sparse, where, bad):
    """The last view only, so a check of the first would miss it."""
    images = _on_backdrop(*VIEWS)
    images[-1][where] = 100
    if bad:
        with pytest.raises(ValueError, match="backdrop is not 235"):
            sparse(5).pooled(images)
    else:
        sparse(5).pooled(images)


def test_what_counts_as_blank(sparse):
    """One channel off by 5 shows and by 4 does not, judged after the resize: a
    lone pixel that averages away is one the tower never sees either."""
    x = np.full((32, 32, 3), 235, np.uint8)
    x[4:8, 4:8, 1] -= 5
    x[8:12, 8:12, 2] += 4
    big = np.full((64, 64, 3), 235, np.uint8)
    big[8:16, 8:16, 1] -= 5
    big[20, 20] -= 12
    for image in (x, big):
        assert sparse(5).tokens([image])[1][0].nonzero().flatten().tolist() == [9]


def test_compile_covers_every_length_with_one_dynamic_encoder(sparse, monkeypatch):
    """Static shapes would compile again for each model's own length."""
    calls = []
    monkeypatch.setattr(torch, "compile", lambda m, **k: calls.append((m, k)) or m)
    tower = sparse()
    encoder = tower.model.encoder
    src.embedder.VisionTower("tiny", "cpu", compile_forward=True,
                             order=torch.arange(64), blanks=5)
    assert calls == [(encoder, {"dynamic": True})]


def _save_recipe(monkeypatch, tmp_path, order=None, **meta):
    from safetensors.torch import save_file
    tensors = {"m": torch.zeros(16), "s": torch.ones(16), "b": torch.zeros(16),
               "W": torch.zeros(16, 16).half()}
    if order is not None:
        tensors["order"] = order.to(torch.int16)
    save_file(tensors, tmp_path / "bare.safetensors",
              metadata={"tower": "tiny", "space": SPACE, "render_size": "512", **meta})
    monkeypatch.setattr(src.embedder, "WEIGHTS", tmp_path)


@pytest.mark.parametrize("floor", [0, 45])
def test_a_recipe_carries_its_order_and_blanks(sparse, monkeypatch, tmp_path, floor):
    order = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    _save_recipe(monkeypatch, tmp_path, order, blanks="5", floor=str(floor))
    images = _on_backdrop(*VIEWS)
    want = torch.nn.functional.normalize(sparse(5, floor, order).pooled(images), dim=-1)
    assert torch.allclose(src.embedder.ViewTower(f"{SPACE}+bare", "cpu")(images), want, atol=1e-5)


@pytest.mark.parametrize("order, meta", [
    (None, {"blanks": "5", "floor": "45"}), (torch.arange(64), {"floor": "45"}),
    (torch.arange(64), {"blanks": "5"})])
def test_a_recipe_with_half_its_order_is_an_error(sparse, monkeypatch, tmp_path,
                                                  order, meta):
    from safetensors import SafetensorError
    _save_recipe(monkeypatch, tmp_path, order, **meta)
    with pytest.raises((KeyError, SafetensorError), match="order|blanks|floor"):
        src.embedder.ViewTower(f"{SPACE}+bare", "cpu")
