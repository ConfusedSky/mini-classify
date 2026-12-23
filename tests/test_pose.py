import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
from PIL import Image

from src import pose

REPO = Path(__file__).resolve().parent.parent


def triangles(mesh):
    return np.asarray(mesh.vertices, np.float32)[np.asarray(mesh.triangles)]


def soup(tris):
    tris = np.asarray(tris, np.float32)
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(tris.reshape(-1, 3).astype(float)),
        o3d.utility.Vector3iVector(np.arange(3 * len(tris)).reshape(-1, 3)))


def scores_through_open3d(mesh, n_samples=4000):
    """How every score in a pose cache written before `up_axis_scores` read
    arrays was made, and so what it still has to return."""
    mesh.compute_vertex_normals()
    o3d.utility.random.seed(pose.SAMPLE_SEED)
    pcd = mesh.sample_points_uniformly(n_samples, use_triangle_normal=True)
    pts, normals = np.asarray(pcd.points), np.asarray(pcd.normals)
    scores = []
    for up in pose.UP_CANDIDATES:
        h = pts @ up
        extent = h.max() - h.min()
        scores.append(0.0 if extent <= 0 else float(np.mean(
            (h < h.min() + 0.02 * extent) & (normals @ up < -0.9))))
    return np.array(scores)


@pytest.mark.parametrize("name", ["bunny", "torus", "blocky_building"])
def test_up_axis_scores_are_open3ds(name):
    mesh = o3d.io.read_triangle_mesh(str(REPO / "test-stls" / f"{name}.stl"))
    want = scores_through_open3d(mesh)
    assert want.max() > 0
    assert np.array_equal(pose.up_axis_scores(triangles(mesh)), want)


NAN = float("nan")
LINE = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
FLAT = [(0, 0, 0), (0, 1, 0), (1, 0, 0)]


@pytest.mark.parametrize("tris", [
    [FLAT],                                       # one triangle: a draw fewer
    [FLAT, [(0, 0, 1), (1, 0, 1), (0, 1, 1)]],
    [LINE, LINE],                                 # no area anywhere
    [[(3, 3, 3)] * 3] * 4,                        # one point
    [LINE, FLAT, LINE],                           # no area here and there
    [FLAT, [(0, 0, NAN), (1, 0, 1), (0, 1, 1)]],
    [[(0, 0, NAN), (1, 0, 1), (0, 1, 1)], FLAT],
    [FLAT, [(0, 0, float("inf")), (1, 0, 1), (0, 1, 1)], FLAT],
], ids=["one", "two", "lines", "point", "some-lines", "nan", "nan-first", "inf"])
def test_up_axis_scores_are_open3ds_for_a_broken_mesh(tris):
    """A binary STL whose header count is right is read whatever its corners
    hold, so these reach the sampler and always have."""
    tris = np.array(tris, np.float32)
    assert np.array_equal(pose.up_axis_scores(tris), scores_through_open3d(soup(tris)))


def test_the_sampler_agrees_with_open3d_across_chunks():
    rng = np.random.default_rng(3)
    tris = (rng.normal(size=(2 * pose.AREA_CHUNK + 9, 1, 3)) * 40
            + rng.normal(size=(2 * pose.AREA_CHUNK + 9, 3, 3))).astype(np.float32)
    tris[:4000, :, 2] = -200                      # a base worth finding
    want = scores_through_open3d(soup(tris))
    assert want[0] > 0
    assert np.array_equal(pose.up_axis_scores(tris), want)


def test_cone_up_is_decisive():
    # a cone has exactly one flat face (its base) -> unambiguous print base
    cone = o3d.geometry.TriangleMesh.create_cone(radius=0.5, height=2.0)
    up, ratio, best = pose.detect_up_axis(triangles(cone))
    assert np.allclose(up, [0, 0, 1])
    assert best > pose.ABS_SCORE_FLOOR
    assert ratio < 0.6


def test_rotated_cone_finds_new_up():
    cone = o3d.geometry.TriangleMesh.create_cone(radius=0.5, height=2.0)
    # Rx(-90deg) maps the model's up (+Z) onto +Y
    cone.rotate(o3d.geometry.get_rotation_matrix_from_xyz((-np.pi / 2, 0, 0)),
                center=(0, 0, 0))
    up, ratio, best = pose.detect_up_axis(triangles(cone))
    assert np.allclose(up, [0, 1, 0])


def test_cylinder_is_ambiguous():
    # flat cap on both ends: +Z and -Z score the same -> ratio ~ 1
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.5, height=2.0)
    up, ratio, best = pose.detect_up_axis(triangles(cyl))
    assert abs(float(up @ np.array([0.0, 0.0, 1.0]))) > 0.99  # either cap wins
    assert ratio > 0.6


def test_rotation_to_z_up_is_exact_for_the_six_candidates():
    """The six matrices, spelled out, and the properties that make each one a
    rotation at all.

    **What this test used to assert, and deliberately no longer does:**
    equality with the Open3D construction the table was transcribed from,
    `cos(pi/2)` noise included. That equality was the whole point while the
    table had to stay bit-identical to what drew every cached embedding — the
    key records only the up *vector*, so a last-bit difference would have
    re-posed cached models under unchanged keys. The 2026-08-31 rebuild
    regenerates those embeddings, the noise is gone from `_AXIS_ROTATIONS`, and
    asserting against Open3D would now assert the noise back in
    (docs/cache-rebuild.md §1). Dropping that assertion is the change.

    So the constants are restated here on purpose. A quarter or half turn about
    an axis has an exact matrix; there is nothing to compute, and a second
    independent spelling is what catches a transcription slip. `array_equal`,
    not `allclose`: an entry that is 1e-17 rather than 0 means the table went
    back to being a floating-point result."""
    z = np.array([0.0, 0.0, 1.0])
    want = {
        (0.0, 0.0, 1.0):  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        (0.0, 0.0, -1.0): [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        (0.0, 1.0, 0.0):  [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        (0.0, -1.0, 0.0): [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        (1.0, 0.0, 0.0):  [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        (-1.0, 0.0, 0.0): [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    }
    assert len(want) == len(pose.UP_CANDIDATES)
    for up in pose.UP_CANDIDATES:
        key = tuple(float(x) for x in up)
        got = pose.rotation_to_z_up(up)
        assert np.array_equal(got, np.array(want[key], dtype=float)), key
        # every entry exactly 0 or +/-1 — no residue of the old construction
        assert set(np.abs(got).ravel()) <= {0.0, 1.0}, key
        # and the properties that make it a legitimate rotation, so a table
        # that is merely *different* reads differently from one that is wrong.
        # Exact here too: these hold to the bit for a signed permutation.
        assert np.array_equal(got @ np.asarray(up, float), z), key
        assert np.array_equal(got @ got.T, np.eye(3)), key
        assert np.linalg.det(got) == pytest.approx(1.0, abs=1e-12), key


def test_rotation_to_z_up_falls_back_for_a_non_axis_vector():
    """Total, not a lookup that raises. Nothing in the pipeline reaches this —
    poses are always one of the six — so agreement with Open3D at ~1e-15 is
    the bar, not bit-identity."""
    up = np.array([0.3, -0.5, 0.81])
    up = up / np.linalg.norm(up)
    axis = np.cross(up, [0.0, 0.0, 1.0])
    axis = axis / np.linalg.norm(axis)
    angle = np.arccos(np.clip(up @ np.array([0.0, 0.0, 1.0]), -1, 1))
    want = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
    got = pose.rotation_to_z_up(up)
    assert np.allclose(got, want, atol=1e-14)
    assert np.allclose(got @ up, [0.0, 0.0, 1.0], atol=1e-14)


def test_rotation_to_z_up_handles_collinear_and_non_unit_input():
    """A vector along Z but not unit must not reach Rodrigues.

    Its cross product with Z is zero, so the axis is 0/0 and the matrix comes
    out all-NaN. Open3D's version hid exactly this: handed a nan axis-angle it
    returned the *identity*, so `[0,0,-2]` rendered upside down and said
    nothing. Normalising first sends these to the table, where `-2*z` is
    `Rx(pi)` and not the identity — which is the answer the old code got
    wrong, not merely differently."""
    z_up = pose.rotation_to_z_up(np.array([0.0, 0.0, 1.0]))
    z_down = pose.rotation_to_z_up(np.array([0.0, 0.0, -1.0]))
    for scale in (2.0, 0.5, 1.0000001, 0.99999):
        assert np.array_equal(pose.rotation_to_z_up(np.array([0.0, 0.0, scale])), z_up), scale
        assert np.array_equal(pose.rotation_to_z_up(np.array([0.0, 0.0, -scale])), z_down), scale
    # and an off-axis vector still normalises to a proper rotation
    R = pose.rotation_to_z_up(np.array([0.0, 3.0, 3.0]))
    assert np.isfinite(R).all()
    assert np.allclose(R @ (np.array([0.0, 3.0, 3.0]) / np.linalg.norm([0.0, 3.0, 3.0])),
                       [0.0, 0.0, 1.0], atol=1e-12)


@pytest.mark.parametrize("bad", [[0.0, 0.0, 0.0], [np.nan, 0.0, 1.0], [np.inf, 0.0, 0.0]])
def test_rotation_to_z_up_rejects_a_degenerate_vector(bad):
    """No rotation takes nothing to +Z. Raising beats returning NaN, which
    `azimuth_zero` would otherwise publish to a consumer as a pose."""
    with pytest.raises(ValueError, match="finite non-zero"):
        pose.rotation_to_z_up(np.array(bad))


def test_rotation_to_z_up_does_not_hand_out_its_table():
    """A caller that mutates the result must not corrupt every later call."""
    first = pose.rotation_to_z_up(np.array([0.0, 1.0, 0.0]))
    first[0, 0] = 99.0
    assert pose.rotation_to_z_up(np.array([0.0, 1.0, 0.0]))[0, 0] == 1.0


def test_a_rate_limited_vlm_waits_before_retrying(monkeypatch):
    """429/503 mean "later", not "this request is wrong", and they return in
    milliseconds — so an immediate retry is a second refusal and the freed
    worker starts a third. A collection-scale run hit Vertex quota this way
    (2026-08-19)."""
    calls, slept = [], []

    def refuse(*a, **k):
        calls.append(1)
        raise pose.RateLimited("HTTP 429: Resource exhausted")

    monkeypatch.setattr(pose, "_ask_gemini", refuse)
    out = pose.ask_vlm_up([Image.new("RGB", (8, 8))] * 6, "gemini", "/tmp",
                          vlm_model="m", sleep=slept.append)
    assert out is None                      # the geometry answer stands
    assert len(calls) == 2                  # tried twice, as before
    assert slept == [pose.VLM_BACKOFF[0]]   # and waited between them


def test_only_the_last_attempts_failure_decides_the_record(monkeypatch):
    """The rule is the *last* attempt, and `last_error` used to survive one
    that did not raise: an attempt returning an unparseable answer left the
    previous exception standing, so "400 then unparseable" raised the stale
    400 and cached the model once — where the last attempt raised nothing and
    an unparseable answer is retryable (review, 2026-08-19)."""
    def sequence(*outcomes):
        it = iter(outcomes)

        def fake(*a, **k):
            v = next(it)
            if isinstance(v, Exception):
                raise v
            return v

        monkeypatch.setattr(pose, "_ask_gemini", fake)
        return pose.ask_vlm_up([Image.new("RGB", (8, 8))] * 6, "gemini", "/tmp",
                               vlm_model="m", sleep=lambda s: None,
                               raise_failures=True)

    # last attempt returned (unparseably) — no exception may escape
    assert sequence(RuntimeError("HTTP 400"), None) is None
    assert sequence(pose.RateLimited("HTTP 429"), None) is None
    # last attempt raised — that one decides, not the first
    with pytest.raises(RuntimeError):
        sequence(None, RuntimeError("HTTP 400"))
    with pytest.raises(pose.RateLimited):
        sequence(RuntimeError("HTTP 400"), pose.RateLimited("HTTP 429"))
    # and an answer on the retry beats anything before it
    assert sequence(RuntimeError("HTTP 400"), 2) == 2


def test_an_ordinary_vlm_error_still_retries_at_once(monkeypatch):
    """Only a rate limit waits. A malformed request should fail fast and let
    the run carry on with the ensemble's answer."""
    slept = []

    def broken(*a, **k):
        raise RuntimeError("HTTP 400: bad request")

    monkeypatch.setattr(pose, "_ask_gemini", broken)
    assert pose.ask_vlm_up([Image.new("RGB", (8, 8))] * 6, "gemini", "/tmp",
                           vlm_model="m", sleep=slept.append) is None
    assert slept == []


def test_a_transient_failure_retries_at_once_and_raises_its_own_type(monkeypatch):
    """`VLMUnavailable` sits between the two arms above: no backoff (it is not
    a quota signal), but the type must survive to the caller so `_fold`
    records it retryable rather than permanent (review, 2026-08-20)."""
    calls, slept = [], []

    def unreachable(*a, **k):
        calls.append(1)
        raise pose.VLMUnavailable("network failure: connection reset")

    monkeypatch.setattr(pose, "_ask_gemini", unreachable)
    with pytest.raises(pose.VLMUnavailable):
        pose.ask_vlm_up([Image.new("RGB", (8, 8))] * 6, "gemini", "/tmp",
                        vlm_model="m", sleep=slept.append, raise_failures=True)
    assert len(calls) == 2 and slept == []


def test_gemini_maps_each_transport_failure_to_the_retry_split(monkeypatch):
    """The record `_fold` writes hangs off the exception type alone, so the
    mapping IS the retry policy: 429/503 back off, any other 5xx and every
    network-layer failure are transient, and only a request judged on its
    merits (4xx) is permanent. Before this, a socket timeout or a 502 landed
    on the permanent side and the model was never re-asked (review,
    2026-08-20)."""
    import io as io_mod
    import socket
    import urllib.error
    import urllib.request

    monkeypatch.setattr(pose, "gcloud_token", lambda: "tok")

    def with_urlopen(exc):
        def fake_urlopen(req, timeout=None):
            raise exc
        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        try:
            pose._ask_gemini(b"png", 6, "m", project="p")
        except Exception as e:              # noqa: BLE001 - the type is the assertion
            return type(e)
        return None

    def http_error(code):
        return urllib.error.HTTPError("http://x", code, "boom", None,
                                      io_mod.BytesIO(b"detail"))

    assert with_urlopen(http_error(429)) is pose.RateLimited
    assert with_urlopen(http_error(503)) is pose.RateLimited
    assert with_urlopen(http_error(500)) is pose.VLMUnavailable
    assert with_urlopen(http_error(502)) is pose.VLMUnavailable
    # auth/entitlement (401/403/404) and the intermediary timeouts
    # (408/409/425) are the environment, not a verdict on the request, and
    # they are discovered only mid-run — the startup probe never makes a
    # Vertex call (docs/archive/tri-state-pass-2.md, 2026-08-21)
    for code in pose.TRANSIENT_HTTP_STATUS:
        assert with_urlopen(http_error(code)) is pose.VLMUnavailable, code
    # only a request judged on its merits is permanent, and it now has its own
    # type: a bare RuntimeError is the *transient* default since C1
    assert with_urlopen(http_error(400)) is pose.VLMRejected
    assert with_urlopen(http_error(422)) is pose.VLMRejected
    assert with_urlopen(urllib.error.URLError("dns down")) is pose.VLMUnavailable
    assert with_urlopen(socket.timeout("timed out")) is pose.VLMUnavailable

    # gcloud failing mid-run is the third permanent-record class this pass
    # closes: the token cache's 1800 s TTL guarantees a collection run
    # re-mints, and an ADC that expired then raised past every transient arm
    def broken_token():
        raise RuntimeError("gcloud ADC unavailable")

    monkeypatch.setattr(pose, "gcloud_token", broken_token)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("called with no token"))
    with pytest.raises(pose.VLMUnavailable, match="gcloud"):
        pose._ask_gemini(b"png", 6, "m", project="p")


def test_gcloud_helpers_normalise_their_subprocess_failures(monkeypatch):
    """The helpers promise `RuntimeError`, and a hung or missing gcloud broke
    that promise: `TimeoutExpired` and `FileNotFoundError` escaped into
    `_ask_gemini`, where the generic arm recorded the model permanently
    (docs/archive/tri-state-pass-2.md, 2026-08-21)."""
    import subprocess as sp

    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCLOUD_PROJECT", raising=False)
    pose._token_cache.clear()

    for exc in (sp.TimeoutExpired(cmd="gcloud", timeout=30),
                FileNotFoundError("no gcloud on PATH")):
        def run_fails(*a, **k):
            raise exc

        monkeypatch.setattr(pose.subprocess, "run", run_fails)
        with pytest.raises(RuntimeError, match="gcloud"):
            pose.gcloud_project()
        with pytest.raises(RuntimeError, match="gcloud"):
            pose.gcloud_token()


def http_body(payload):
    """A 200 response object standing in for urlopen's — only `.read()` is
    ever called, and the bytes are what the parse split reads."""
    class Response:
        def read(self):
            return payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return Response()


def gemini_body(monkeypatch, payload):
    import urllib.request

    monkeypatch.setattr(pose, "gcloud_token", lambda: "tok")
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: http_body(payload))
    return pose._ask_gemini(b"png", 6, "m", project="p")


def test_a_200_body_is_rejected_only_when_it_states_a_verdict(monkeypatch):
    """B2: `"rejected"` is inferred from the API's stated verdict, never from
    a KeyError. A `finishReason: MAX_TOKENS` with no parts — the
    thinking-token exhaustion this repo has measured twice — is deterministic
    per model *config*, so treating a missing `parts` as a judgement would pin
    the whole collection permanently on one bad config."""
    def blocked(reason):
        return {"candidates": [{"finishReason": reason}]}

    for reason in pose.REJECTED_FINISH_REASONS:
        with pytest.raises(pose.VLMRejected, match=reason):
            gemini_body(monkeypatch, blocked(reason))
    # a prompt-level block carries no candidate at all
    with pytest.raises(pose.VLMRejected, match="blocked"):
        gemini_body(monkeypatch, {"promptFeedback": {"blockReason": "SAFETY"}})

    # ...and everything else that carries no answer is transient
    with pytest.raises(pose.VLMUnavailable, match="MAX_TOKENS"):
        gemini_body(monkeypatch, blocked("MAX_TOKENS"))
    with pytest.raises(pose.VLMUnavailable, match="OTHER"):
        gemini_body(monkeypatch, blocked("OTHER"))
    with pytest.raises(pose.VLMUnavailable, match="no answer"):
        gemini_body(monkeypatch, {})
    with pytest.raises(pose.VLMUnavailable, match="no answer"):
        gemini_body(monkeypatch, {"candidates": []})
    with pytest.raises(pose.VLMUnavailable, match="no answer"):
        gemini_body(monkeypatch, {"candidates": [{"content": {"parts": []}}]})
    # transport damage, not a verdict
    with pytest.raises(pose.VLMUnavailable, match="unparseable"):
        gemini_body(monkeypatch, b"<html>502 Bad Gateway</html>")

    # the unchanged lane: parts that carry no usable answer still flatten to
    # None, which `_fold` records retryable
    assert gemini_body(monkeypatch,
                       {"candidates": [{"content": {"parts": [{}]}}]}) is None
    assert gemini_body(monkeypatch, {"candidates": [{"content": {"parts": [
        {"text": '{"tile": 3}'}]}}]}) == 2


def test_the_captured_vertex_envelopes_classify_as_designed(monkeypatch):
    """The two shapes gemini-3.5-flash actually returns, captured live on
    2026-08-21 (eval/capture_vertex_verdicts.py, two paid calls; raw bodies
    in eval/out/vertex-verdicts/, this test is the durable copy). Until then
    the C2 split matched the *documented* Gemini shapes only, and the
    backfill run exercised the rejection arm zero times.

    * MAX_TOKENS arrives with `parts: [{"text": ""}]` — a non-empty parts
      list holding one empty text, NOT the documented no-parts husk. It
      therefore flows through the unparseable lane to None (retryable), not
      the no-parts branch; the no-parts thinking-model shape is pinned in
      the test above and lands transient too. Both roads lead to retryable.
    * SAFETY arrives as `content` with NO `parts` key and a candidate-level
      `finishReason: "SAFETY"` — no `promptFeedback.blockReason` at all —
      and must classify VLMRejected through the enumerated branch."""
    assert gemini_body(monkeypatch, {
        "candidates": [{"content": {"role": "model", "parts": [{"text": ""}]},
                        "finishReason": "MAX_TOKENS"}]}) is None
    with pytest.raises(pose.VLMRejected, match="SAFETY"):
        gemini_body(monkeypatch, {
            "candidates": [{"content": {"role": "model"},
                            "finishReason": "SAFETY",
                            "safetyRatings": [
                                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                                 "probability": "MEDIUM", "blocked": True}]}]})


def openrouter_key_file(monkeypatch, tmp_path, text="or-key\n"):
    """A real key file, so no test can reach the developer's own."""
    path = tmp_path / "openrouter-key"
    path.write_text(text)
    monkeypatch.setenv("OPENROUTER_KEY_FILE", str(path))
    return path


def glm_body(monkeypatch, tmp_path, payload):
    import urllib.request

    openrouter_key_file(monkeypatch, tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: http_body(payload))
    return pose._ask_glm([b"png"], 6, "m")


def test_glm_sends_six_captioned_tiles_and_the_pinned_request_shape(monkeypatch,
                                                                   tmp_path):
    """The request shape IS the measured result, so it is pinned part by part.

    Presentation is the whole reason this backend exists: six separately
    captioned tiles move GLM's arbiter tier from +0/+2 to +3, where the same
    tiles as one contact sheet leave it at +0/+2 and gemini does not care
    either way (±1). The provider pin, the strict schema and `effort: low`
    are the other three measured choices — auto-routing sent vision requests
    to providers that never finished them, Relace/Z.AI/Novita 404 on
    image+strict-schema+reasoning, and `max` effort nets +0 while looping
    (LEARNINGS, "Arbiter backends, sheet sizes, presentations and effort",
    2026-08-30)."""
    import urllib.request

    openrouter_key_file(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENROUTER_PROVIDER", "SomeOtherProvider")
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["req"] = req
        return http_body({"choices": [{"message": {"content": '{"tile": 2}'}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    pngs = [f"png{i}".encode() for i in range(1, 7)]
    assert pose._ask_glm(pngs, 6, "m") == 1

    req = seen["req"]
    assert req.full_url == pose.OPENROUTER_URL
    assert req.get_header("Authorization") == "Bearer or-key"
    body = json.loads(req.data)
    assert body["model"] == "m"
    assert body["temperature"] == 0
    assert body["reasoning"] == {"effort": "low"}
    schema = body["response_format"]["json_schema"]
    assert body["response_format"]["type"] == "json_schema"
    assert schema["name"] == "tile" and schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert schema["schema"]["required"] == ["tile"]
    # pinned, and no fallbacks: a provider that silently cannot serve this
    # shape is a wrong answer, not a slower one
    assert body["provider"] == {"order": ["SomeOtherProvider"],
                                "allow_fallbacks": False}

    # 6 x ["Tile i:", image] then the prompt last — 13 parts, this order
    content = body["messages"][0]["content"]
    assert len(content) == 13
    for i, png in enumerate(pngs, 1):
        assert content[2 * i - 2] == {"type": "text", "text": f"Tile {i}:"}
        assert content[2 * i - 1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,"
                          + base64.b64encode(png).decode()}}
    assert content[-1] == {"type": "text", "text": pose.UP_PROMPT}


def test_glm_maps_each_transport_failure_to_the_retry_split(monkeypatch, tmp_path):
    """Same split as `_ask_gemini`'s, against OpenRouter's envelope — and the
    envelope is the reason this needs its own test: OpenRouter reports an
    upstream failure as an HTTP **200** whose body carries an error code, so
    the classification has to run twice over the same status space. A 200
    that flattened to "no answer" would record every rate-limited call as an
    unparseable answer instead of a rate limit."""
    import socket
    import urllib.error
    import urllib.request

    openrouter_key_file(monkeypatch, tmp_path)

    def with_urlopen(exc):
        def fake_urlopen(req, timeout=None):
            raise exc
        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        try:
            pose._ask_glm([b"png"], 6, "m")
        except Exception as e:              # noqa: BLE001 - the type is the assertion
            return type(e)
        return None

    def http_error(code):
        return urllib.error.HTTPError("http://x", code, "boom", None,
                                      io.BytesIO(b"detail"))

    assert with_urlopen(http_error(429)) is pose.RateLimited
    assert with_urlopen(http_error(503)) is pose.RateLimited
    assert with_urlopen(http_error(500)) is pose.VLMUnavailable
    assert with_urlopen(http_error(502)) is pose.VLMUnavailable
    for code in pose.TRANSIENT_HTTP_STATUS:
        assert with_urlopen(http_error(code)) is pose.VLMUnavailable, code
    assert with_urlopen(http_error(400)) is pose.VLMRejected
    assert with_urlopen(http_error(422)) is pose.VLMRejected
    assert with_urlopen(urllib.error.URLError("dns down")) is pose.VLMUnavailable
    assert with_urlopen(socket.timeout("timed out")) is pose.VLMUnavailable

    # ...and now the same table again, embedded in a 200
    def with_error_code(code):
        try:
            glm_body(monkeypatch, tmp_path, {"error": {"code": code, "message": "x"}})
        except Exception as e:              # noqa: BLE001 - the type is the assertion
            return type(e)
        return None

    assert with_error_code(429) is pose.RateLimited
    assert with_error_code(503) is pose.RateLimited
    assert with_error_code(502) is pose.VLMUnavailable
    for code in pose.TRANSIENT_HTTP_STATUS:
        assert with_error_code(code) is pose.VLMUnavailable, code
    assert with_error_code(400) is pose.VLMRejected
    # a code the envelope does not state, or one that is not a status at all,
    # stays transient: permanent is the enumerated side, never the fallthrough
    assert with_error_code(None) is pose.VLMUnavailable
    assert with_error_code("rate_limit_exceeded") is pose.VLMUnavailable
    with pytest.raises(pose.VLMUnavailable, match="embedded error"):
        glm_body(monkeypatch, tmp_path, {"error": {"message": "no code at all"}})

    # the one verdict this envelope states, and the only permanent 200
    with pytest.raises(pose.VLMRejected, match="content_filter"):
        glm_body(monkeypatch, tmp_path, {"choices": [
            {"finish_reason": "content_filter", "message": {"content": ""}}]})

    # everything else that carries no answer is transient
    with pytest.raises(pose.VLMUnavailable, match="no answer"):
        glm_body(monkeypatch, tmp_path, {})
    with pytest.raises(pose.VLMUnavailable, match="no answer"):
        glm_body(monkeypatch, tmp_path, {"choices": []})
    with pytest.raises(pose.VLMUnavailable, match="length"):
        glm_body(monkeypatch, tmp_path, {"choices": [
            {"finish_reason": "length", "message": {"content": ""}}]})
    with pytest.raises(pose.VLMUnavailable, match="unparseable"):
        glm_body(monkeypatch, tmp_path, b"<html>502 Bad Gateway</html>")

    # the unchanged lane: an answer that will not parse flattens to None,
    # which `_fold` records retryable
    assert glm_body(monkeypatch, tmp_path,
                    {"choices": [{"message": {"content": "no json here"}}]}) is None
    assert glm_body(monkeypatch, tmp_path, {"choices": [
        {"message": {"content": '{"tile": 3}'}}]}) == 2


def test_a_missing_openrouter_key_is_transient(monkeypatch, tmp_path):
    """The environment being broken is not the request being judged — the same
    doctrine as the gcloud helpers. A permanent record here would pin every
    gated model in the collection on one unreadable file, and no later run
    could clear it (docs/archive/tri-state-pass-2.md, 2026-08-21)."""
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("called with no key"))
    monkeypatch.setenv("OPENROUTER_KEY_FILE", str(tmp_path / "nope"))
    with pytest.raises(pose.VLMUnavailable, match="no OpenRouter key"):
        pose._ask_glm([b"png"], 6, "m")

    empty = openrouter_key_file(monkeypatch, tmp_path, text="   \n")
    with pytest.raises(pose.VLMUnavailable, match="empty"):
        pose._ask_glm([b"png"], 6, "m")
    assert str(empty) in str(pytest.raises(
        pose.VLMUnavailable, lambda: pose.openrouter_key()).value)


def test_claude_cli_failures_are_transient(monkeypatch):
    """The claude backend could never say `RateLimited` at all: a timed-out
    CLI raised TimeoutExpired into the permanent branch, and a non-zero exit
    flattened to None — indistinguishable from an unparseable answer
    (review, 2026-08-20)."""
    import subprocess as sp

    def run_fails(*a, **k):
        raise sp.TimeoutExpired(cmd="claude", timeout=180)

    monkeypatch.setattr(pose.subprocess, "run", run_fails)
    with pytest.raises(pose.VLMUnavailable):
        pose._ask_claude("/nowhere/sheet.png", 6)

    class Exited:
        returncode, stdout, stderr = 1, "", "quota exceeded"

    monkeypatch.setattr(pose.subprocess, "run", lambda *a, **k: Exited())
    with pytest.raises(pose.VLMUnavailable, match="quota exceeded"):
        pose._ask_claude("/nowhere/sheet.png", 6)


def test_claude_sheet_files_are_unique_per_call_and_cleaned_up(monkeypatch, tmp_path):
    """All arbiter workers share one scratch_dir; a fixed `pose-sheet.png` let
    worker B's save land between A's save and A's subprocess read, so A's
    model was judged on B's renders and stamped `source: vlm` (review,
    2026-08-20). Unique per call, existing while the CLI reads it, gone
    after."""
    seen = []

    def fake_ask(sheet_path, n_tiles):
        assert Path(sheet_path).exists()     # the CLI reads a real file
        seen.append(Path(sheet_path))
        return 1

    monkeypatch.setattr(pose, "_ask_claude", fake_ask)
    tiles = [Image.new("RGB", (8, 8))] * 6
    assert pose.ask_vlm_up(tiles, "claude", tmp_path) == 1
    assert pose.ask_vlm_up(tiles, "claude", tmp_path) == 1
    assert len(seen) == 2 and seen[0] != seen[1]
    assert all(p.parent == tmp_path for p in seen)
    assert not any(p.exists() for p in seen)             # unlinked either way


def test_view_angles_rings_are_nested_subsets():
    """A ring of n azimuths is a subset of a ring of m when n divides m.

    The property `eval/tile_count.py` relies on to slice a cached 24-tile grid
    instead of re-rendering per n_az, and `tests/test_renderer.py` uses as its
    oracle for `pose_tiles`' cameras. It belongs to the function, which lives
    here since 2026-08-19."""
    four = pose.view_angles(4, [20.0])
    for n in (2, 1):
        assert all(a in four for a in pose.view_angles(n, [20.0])), n


def test_view_angles_is_elevation_major():
    """views 0..n-1 are the first elevation's ring — `front_view` indices and
    every saved `view<i>.png` name are positions in this list."""
    angles = pose.view_angles(4, [20.0, -20.0])
    assert len(angles) == 8
    assert [round(np.rad2deg(e), 6) for _, e in angles] == [20.0] * 4 + [-20.0] * 4
    assert [round(np.rad2deg(a), 6) for a, _ in angles[:4]] == [0.0, 90.0, 180.0, 270.0]


def test_pose_cache_roundtrip(tmp_path):
    # front_view keyed by view config, the only shape the loader passes through
    # — and `margin`, which `_readable` requires *present* and lets be null:
    # this is the geometry-only pass, exactly the entry that must survive
    cache = {"some|identity": {"up": [0.0, 0.0, 1.0],
                               "front_view": {"8v-e20,-20-ev2": 2},
                               "confidence": 0.15, "source": "geometry",
                               "margin": None,
                               "v": pose.POSE_CACHE_VERSION}}
    pose.save_pose_cache(tmp_path, cache)
    assert pose.load_pose_cache(tmp_path) == cache
    assert pose.load_pose_cache(tmp_path / "missing") == {}
    assert pose.load_pose_cache(None) == {}  # cache disabled


def test_pose_cache_drops_stale_versions(tmp_path):
    # a pose decided under an older ensemble or gate is not this version's pose
    cache = {"old": {"up": [0.0, 0.0, 1.0], "source": "vlm",
                     "margin": 0.5},                                        # no v
             "older": {"up": [0.0, 1.0, 0.0], "source": "vlm", "margin": 0.5,
                       "v": 1},
             "current": {"up": [0.0, 0.0, 1.0], "source": "vlm", "margin": 0.5,
                         "v": pose.POSE_CACHE_VERSION}}
    pose.save_pose_cache(tmp_path, cache)
    assert set(pose.load_pose_cache(tmp_path)) == {"current"}


@pytest.mark.parametrize("arbiter", [True, False])
def test_v4_entries_stay_answered(tmp_path, arbiter):
    """embed-cache512 is all v4: re-posing it because v5 landed would cost a
    collection of renders and every paid judgment in it."""
    v4 = {"up": [0.0, 1.0, 0.0], "confidence": 0.4, "margin": 0.2, "v": 4}
    cache = {"judged": {**v4, "source": "geometry", "arbitrated": True,
                        "arbiter": "gemini/x"},
             "moved": {**v4, "source": "vlm", "arbitrated": True},
             "clear": {**v4, "source": "siglip", "margin": 1.1}}
    pose.save_pose_cache(tmp_path, cache)
    got = pose.load_pose_cache(tmp_path)
    assert got == cache
    assert all(pose.pose_is_sufficient(e, arbiter, pose.MARGIN_THRESHOLD)
               for e in got.values())


# --- the tile recipe ---------------------------------------------------------

def test_only_a_calibrated_tower_and_tile_size_has_a_recipe():
    so400m = "google/siglip2-so400m-patch16-512"
    assert pose.tile_recipe(so400m, 512)
    assert pose.tile_recipe(so400m + "+p16-384-h1", 512) == pose.tile_recipe(so400m, 512)
    assert pose.tile_recipe(so400m, 1024) is None
    assert pose.tile_recipe("google/siglip2-base-patch16-256", 512) is None


def test_the_geometry_lead_never_overstates_geometrys_own_vote():
    """Deciding alone on a lead `combine_up` would not have given is the unsafe
    direction."""
    for geo in ([0.5, 0.1, 0, 0, 0, 0], [0.01, 0.004, 0, 0.002, 0, 0], [0.0] * 6):
        geo = np.array(geo)
        assert pose.geometry_lead(geo) == pytest.approx(
            pose.combine_up(geo, np.zeros(6))[1])
    geo = np.array([0.5, 0.3, 0.2, 0.2, 0.2, 0.2])         # no up scores zero
    assert pose.geometry_lead(geo) < pose.combine_up(geo, np.zeros(6))[1]


def test_combine_tiled_never_picks_an_up_it_has_no_tile_for():
    geo = np.array([0.0, 0.03, 0.0, 0.029, 0.0, 0.0])      # argues for -Z, -Y
    idx, _ = pose.combine_tiled(geo, {0: 0.0, 2: 0.0}, 0.036)
    assert idx in (0, 2)


def test_combine_tiled_reads_geometry_against_all_six_ups():
    """Two bases almost as good as each other are a close call. Scaled over the
    tiled pair alone, the better one would get a whole vote."""
    geo = np.array([0.5, 0.0, 0.4, 0.0, 0.0, 0.0])
    idx, margin = pose.combine_tiled(geo, {0: 0.0, 2: 0.0}, 0.036)
    assert idx == 0
    assert margin == pytest.approx(0.2 - pose.AXIS_PRIOR[2])


@pytest.mark.parametrize("rare", [1, 3, 4, 5])
def test_an_unlikely_up_needs_more_than_a_slight_lead(rare):
    none = np.zeros(6)
    assert pose.combine_tiled(none, {0: 0.0, rare: 0.2}, 1.0)[0] == 0
    assert pose.combine_tiled(none, {0: 0.0, rare: 0.6}, 1.0)[0] == rare


def test_combine_tiled_scales_siglip_by_the_range_and_not_to_a_full_vote():
    """Two candidates a hair apart must come out unsure; min-max would hand the
    larger one a whole vote."""
    none = np.zeros(6)
    idx, margin = pose.combine_tiled(none, {0: 0.0, 2: 0.0036}, 0.036)
    assert idx == 2
    assert margin == pytest.approx(0.1 + pose.AXIS_PRIOR[2])
    assert pose.needs_arbiter_margin(margin)


def test_combine_up_reports_the_winning_margin():
    geo = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    agree = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    idx, margin = pose.combine_up(geo, agree)
    assert idx == 0 and margin == pytest.approx(2.0)      # both vote, unanimously

    split = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])      # SigLIP says the opposite
    idx, margin = pose.combine_up(geo, split)
    assert margin == pytest.approx(0.0)                   # tied: maximally unsure
    assert pose.needs_arbiter_margin(margin)

    assert pose.combine_up_scores(geo, agree) == 0        # legacy wrapper unchanged


def test_contact_sheet_numerals_scale_with_the_tile():
    # the trap: a 512px sheet with PIL's ~11px bitmap face measures worse than
    # 256, because the model cannot read the numbers it is asked to answer with
    assert pose.sheet_font(512).size == 44
    assert pose.sheet_font(256).size == 22
    assert pose.sheet_font(64).size == 11        # never smaller than the bitmap


def test_contact_sheet_defaults_to_512():
    tiles = [Image.new("RGB", (400, 400), "white") for _ in range(6)]
    assert pose.make_contact_sheet(tiles).size == (3 * 512, 2 * 512)
    assert pose.make_contact_sheet(tiles, thumb=256).size == (3 * 256, 2 * 256)


def test_gemini_backend_is_dispatched_and_degrades(monkeypatch, tmp_path):
    tiles = [Image.new("RGB", (64, 64), "white") for _ in range(6)]
    seen = {}

    def fake(png, n_tiles, model, project=None):
        seen.update(model=model, project=project, n_tiles=n_tiles)
        return 3

    monkeypatch.setattr(pose, "_ask_gemini", fake)
    assert pose.ask_vlm_up(tiles, "gemini", tmp_path, "gemini-3.5-flash",
                           project="proj-x") == 3
    assert seen == {"model": "gemini-3.5-flash", "project": "proj-x", "n_tiles": 6}

    # an arbiter that fails must never fail the run — the geometry guess stands
    def boom(*a, **k):
        raise RuntimeError("HTTP 403")

    monkeypatch.setattr(pose, "_ask_gemini", boom)
    assert pose.ask_vlm_up(tiles, "gemini", tmp_path, "gemini-3.5-flash") is None


def test_glm_backend_is_dispatched_with_solo_tiles_not_a_sheet(monkeypatch, tmp_path):
    """The backend exists *because* of its presentation, so the dispatch has to
    prove the presentation.

    Six separately captioned tiles take GLM's arbiter tier from +0/+2 to +3
    (40/44 standalone, +3 -> 41/44) where the identical tiles pasted into one
    contact sheet leave it at +0/+2 — the measured reason it is the fallback
    at all (LEARNINGS, "Arbiter backends, sheet sizes, presentations and
    effort", 2026-08-30). Send the sheet and the backend quietly becomes the
    configuration that was measured and rejected, with every test still
    green, so this asserts on the pixels rather than on the call count."""
    colors = ["white", "red", "green", "blue", "yellow", "black"]
    tiles = [Image.new("RGB", (64, 64), c) for c in colors]
    seen = {}

    def fake(tile_pngs, n_tiles, model):
        seen.update(model=model, n_tiles=n_tiles, pngs=tile_pngs)
        return 3

    monkeypatch.setattr(pose, "_ask_glm", fake)
    assert pose.ask_vlm_up(tiles, "glm", tmp_path, pose.GLM_MODEL) == 3
    assert seen["model"] == pose.GLM_MODEL and seen["n_tiles"] == 6
    assert len(seen["pngs"]) == 6

    # each is one 64x64 tile, not the 1536x1024 sheet make_contact_sheet
    # would have built from the same six — and they arrive in tile order
    got = [Image.open(io.BytesIO(p)) for p in seen["pngs"]]
    assert [im.size for im in got] == [(64, 64)] * 6
    assert [im.getpixel((0, 0)) for im in got] == [t.getpixel((0, 0)) for t in tiles]

    # an arbiter that fails must never fail the run — the geometry guess stands
    def boom(*a, **k):
        raise RuntimeError("HTTP 403")

    monkeypatch.setattr(pose, "_ask_glm", boom)
    assert pose.ask_vlm_up(tiles, "glm", tmp_path, pose.GLM_MODEL) is None


def test_glm_solo_tiles_are_capped_at_sheet_thumb(monkeypatch, tmp_path):
    """Solo tiles ride the same cap `make_contact_sheet` puts on its own.

    Every other send path thumbnails before encoding, so only this one scales
    with --render-size: a 1024 px run would put six full-size tiles on the
    wire at an unmeasured 6-12x the token cost of the 512 px sweeps every GLM
    number in LEARNINGS was measured under. `thumbnail` never enlarges, which
    is why the default render size is untouched by the cap."""
    tiles = [Image.new("RGB", (1024, 1024), c)
             for c in ["white", "red", "green", "blue", "yellow", "black"]]
    seen = {}

    def fake(tile_pngs, n_tiles, model):
        seen["pngs"] = tile_pngs
        return 0

    monkeypatch.setattr(pose, "_ask_glm", fake)
    assert pose.ask_vlm_up(tiles, "glm", tmp_path, pose.GLM_MODEL) == 0
    got = [Image.open(io.BytesIO(p)) for p in seen["pngs"]]
    assert [im.size for im in got] == [(pose.SHEET_THUMB, pose.SHEET_THUMB)] * 6
    # scaled, not cropped or reordered — still six distinct tiles in tile order
    assert [im.getpixel((0, 0)) for im in got] == [t.getpixel((0, 0)) for t in tiles]


def test_the_sheet_is_still_built_and_saved_for_the_glm_backend(monkeypatch, tmp_path):
    """Sent and saved are different jobs. The tiles go to the model; the sheet
    goes next to the renders, because it is the artefact a human reads back
    off disk when a pose came out wrong."""
    tiles = [Image.new("RGB", (64, 64), "white") for _ in range(6)]
    monkeypatch.setattr(pose, "_ask_glm", lambda *a, **k: 0)
    sheet = tmp_path / "renders" / "m_pose.png"
    assert pose.ask_vlm_up(tiles, "glm", tmp_path, pose.GLM_MODEL,
                           save_to=sheet) == 0
    assert sheet.exists()
    assert Image.open(sheet).size == (3 * pose.SHEET_THUMB, 2 * pose.SHEET_THUMB)


def test_a_deadline_is_the_verdict_not_an_attempt(monkeypatch, tmp_path):
    """Two halves, and the type carries both.

    Transient ACROSS runs: `DeadlineExceeded` is a `VLMUnavailable`, so
    `_fold` records `arbitrated=False` and a later run asks again — a clock
    running out is not the API judging the request, and the permanent side of
    the split is the enumerated one.

    Final WITHIN the call: the loop that ran out the clock is reproducible and
    is still generating server-side after the client lets go, so a second
    attempt buys another deadline and another bill for the same non-answer
    (measured 2026-08-30: `Floor` at max effort exhausted six 120 s attempts;
    a solo call on `Body`, abandoned at 120 s, ran 142 s to completion
    server-side and billed its 17,584 output tokens). Every other transient
    failure gets two attempts here; this one gets one.

    And the worker thread must be a **daemon**: it is abandoned still reading,
    and a non-daemon one is joined untimed at interpreter exit — which under
    the heartbeat pathology this helper exists for never returns."""
    import threading
    import urllib.request

    openrouter_key_file(monkeypatch, tmp_path)
    monkeypatch.setattr(pose, "GLM_DEADLINE_S", 0.05)
    release = threading.Event()
    threads, attempts = [], []

    def hanging_urlopen(req, timeout=None):
        attempts.append(1)
        threads.append(threading.current_thread())
        release.wait(30)             # still "reading" when the deadline fires
        raise AssertionError("the deadline should have abandoned this read")

    monkeypatch.setattr(urllib.request, "urlopen", hanging_urlopen)
    try:
        with pytest.raises(pose.DeadlineExceeded) as caught:
            pose._ask_glm([b"png"], 6, "m")
        assert isinstance(caught.value, pose.VLMUnavailable)   # asked again next run
        # the read is abandoned mid-flight, so nothing may join it at exit
        assert threads and all(t.daemon for t in threads)
        assert all(t.is_alive() for t in threads)

        # ...and ask_vlm_up spends ONE attempt on it, where every other
        # transient failure gets two (pinned by the tests above)
        attempts.clear()
        tiles = [Image.new("RGB", (8, 8), "white") for _ in range(6)]
        assert pose.ask_vlm_up(tiles, "glm", tmp_path, "m") is None
        assert len(attempts) == 1
    finally:
        release.set()


def test_geometry_vote_is_scaled_by_its_base_evidence():
    real_base = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])      # well over the floor
    no_base = np.array([0.0075, 0.0032, 0.0, 0.0, 0.0, 0.0])  # under it, but unequal
    assert pose.geo_weight(real_base) == pytest.approx(1.0)
    assert pose.geo_weight(no_base) < 0.2

    # the failure this fixes: geometry with no base outvoting SigLIP on ratio alone
    sig = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert pose.combine_up(no_base, sig)[0] == 2          # SigLIP decides
    assert pose.combine_up(real_base, sig)[0] in (0, 2)   # a real base still argues


def test_margin_gate_escalates_only_the_unsure():
    assert pose.needs_arbiter_margin(0.1)
    assert not pose.needs_arbiter_margin(1.3)
    # the point of the change: geometry with no base at all can still be
    # confident enough that the ensemble does not need arbitrating
    assert not pose.needs_arbiter_margin(0.9, threshold=0.45)
    assert pose.needs_arbiter_margin(0.9, threshold=1.0)


GATE = pose.MARGIN_THRESHOLD


def sufficient(entry, arbiter_available=True, margin_threshold=GATE,
               repose_arbiter=None):
    return pose.pose_is_sufficient(entry, arbiter_available, margin_threshold,
                                   repose_arbiter=repose_arbiter)


GEMINI = pose.arbiter_id("gemini", None)
GLM = pose.arbiter_id("glm", None)


def test_geometry_only_pose_is_a_miss():
    # margin is None exactly when the ensemble did not run: one old
    # geometry-only pass must not pin the pose, so this run re-resolves the
    # entry — in an arbiterless run too, since the ensemble is what upgrades it
    geo = {"up": [0, 0, 1], "confidence": 0.4, "source": "geometry", "margin": None}
    assert not sufficient(geo)
    assert not sufficient(geo, arbiter_available=False)


def test_full_run_poses_stay_cached():
    # geometry-with-margin means the ensemble ran and agreed with geometry
    assert sufficient({"source": "geometry", "margin": 0.62})
    assert sufficient({"source": "siglip", "margin": 0.51})
    # a VLM answer outranks the ensemble whichever gate escalated it, so a
    # geometry-gated arbiter call from an old --no-up-ensemble run is not
    # re-bought
    assert sufficient({"source": "vlm", "margin": None})


def test_the_missing_escalation_is_a_miss_only_where_it_could_happen():
    """C4, the four-state read (docs/archive/tri-state-pass-2.md, 2026-08-21).

    `false` and **absent** both mean "the escalation the margin asked for did
    not happen", and both are misses — but only in a run that could actually
    do something about it. Two conditions, each closing a marker-losing hole:

    * no arbiter -> hit. The laundering bug: an `off` run re-rendered the
      marked model, re-resolved it with no gate and recorded the key absent,
      erasing the marker. Production runs `off`, so this destroyed them
      routinely.
    * margin above *this run's* gate -> hit. A threshold change must not
      launder markers either, and an entry the gate would not escalate is
      owed no call."""
    for marked in ({"source": "siglip", "margin": 0.2, "arbitrated": False},
                   {"source": "siglip", "margin": 0.2}):          # absent
        assert not sufficient(marked)                             # re-ask
        assert sufficient(marked, arbiter_available=False)        # cannot ask
        assert sufficient(marked, margin_threshold=0.1)           # not owed
    # above the gate, the two conditions agree with each other
    assert sufficient({"source": "siglip", "margin": 0.61})


def test_a_settled_entry_is_never_re_asked():
    """`true` and `"rejected"` are the two settled states: asked and answered,
    or asked and judged. Neither is worth a second call, whatever this run's
    gate says — and `"rejected"` must not read as settled by truthiness alone,
    which is why readers compare explicitly."""
    for state in (True, "rejected"):
        assert sufficient({"source": "geometry", "margin": 0.2,
                           "arbitrated": state})
        # ...but a settled entry with no margin is still a geometry-only pass
        assert not sufficient({"source": "geometry", "margin": None,
                               "arbitrated": state})
    # and a vlm answer is sufficient however the flag reads — it moved the pose
    assert sufficient({"source": "vlm", "margin": 0.2, "arbitrated": False})


def test_repose_re_opens_only_what_a_different_arbiter_judged():
    """`--repose` (2026-08-31), per-entry provenance. A run that degraded to
    GLM answers +3 -> 41/44 where gemini is +4 -> 42/44 (LEARNINGS,
    2026-08-30); this is how a later gemini run buys that difference for the
    glm-stamped entries alone, without re-posing the collection."""
    judged = {"source": "geometry", "margin": 0.2, "arbitrated": True,
              "arbiter": GLM}
    assert sufficient(judged)                              # flag off: settled
    assert sufficient(judged, repose_arbiter=GLM)          # the same judge
    assert not sufficient(judged, repose_arbiter=GEMINI)   # a different one
    # the gate is not the question here: an entry far above this run's
    # threshold is re-judged all the same, because what is being re-opened is
    # the judgment, not the escalation that bought it
    assert not sufficient(dict(judged, margin=1.9), repose_arbiter=GEMINI)
    # and an answer the other arbiter MOVED is the most valuable re-buy of
    # all, so `source == "vlm"` must not shortcut past the check
    assert not sufficient(dict(judged, source="vlm"), repose_arbiter=GEMINI)


def test_repose_re_arbitrates_and_does_not_re_pose():
    """It re-opens judgments; a geometry or ensemble answer nobody judged is
    exactly as sufficient as it was. `false` and absent keep the gate rules
    above and gain nothing from this flag."""
    for unjudged in ({"source": "siglip", "margin": 0.61},
                     {"source": "siglip", "margin": 0.61, "arbitrated": False}):
        assert sufficient(unjudged, repose_arbiter=GEMINI)


def test_repose_re_opens_a_rejection_only_under_a_different_judge():
    """The correction `--repose` carries: `"rejected"` is one API's verdict on
    one request, not a fact about the model — GLM refusing a sheet says
    nothing about whether gemini will. Under the *same* arbiter it stays as
    permanent as it has always been, and the equality check is what holds
    that line."""
    rejected = {"source": "geometry", "margin": 0.2, "arbitrated": "rejected",
                "arbiter": GLM}
    assert sufficient(rejected)                             # flag off
    assert sufficient(rejected, repose_arbiter=GLM)         # same judge: final
    assert not sufficient(rejected, repose_arbiter=GEMINI)  # another may answer


def test_repose_backfills_the_judgments_written_before_provenance():
    """`arbiter` shipped without a POSE_CACHE_VERSION bump — the same
    write-through introduction `arbitrated` had — so every judgment written
    before 2026-08-31 has the key absent. `None != <this run's id>` makes each
    one a miss, which is the backfill: they are re-bought once, and carry a
    stamp afterwards."""
    for state in (True, "rejected"):
        legacy = {"source": "geometry", "margin": 0.2, "arbitrated": state}
        assert sufficient(legacy)                             # flag off
        assert not sufficient(legacy, repose_arbiter=GEMINI)  # once, then done


def test_repose_still_needs_an_arbiter_to_re_judge_with():
    """C3 again: a run that cannot escalate must not re-render. Without this
    guard a `--repose` run whose arbiter probe failed would re-pose every
    judged entry and re-record it under no judge at all — the laundering bug
    with a flag on it. (`main` refuses the combination outright; the function
    holds the line anyway, because the breaker can revoke an arbiter mid-run.)"""
    judged = {"source": "geometry", "margin": 0.2, "arbitrated": True,
              "arbiter": GLM}
    assert sufficient(judged, arbiter_available=False, repose_arbiter=GEMINI)


def test_no_entry_is_never_sufficient():
    assert not sufficient(None)


def test_pose_is_sufficient_has_no_defaults():
    """The `Resolved.pose_changed` precedent: a default silently un-pins the
    W1 regression test, and every caller breaking loudly is the point."""
    with pytest.raises(TypeError):
        pose.pose_is_sufficient({"source": "siglip", "margin": 0.2})


def test_file_identity_changes_with_mtime_and_size(tmp_path):
    f = tmp_path / "a.stl"
    f.write_text("x")
    first = pose.file_identity(f, tmp_path)
    assert "a.stl" in first
    f.write_text("xy")
    assert pose.file_identity(f, tmp_path) != first


def test_embed_cache_token_is_the_up_vector():
    # review P2.3-B: only `up` changes the pixels, so `up` IS the token —
    # source is not render identity
    assert pose.embed_cache_token(
        {"up": [0.0, 0.0, 1.0], "source": "geometry"}, "auto") == "0,0,1"
    assert pose.embed_cache_token(
        {"up": [0.0, 1.0, 0.0], "source": "vlm"}, "auto") == "0,1,0"
    # a forced axis and a geometry answer that agree render identical pixels;
    # the old elision filed them under two keys, now they share one
    assert pose.embed_cache_token(None, "z") == \
        pose.embed_cache_token({"up": [0.0, 0.0, 1.0], "source": "geometry"}, "auto")
    assert pose.embed_cache_token(None, "y") == "0,1,0"
    # no pose yet under auto: nothing is cached under any key
    assert pose.embed_cache_token(None, "auto") == "unresolved"


def test_the_loader_drops_a_legacy_bare_int_front_view(tmp_path):
    """The last legacy shape, and where it is answered (docs/cache-rebuild.md
    §3).

    `Pose.from_cache` used to absorb it. It no longer does — `dict(0)` raises —
    and the shape clears the version test, because front_view became
    per-config keyed *after* the v4 bump. So the loader is what such an entry
    cannot get past, by the same rule it already applies to non-dicts and stale
    versions.

    Dropping costs a re-pose, which is why it was priced rather than assumed:
    53 of embed-cache512's 3540 entries, in the cache being rebuilt that night,
    and 0 of embed-cache-test's 2508. Repairing the entry in place — keeping
    the pose, popping the index — was the alternative while embed-cache3 still
    existed and was nearly all bare ints; deleting that cache made the honest
    version affordable."""
    legacy = {"up": [0.0, 0.0, 1.0], "confidence": 0.17, "source": "geometry",
              "margin": 1.6489, "v": pose.POSE_CACHE_VERSION, "front_view": 0}
    keyed = dict(legacy, front_view={"8v-e20,-20": 5})
    pose.save_pose_cache(tmp_path, {"legacy": legacy, "keyed": keyed})
    got = pose.load_pose_cache(tmp_path)

    assert set(got) == {"keyed"}                            # dropped, not repaired
    assert got["keyed"]["front_view"] == {"8v-e20,-20": 5}  # a dict is untouched

    # and what survives the loader is exactly what a run can construct, which
    # is the requirement the drop exists to meet
    assert pose.Pose.from_cache(got["keyed"]).front_view == {"8v-e20,-20": 5}
    assert pose.front_view(got["keyed"], "8v-e20,-20") == 5


def test_the_loader_drops_a_judgment_that_records_no_margin(tmp_path):
    """The shape the contract cannot process (adversarial review, 2026-08-31):
    a judgment — `arbitrated` true or `"rejected"` — on a non-`vlm` source
    with `margin: None`. The two halves deadlock. `pose_is_sufficient`'s
    margin clause calls it insufficient every run (pinned by
    `test_a_settled_entry_is_never_re_asked`), so `route` re-poses and
    re-renders it every run; `Done.record_pose`'s guard refuses every
    falsy-`arbitrated` record over a stored judgment, so the re-resolution can
    never heal it. Nothing converges and nothing writes: the model re-renders
    forever.

    No production writer emits it — `Poser._fold` stamps a judgment only onto
    a pose that parked, and parking runs `needs_arbiter_margin`, which
    compares the margin against a float — so, like the bare-int `front_view`,
    it arrives only from a hand-edited or foreign pose-cache.json, and the
    loader is where such a shape stops.

    Three neighbours it must not take with it: a judgment *with* a margin is
    the ordinary settled entry; a margin-less entry with *no* judgment is the
    geometry-only pass the ensemble upgrades in place, whether it carries C3's
    `arbitrated: false` marker or no claim at all; and `source == "vlm"` is
    sufficient whatever its margin, so it never re-opens and never loops."""
    base = {"up": [0, 0, 1], "confidence": 0.5, "source": "geometry",
            "v": pose.POSE_CACHE_VERSION}
    pose.save_pose_cache(tmp_path, {
        "loop-true": dict(base, margin=None, arbitrated=True),
        "loop-rejected": dict(base, margin=None, arbitrated="rejected"),
        "judged": dict(base, margin=0.2, arbitrated=True),
        "geometry-only": dict(base, margin=None),
        "marked": dict(base, margin=None, arbitrated=False),
        "vlm": dict(base, source="vlm", margin=None, arbitrated=True)})
    got = pose.load_pose_cache(tmp_path)
    assert set(got) == {"judged", "geometry-only", "marked", "vlm"}

    # the half that lives in this module, stated where the drop is: without
    # the drop this entry is a miss in every run, forever
    assert not pose.pose_is_sufficient(dict(base, margin=None, arbitrated=True),
                                       True, pose.MARGIN_THRESHOLD)


def test_the_loader_admits_only_what_route_can_process(tmp_path):
    """`_readable`, and the four shapes that got past the accreted clauses it
    replaced (adversarial review pass 3, 2026-08-31).

    Each one passed `pose_is_sufficient` — or crashed *inside* it — and then
    raised out of `Pose.from_cache`, which `cache_checker.route` calls with no
    guard. `route` raising is the driver's J3 boundary, so every one of these
    became a `RENDER_ERROR` row for that file in **every** run: never
    resolved, never re-posed, never healed, and the CSV blaming the mesh.

    The two the version and deadlock clauses could never have caught are the
    reason this is one predicate instead of a fourth clause: a `vlm` entry
    with the `margin` key missing is a *hit* one line before sufficiency looks
    at `margin` at all, and an entry with no `source` raises `KeyError` inside
    sufficiency itself, before `from_cache` is even reached. Both are
    `from_cache` accesses; neither is expressible as "the shape sufficiency
    would reject".

    The four survivors are the whole live schema, and each is here because
    tightening a clause would take it: C3's `arbitrated: false` marker and the
    geometry-only pass both carry `margin: None` (present, null — which is why
    the requirement is the *key*, not a value), a judged entry carries a
    margin, and a `vlm` entry is sufficient whatever its margin does."""
    # margin 0.9 clears MARGIN_THRESHOLD: every crasher below has to be
    # *sufficient* before it can reach `from_cache` and raise there
    ok = {"up": [0.0, 0.0, 1.0], "confidence": 0.5, "source": "geometry",
          "margin": 0.9, "v": pose.POSE_CACHE_VERSION}
    crashers = {
        # sufficient on its source alone, one line before `margin` is read
        "vlm-no-margin-key": {k: v for k, v in
                              dict(ok, source="vlm").items() if k != "margin"},
        "no-up": {k: v for k, v in ok.items() if k != "up"},
        # a judgment with a margin: settled, sufficient — and `up` is null
        "null-up-judged": dict(ok, up=None, arbitrated=True),
        "no-source": {k: v for k, v in ok.items() if k != "source"},
    }
    survivors = {
        "marked": dict(ok, margin=None, arbitrated=False),   # C3's marker
        "geometry-only": dict(ok, margin=None),
        "judged": dict(ok, arbitrated=True, arbiter="gemini/g"),
        "vlm": dict(ok, source="vlm", margin=None),
    }

    # first: these really do crash the pair, or the drop is pinning nothing
    for name, entry in crashers.items():
        with pytest.raises((KeyError, TypeError)):
            if pose.pose_is_sufficient(entry, True, pose.MARGIN_THRESHOLD):
                pose.Pose.from_cache(entry)
            else:                       # a miss for another reason would make
                raise AssertionError(   # the raises() above pass vacuously
                    f"{name} was a miss, not a crash — re-pick the fixture")

    pose.save_pose_cache(tmp_path, {**crashers, **survivors})
    got = pose.load_pose_cache(tmp_path)
    assert set(got) == set(survivors)
    # ...and everything admitted really is constructible, which is the whole
    # claim the predicate makes
    for entry in got.values():
        assert pose.Pose.from_cache(entry).v == pose.POSE_CACHE_VERSION


def test_the_loader_admits_only_well_typed_scalars(tmp_path):
    """The three scalar clauses (adversarial review pass 4, 2026-08-31), by
    the same derivation as the rest of `_readable`: each is an access
    `Pose.from_cache` or `pose_is_sufficient` actually makes.

    Two of them are the pass-3 failure again, one field over. A
    `confidence: null` crashes `from_cache`'s
    `float(d.get("confidence", 0.0))`; a string `margin` crashes
    `needs_arbiter_margin`'s `margin < threshold`, which is inside
    *sufficiency*, so the check meant to protect the constructor is once more
    the thing that raises. Either way `route` raises with no guard, the
    driver's J3 boundary turns it into a `RENDER_ERROR` row for that file in
    **every** run, and nothing ever re-poses it. `confidence: null` is not
    hypothetical: it is the hand-edit `collection.pose_of`'s belt was written
    for.

    The third is not a crash but an ambiguity, and it is why the drop is
    strict rather than truthy: a hand-edited `1` is `== True`, so
    `pose_is_sufficient`'s `in (True, "rejected")` reads it as a judgment
    while `Done.record_pose`'s refusals, which test `was is True`, do not.
    The same entry then lands in different cells of that truth table
    depending on which reader is looking at it; dropping it at the door is
    what keeps those rows exhaustive over what the loader admits. `"true"` is
    the same drop from the other side — `arbitrated` is a closed four-state
    enum, and a string that is not `"rejected"` is not one of the four.

    The survivors are the live schema: `confidence` absent (the `.get`
    default is the access), a real one, an *integer* margin — JSON writes a
    whole float back as `1` — C3's `arbitrated: false` marker with its null
    margin, and each of the four legal `arbitrated` states."""
    ok = {"up": [0.0, 0.0, 1.0], "confidence": 0.5, "source": "geometry",
          "margin": 0.9, "v": pose.POSE_CACHE_VERSION}
    # margin 0.9 clears MARGIN_THRESHOLD, so each of these is *sufficient*
    # first and reaches the access that raises
    crashers = {
        "confidence-null": dict(ok, confidence=None),
        "confidence-str": dict(ok, confidence="high"),
        "margin-str": dict(ok, margin="0.9"),
    }
    dropped = dict(crashers, **{
        # no crash: a type the schema does not have, admitted by one reader's
        # test and refused by another's
        "arbitrated-1": dict(ok, margin=0.2, arbitrated=1),
        "arbitrated-true-str": dict(ok, margin=0.2, arbitrated="true"),
        # the clause is a type test, not a parse: `float("0.5")` would in fact
        # succeed, and the entry goes anyway rather than leaving two readers
        # to disagree about whether a string is a number
        "confidence-numeric-str": dict(ok, confidence="0.5"),
    })
    kept = {
        "confidence-absent": {k: v for k, v in ok.items() if k != "confidence"},
        "confidence-real": dict(ok, confidence=0.7),
        "margin-int": dict(ok, margin=1),
        "marked": dict(ok, margin=None, arbitrated=False),   # C3's marker
        "arbitrated-absent": dict(ok),
        "arbitrated-true": dict(ok, margin=0.2, arbitrated=True),
        "arbitrated-false": dict(ok, arbitrated=False),
        "arbitrated-rejected": dict(ok, margin=0.2, arbitrated="rejected"),
    }

    # first: the crashers really do crash the pair, or the drop pins nothing
    for name, entry in crashers.items():
        with pytest.raises((TypeError, ValueError)):
            if pose.pose_is_sufficient(entry, True, pose.MARGIN_THRESHOLD):
                pose.Pose.from_cache(entry)
            else:                       # a miss for another reason would make
                raise AssertionError(   # the raises() above pass vacuously
                    f"{name} was a miss, not a crash — re-pick the fixture")

    # and the integer 1 really is read two ways by the two readers, which is
    # the whole reason `arbitrated` is admitted by identity and not by `in`
    one = dropped["arbitrated-1"]["arbitrated"]
    assert one in (True, "rejected")     # pose_is_sufficient calls it judged
    assert one is not True               # Done.record_pose's rows do not

    pose.save_pose_cache(tmp_path, {**dropped, **kept})
    got = pose.load_pose_cache(tmp_path)
    assert set(got) == set(kept)
    # what survives is processable by *both* halves of the contract, which is
    # the claim the predicate makes
    for entry in got.values():
        assert pose.Pose.from_cache(entry).v == pose.POSE_CACHE_VERSION
        assert pose.pose_is_sufficient(
            entry, True, pose.MARGIN_THRESHOLD) in (True, False)


def test_an_entry_below_the_current_version_never_reaches_from_cache(tmp_path):
    """`from_cache` reads `v` and `margin` straight out of the dict now, with
    no defaults (docs/cache-rebuild.md §3). What makes that safe is upstream,
    so pin it there rather than trusting the constructor: the loader drops
    anything not at POSE_CACHE_VERSION — including the unversioned entries the
    `v=0` default used to invent a version for — and `pose_is_sufficient` calls
    a missing margin a miss, so `cache_checker.route` re-resolves instead of
    constructing."""
    pose.save_pose_cache(tmp_path, {
        "old": {"up": [0, 0, 1], "source": "geometry", "margin": 0.9,
                "v": pose.READABLE_POSE_VERSIONS[0] - 1},
        "unversioned": {"up": [0, 0, 1], "source": "geometry", "margin": 0.9},
        "current": {"up": [0, 0, 1], "confidence": 0.5, "source": "geometry",
                    "margin": 0.9, "v": pose.POSE_CACHE_VERSION}})
    got = pose.load_pose_cache(tmp_path)
    assert set(got) == {"current"}
    assert pose.Pose.from_cache(got["current"]).v == pose.POSE_CACHE_VERSION

    # the geometry-only entry (no margin) is the other half: it survives the
    # loader and is a miss at the gate, so nothing constructs a Pose from it
    no_margin = {"up": [0, 0, 1], "confidence": 0.5, "source": "geometry",
                 "v": pose.POSE_CACHE_VERSION}
    assert pose.pose_is_sufficient(no_margin, True, pose.MARGIN_THRESHOLD) is False


def test_pose_to_cache_round_trips_a_real_entry():
    # the embed-cache2 shape (post-source-rename), all fields present
    entry = {"up": [0.0, 0.0, 1.0], "confidence": 0.17, "source": "geometry",
             "margin": 1.6512, "v": 4, "front_view": {"8v-e20,-20": 0}}
    assert pose.Pose.from_cache(entry).to_cache() == entry
    # `front_view` is omitted until a config has been resolved, so an entry
    # that has none round-trips without growing an empty dict
    bare = {k: v for k, v in entry.items() if k != "front_view"}
    assert pose.Pose.from_cache(bare).to_cache() == bare


def test_front_view_is_keyed_by_view_config():
    # an index cached at 8 views is out of range at 4, and silently wrong at
    # the same count with different elevations — so a config miss is a miss
    entry = {"front_view": {"8v-e20,-20": 6}}
    assert pose.front_view(entry, "8v-e20,-20") == 6
    assert pose.front_view(entry, "4v-e20") is None


def test_front_view_of_an_entry_with_none_cached():
    # the legacy bare int is not tested here any more: the loader drops those
    # entries before any caller sees one (test_the_loader_drops_a_legacy_bare_int_front_view),
    # which is what let this function drop its own isinstance guard
    assert pose.front_view({}, "8v-e20,-20") is None
    assert pose.front_view(None, "8v-e20,-20") is None


def test_front_view_index_picks_frontmost():
    front = np.array([[1.0, 0.0]])
    back = np.array([[0.0, 1.0]])
    views = np.array([[0.0, 1.0],    # back-facing
                      [0.7, 0.7],
                      [1.0, 0.0],    # front-facing
                      [0.7, 0.3]])
    assert pose.front_view_index(views, front, back) == 2


def test_front_prompts_defined():
    assert pose.FRONT_PROMPTS and pose.BACK_PROMPTS


def test_parse_tile_answer():
    assert pose.parse_tile_answer('{"tile": 3}', 6) == 2
    assert pose.parse_tile_answer('The answer is {"tile": 1}.', 6) == 0
    assert pose.parse_tile_answer('{"tile": 9}', 6) is None
    assert pose.parse_tile_answer('{"tile": 0}', 6) is None
    assert pose.parse_tile_answer("no json here", 6) is None
    assert pose.parse_tile_answer('{"tile": "two"}', 6) is None
    # bool subclasses int, so an unguarded isinstance answered tile 1 here
    assert pose.parse_tile_answer('{"tile": true}', 6) is None
    assert pose.parse_tile_answer('{"tile": false}', 6) is None


def test_arbiter_id_shapes():
    """The stamp `poser.Poser` writes and `classify_stls.main` compares
    against; they must agree byte for byte or `--repose` re-poses the whole
    collection every run."""
    assert pose.arbiter_id("gemini", None) == f"gemini/{pose.GEMINI_MODEL}"
    assert pose.arbiter_id("glm", None) == f"glm/{pose.GLM_MODEL}"
    assert pose.arbiter_id("glm", "org/m") == "glm/org/m"     # "/" in the half
    # `claude` has no model id: the bare backend, not a model called "None"
    assert pose.arbiter_id("claude", None) == "claude"
    assert pose.arbiter_id(None, None) is None


def test_make_contact_sheet_grid():
    tiles = [Image.new("RGB", (512, 512), "gray") for _ in range(6)]
    sheet = pose.make_contact_sheet(tiles, thumb=100, cols=3)
    assert sheet.size == (300, 200)  # 3x2 grid of 100px tiles


requires_ollama = pytest.mark.skipif(not pose.ollama_available(),
                                     reason="ollama not running")


def test_importing_pose_does_not_import_torch_or_src_peers():
    """The import-rule table's leaf rule (interfaces.md): `pose` must not
    import torch or any other src/ module — it is the leaf both sides of the
    process boundary import, so a back-import would make it a peer and a
    torch import would hand the render child VRAM/startup cost for nothing.
    `src.identity` is the table's one sanctioned dependency (the leaf below
    the leaf). Mirrors test_messages.py's I8 guard: fresh interpreter, then
    inspect sys.modules.

    **open3d counts too**, and did not until review caught the gap
    (2026-08-19): everything here is pure numpy, `up_axis_scores` included, and
    without this clause that rested on a manual check nobody would rerun."""
    allowed = "{'src', 'src.pose', 'src.identity'}"
    code = ("import sys; from src import pose; "
            "bad = [k for k in sys.modules if k in ('torch', 'open3d') "
            "or k.startswith(('torch.', 'open3d.'))]; "
            "bad += [k for k in sys.modules if (k == 'src' "
            f"or k.startswith('src.')) and k not in {allowed}]; "
            "print(', '.join(bad)); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"forbidden imports: {r.stdout}\n{r.stderr}"


@requires_ollama
def test_ask_vlm_up_live_transport(tmp_path):
    # exercises the real request/parse path; semantic quality isn't asserted,
    # and a missing/unpulled model must degrade to None, never raise
    tiles = [Image.new("RGB", (64, 64), "gray") for _ in range(6)]
    idx = pose.ask_vlm_up(tiles, "ollama", tmp_path)
    assert idx is None or 0 <= idx < 6
