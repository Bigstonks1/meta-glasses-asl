"""Aspect correction: frame shape no longer distorts landmark geometry (ASL_ASPECT_REF)."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, landmarks_body, meta_part
from PIL import Image
from test_debug_view import RecordingViewer

from asl_ml import landmarks
from asl_ml.preprocess import correct_aspect, parse_aspect
from asl_server.inference import RecognitionService
from asl_server.main import create_app


def test_parse_aspect():
    assert parse_aspect("4:3") == pytest.approx(4 / 3)
    assert parse_aspect("640x480") == pytest.approx(4 / 3)
    with pytest.raises(ValueError):
        parse_aspect("wide")


def _square_in_pixels(w: int, h: int) -> landmarks.Landmarks:
    """A 100x100 px square drawn on a w x h frame, in MediaPipe's per-axis fractions."""
    lm = landmarks.empty(1)
    px = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32) + 50
    lm.xyz[0, :4, 0] = px[:, 0] / w
    lm.xyz[0, :4, 1] = px[:, 1] / h
    lm.xyz[0, :4, 2] = 0
    return lm


def _height_over_width(lm):
    xy = lm.xyz[0, :4, :2]
    return float(np.ptp(xy[:, 1]) / np.ptp(xy[:, 0]))


def test_same_shape_looks_the_same_from_any_frame():
    ref = parse_aspect("4:3")
    train = _height_over_width(_square_in_pixels(640, 480))  # what the model learned
    raw = _height_over_width(_square_in_pixels(360, 640))
    fixed = _height_over_width(correct_aspect(_square_in_pixels(360, 640), 360, 640, ref))
    assert raw == pytest.approx(train / 2.37, rel=0.01)  # the mismatch: ~2.4x squashed
    assert fixed == pytest.approx(train)


def test_reference_shape_is_untouched():
    lm = _square_in_pixels(640, 480)
    assert correct_aspect(lm, 640, 480, 4 / 3) is lm


def _jpeg(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 80, 40)).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _model_input(tmp_path, aspect_ref, w=36, h=64):
    viewer = RecordingViewer()
    c = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t" / "latency.jsonl",
            landmarks="stub",
            debug_viewer=viewer,
            aspect_ref=aspect_ref,
        )
    )
    blob = _jpeg(w, h)
    files = [
        *meta_part(client_request_id="c-1").items(),
        *[("frames", (f"f{i}.jpg", blob, "image/jpeg")) for i in range(12)],
    ]
    assert c.post("/v1/recognize/frames", files=files).status_code == 200
    trace = viewer.payloads[-1][0].trace
    return trace.model_input, trace.landmarks


def test_server_corrects_model_input_only_when_enabled(tmp_path, monkeypatch):
    monkeypatch.delenv("ASL_ASPECT_REF", raising=False)
    off, lm_off = _model_input(tmp_path, "")
    on, lm_on = _model_input(tmp_path, "4:3")
    assert not np.allclose(off, on)
    np.testing.assert_array_equal(lm_off.xyz, lm_on.xyz)  # overlay landmarks stay raw
    same, _ = _model_input(tmp_path, "4:3", w=64, h=48)  # a 4:3 frame needs no correction
    plain, _ = _model_input(tmp_path, "", w=64, h=48)
    np.testing.assert_array_equal(same, plain)


def test_landmarks_route_corrects_with_source_resolution(tmp_path, monkeypatch):
    seen = []
    real = RecognitionService._classify

    def spy(self, lm, *args, **kwargs):
        seen.append(lm.xyz.copy())
        return real(self, lm, *args, **kwargs)

    monkeypatch.setattr(RecognitionService, "_classify", spy)
    c = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "latency.jsonl",
            landmarks="stub",
            aspect_ref="4:3",
        )
    )
    for extra in ({}, {"source_resolution": [360, 640]}, {"source_resolution": [640, 480]}):
        r = c.post("/v1/recognize/landmarks", json=landmarks_body(x=0.3, **extra))
        assert r.status_code == 200
    plain, portrait, reference = seen
    assert not np.allclose(plain, portrait, equal_nan=True)
    np.testing.assert_array_equal(plain, reference)
