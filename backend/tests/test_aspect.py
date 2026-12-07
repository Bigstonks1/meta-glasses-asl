"""Aspect correction: frame shape no longer distorts landmark geometry (ASL_ASPECT_REF)."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, landmarks_body, meta_part
from PIL import Image
from test_debug_view import RecordingViewer

from asl_ml import landmarks
from asl_ml.aspect_eval import hand_frame_ratio, portrait_window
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


# Portrait window (aspect_eval Part D) on synthetic landmarks.

HAND = landmarks.part_slice("right_hand")
POSE = landmarks.PARTS["pose"][0]


def _clip(hand_x, t=3, shoulder_mid=0.5):
    """t frames: shoulders around shoulder_mid, face points, right hand at the given x values."""
    lm = landmarks.empty(t)
    lm.xyz[:, :468] = 0.5
    lm.xyz[:, POSE : POSE + 33] = 0.5
    lm.xyz[:, POSE + 11, 0] = shoulder_mid - 0.1
    lm.xyz[:, POSE + 12, 0] = shoulder_mid + 0.1
    lm.xyz[:, HAND, :] = 0.5
    lm.xyz[:, HAND, 0] = np.asarray(hand_x, np.float32)
    return lm


def _window(lm, hand_out=0.5, offset=0.0, seed=0):
    # 9:16 from 4:3: window width 0.421875 of the frame, centred on the shoulders
    return portrait_window(lm, 4 / 3, 9 / 16, hand_out, offset, np.random.default_rng(seed))


def _hand_kept(lm):
    return np.isfinite(lm.xyz[:, HAND, 0]).all(axis=1)


def test_window_keeps_hand_inside():
    assert _hand_kept(_window(_clip(np.full(21, 0.55)))).all()


def test_window_drops_hand_mostly_outside():
    assert not _hand_kept(_window(_clip(np.full(21, 0.95)))).any()


def test_window_hand_out_threshold():
    ten_out = np.r_[np.full(10, 0.95), np.full(11, 0.5)]  # 10/21 = 0.476 outside
    eleven_out = np.r_[np.full(11, 0.95), np.full(10, 0.5)]  # 11/21 = 0.524 outside
    assert _hand_kept(_window(_clip(ten_out))).all()
    assert not _hand_kept(_window(_clip(eleven_out))).any()
    assert _hand_kept(_window(_clip(eleven_out), hand_out=0.6)).all()


def test_window_leaves_missing_hand_missing_and_other_parts_untouched():
    lm = _clip(np.full(21, 0.95))
    lm.xyz[1, HAND] = np.nan
    out = _window(lm)
    assert np.isnan(out.xyz[:, HAND]).all()
    np.testing.assert_array_equal(out.xyz[:, :468], lm.xyz[:, :468])  # face
    np.testing.assert_array_equal(out.xyz[:, POSE : POSE + 33], lm.xyz[:, POSE : POSE + 33])
    left = landmarks.part_slice("left_hand")
    np.testing.assert_array_equal(out.xyz[:, left], lm.xyz[:, left])  # already NaN, stays NaN
    assert np.isnan(lm.xyz[1, HAND]).all() and np.isfinite(lm.xyz[0, HAND]).all()  # input intact


def test_window_without_pose_is_centred():
    lm = _clip(np.full(21, 0.29), shoulder_mid=0.9)  # 0.29 is inside a 0.5-centred window
    assert not _hand_kept(_window(lm)).any()  # centred on the shoulders at 0.9: outside
    lm.xyz[:, POSE : POSE + 33] = np.nan
    assert _hand_kept(_window(lm)).all()
    edge = _clip(np.full(21, 0.28))  # 0.5 - 0.421875 / 2 = 0.289: just outside
    edge.xyz[:, POSE : POSE + 33] = np.nan
    assert not _hand_kept(_window(edge)).any()


def test_window_same_seed_same_result():
    xs = np.linspace(0.6, 0.75, 21)  # straddles the right edge (0.711) for some offsets
    a = _window(_clip(xs), offset=0.5, seed=7)
    b = _window(_clip(xs), offset=0.5, seed=7)
    np.testing.assert_array_equal(a.xyz, b.xyz)
    kept = {bool(_hand_kept(_window(_clip(xs), offset=0.5, seed=s))[0]) for s in range(20)}
    assert kept == {True, False}  # the seeded offset does move the window


def test_hand_frame_ratio():
    lm = _clip(np.full(21, 0.5), t=4)
    lm.xyz[2:, HAND] = np.nan
    assert hand_frame_ratio([lm, _clip(np.full(21, 0.5), t=4)]) == pytest.approx(6 / 8)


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
