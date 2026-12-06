"""Device vs server landmarks (asl_server.compare) and POST /v1/debug/compare. Stub extractor."""

import io

import numpy as np
import pytest
from helpers import jpeg, meta_part
from PIL import Image
from test_debug_view import RecordingViewer, app
from test_session_landmarks import as_frames

from asl_ml import landmarks
from asl_ml.landmarks import part_slice
from asl_server.compare import compare
from asl_server.inference import StubLandmarkExtractor


def frames_with(n: int, x: float, hand: str | None = "right_hand"):
    lm = landmarks.empty(n)
    lm.t_ms[:] = np.arange(n) * 66
    lm.xyz[:, part_slice("pose")] = [x, 0.5, 0.0]
    lm.pose_visibility[:] = 1.0
    if hand:
        lm.xyz[:, part_slice(hand)] = [x, 0.4, 0.0]
    return lm


def test_identical_landmarks_are_zero_apart_and_agree():
    server = frames_with(10, 0.5)

    c = compare(server, frames_with(10, 0.5))

    assert c.distance == {"pose": 0.0, "left_hand": None, "right_hand": 0.0}
    assert c.hand_agreement == 1.0
    assert (c.hands_ratio_server, c.hands_ratio_device) == (1.0, 1.0)


def test_distance_is_in_normalized_image_units():
    c = compare(frames_with(10, 0.5), frames_with(10, 0.6))

    assert c.distance["pose"] == pytest.approx(0.1)
    assert c.distance["right_hand"] == pytest.approx(0.1)


def test_a_hand_only_one_side_found_counts_against_agreement():
    c = compare(frames_with(10, 0.5), frames_with(10, 0.5, hand=None))

    assert c.distance["right_hand"] is None
    assert c.hand_agreement == 0.5  # right hand disagrees, left hand (absent in both) agrees
    assert (c.hands_ratio_server, c.hands_ratio_device) == (1.0, 0.0)


def compare_request(colors, device_x_shift=0.0, **meta):
    images = [Image.open(io.BytesIO(jpeg(c))) for c in colors]
    lm = StubLandmarkExtractor().extract(images, [i * 66 for i in range(len(colors))])
    lm.xyz[..., 0] += device_x_shift
    files = [
        *meta_part(client_landmarks=as_frames(lm), client_request_id="c-9", **meta).items(),
        *[("frames", (f"f{i}.jpg", jpeg(c), "image/jpeg")) for i, c in enumerate(colors)],
    ]
    return files


COLORS = [(100 + 5 * i,) * 3 for i in range(12)]


def test_compare_route_classifies_both_and_shows_both(tmp_path):
    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)

    r = c.post("/v1/debug/compare", files=compare_request(COLORS, device_x_shift=0.05))

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["frames"] == 12 and body["client_request_id"] == "c-9"
    assert body["distance"]["pose"] == pytest.approx(0.05, abs=1e-4)
    assert body["hand_agreement"] == 1.0
    assert body["server"]["status"] in ("recognized", "low_confidence")
    assert body["from_client_landmarks"]["predictions"]
    ((p, _),) = viewer.payloads
    assert len(p.trace.images) == 12 and p.device_landmarks is not None


def test_compare_needs_one_landmark_frame_per_jpeg(tmp_path):
    files = compare_request(COLORS)
    c = app(tmp_path)

    r = c.post("/v1/debug/compare", files=files[:-1])  # one JPEG fewer than landmark frames

    assert r.status_code == 400 and r.json()["code"] == "bad_request"
