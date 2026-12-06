"""Sessions fed with device landmarks (POST /v1/sessions/{id}/landmarks). Stub extractor."""

import io

import numpy as np
from helpers import BLACK, MOVING, STILL, jpeg, stream_chunk
from PIL import Image
from test_stream import CFG

from asl_ml.landmarks import Landmarks, part_slice
from asl_server.inference import StubLandmarkExtractor


def as_frames(lm: Landmarks) -> list[dict]:
    """API LandmarkFrames for these landmarks (missing parts as null)."""
    out = []
    for i in range(len(lm)):
        frame = {"t_ms": int(lm.t_ms[i])}
        pose = lm.xyz[i, part_slice("pose")]
        frame["pose"] = [
            [*p, v] for p, v in zip(pose.tolist(), lm.pose_visibility[i].tolist(), strict=True)
        ]
        for part in ("left_hand", "right_hand"):
            pts = lm.xyz[i, part_slice(part)]
            frame[part] = None if np.isnan(pts).all() else pts.tolist()
        out.append(frame)
    return out


def device_landmarks(colors, start_ms=0, step=66):
    """What a device would send for these synthetic frames (the stub's landmarks)."""
    images = [Image.open(io.BytesIO(jpeg(c))) for c in colors]
    ts = [start_ms + i * step for i in range(len(colors))]
    return as_frames(StubLandmarkExtractor().extract(images, ts))


def open_session(client, **extra) -> str:
    client.app.state.sessions.segmenter_config = CFG
    r = client.post("/v1/sessions", json={"source": "mock", "fps": 15, **extra})
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def send_landmarks(client, sid, seq, colors, start_ms):
    body = {"seq": seq, "fps": 15, "frames": device_landmarks(colors, start_ms)}
    return client.post(f"/v1/sessions/{sid}/landmarks", json=body)


def send_frames(client, sid, seq, colors, start_ms):
    return client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(seq, colors, start_ms))


SIGN = [([STILL] * 10 + MOVING * 10, 0), (MOVING * 2 + [BLACK] * 20, 30 * 66)]
KEYS = ("status", "predictions", "speak_text", "hands_detected_ratio")


def test_a_sign_sent_as_landmarks_is_found_like_the_same_frames(model_with_threshold):
    client = model_with_threshold(0.0)
    by_frames, by_landmarks = open_session(client), open_session(client)

    for seq, (colors, start) in enumerate(SIGN):
        framed = send_frames(client, by_frames, seq, colors, start)
        landed = send_landmarks(client, by_landmarks, seq, colors, start)

    assert landed.status_code == 200, landed.text
    (seg,) = landed.json()["segments"]
    (want,) = framed.json()["segments"]
    keys = ("status", "predictions", "speak_text", "start_ms", "end_ms")
    assert {k: seg[k] for k in keys} == {k: want[k] for k in keys}


def test_a_window_of_landmarks_gives_the_landmarks_route_result(client):
    sid = open_session(client, mode="window")
    colors = [(100 + 5 * i,) * 3 for i in range(16)]

    send_landmarks(client, sid, 0, colors[:8], 0)
    send_landmarks(client, sid, 1, colors[8:], 8 * 66)
    windowed = client.post(
        f"/v1/sessions/{sid}/recognize",
        files=[
            ("meta", (None, '{"seq": 2, "fps": 15, "frame_timestamps_ms": []}', "application/json"))
        ],
    )

    assert windowed.status_code == 200, windowed.text
    body = {"source": "mock", "fps": 15, "frames": device_landmarks(colors)}
    whole = client.post("/v1/recognize/landmarks", json=body).json()
    assert {k: windowed.json()[k] for k in KEYS} == {k: whole[k] for k in KEYS}


def test_a_session_takes_frames_or_landmarks_not_both(client):
    sid = open_session(client)
    send_frames(client, sid, 0, MOVING * 4, 0)

    r = send_landmarks(client, sid, 1, MOVING * 4, 8 * 66)

    assert r.status_code == 400 and r.json()["code"] == "bad_request"
