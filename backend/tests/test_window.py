"""Window sessions: push-to-recognize with upload during capture. Stub extractor."""

import json

from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, MOVING, jpeg, stream_chunk

from asl_server.main import create_app

WINDOW = {"source": "mock", "fps": 15, "mode": "window", "client_session_id": "app-1"}
COLORS = [(100 + 5 * i, 100 + 5 * i, 100 + 5 * i) for i in range(16)]  # a different x each frame


def open_window(client, **extra) -> str:
    r = client.post("/v1/sessions", json={**WINDOW, **extra})
    assert r.status_code == 201, r.text
    assert r.json()["mode"] == "window"
    return r.json()["session_id"]


def chunk(client, sid, seq, colors, start_ms):
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(seq, colors, start_ms))
    assert r.status_code == 200, r.text
    return r.json()


def finish(client, sid, seq, colors, start_ms):
    return client.post(f"/v1/sessions/{sid}/recognize", files=stream_chunk(seq, colors, start_ms))


def push_frames(client, colors):
    ts = [i * 66 for i in range(len(colors))]
    meta = {"source": "mock", "fps": 15, "frame_timestamps_ms": ts}
    files = [("meta", (None, json.dumps(meta), "application/json"))]
    files += [("frames", (f"f{i}.jpg", jpeg(c), "image/jpeg")) for i, c in enumerate(colors)]
    return client.post("/v1/recognize/frames", files=files)


def test_a_window_sent_in_chunks_gives_the_one_request_result(client):
    sid = open_window(client)

    body = chunk(client, sid, 0, COLORS[:6], 0)
    chunk(client, sid, 1, COLORS[6:12], 6 * 66)
    windowed = finish(client, sid, 2, COLORS[12:], 12 * 66)

    assert body["segments"] == [] and body["signing"] is False
    assert windowed.status_code == 200, windowed.text
    whole = push_frames(client, COLORS).json()
    keys = ("status", "predictions", "speak_text", "hands_detected_ratio")
    assert {k: windowed.json()[k] for k in keys} == {k: whole[k] for k in keys}


def test_finish_ends_the_window_and_delete_cancels_it(client):
    sid = open_window(client)
    chunk(client, sid, 0, COLORS[:8], 0)
    assert finish(client, sid, 1, [], 0).status_code == 200
    assert finish(client, sid, 1, [], 0).status_code == 404

    sid = open_window(client)
    chunk(client, sid, 0, COLORS[:8], 0)
    assert client.delete(f"/v1/sessions/{sid}").json()["segments"] == []
    assert finish(client, sid, 1, [], 0).status_code == 404


def test_a_window_needs_eight_frames_in_total(client):
    sid = open_window(client)
    chunk(client, sid, 0, COLORS[:4], 0)

    r = finish(client, sid, 1, COLORS[4:7], 4 * 66)

    assert r.status_code == 400 and "at least 8" in r.json()["message"]


def test_a_repeated_chunk_is_counted_once(client):
    sid = open_window(client)
    chunk(client, sid, 0, COLORS[:8], 0)
    chunk(client, sid, 0, COLORS[:8], 0)

    r = finish(client, sid, 1, COLORS[8:], 8 * 66)

    assert r.json()["predictions"] == push_frames(client, COLORS).json()["predictions"]


def test_window_landmarks_are_stored_only_when_asked(tmp_path):
    store = tmp_path / "store"
    client = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t.jsonl",
            landmarks="stub",
            landmark_store=store,
        )
    )
    sid = open_window(client)
    assert finish(client, sid, 0, MOVING * 5, 0).status_code == 200
    assert not store.exists() or not any(store.rglob("*.npz"))

    sid = open_window(client, store_landmarks=True)
    assert finish(client, sid, 0, MOVING * 5, 0).status_code == 200
    assert len(list(store.rglob("*.npz"))) == 1


class CountingExtractor:
    """Stub landmarks; counts the trackers it hands out and how many were closed."""

    def __init__(self, inner):
        self.inner, self.opened, self.closed = inner, 0, 0

    def extract(self, images, timestamps_ms):
        return self.inner.extract(images, timestamps_ms)

    def tracker(self):
        self.opened += 1
        return self

    def close(self):
        self.closed += 1


def test_every_window_releases_its_tracker(client):
    svc = client.app.state.sessions.service
    svc.extractor = spy = CountingExtractor(svc.extractor)
    mgr = client.app.state.sessions
    now = [1000.0]
    mgr.clock = lambda: now[0]

    finish(client, open_window(client), 0, COLORS[:8], 0)  # finished
    client.delete(f"/v1/sessions/{open_window(client)}")  # cancelled
    open_window(client)
    now[0] += 11  # idle past idle_timeout_s: removed by the sweep on the next create
    open_window(client)

    assert (spy.opened, spy.closed) == (4, 3)
