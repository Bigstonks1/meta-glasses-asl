"""ASL_DEBUG_VIEW: off by default, non-blocking replace-latest hand-off, nothing on disk.

A fake display stands in for the OpenCV window, so no GUI ever opens here.
"""

import os
import threading
import time

import numpy as np
from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, frames_files, landmarks_body, meta_part, stream_chunk

from asl_server import debug_view
from asl_server.debug_view import DebugViewer
from asl_server.main import create_app

THREAD = "glasssign-debug-view"


class FakeDisplay:
    def __init__(self, keys=()):
        self.shown: list[np.ndarray] = []
        self.keys = list(keys)
        self.closes = 0
        self.first = threading.Event()

    def show(self, img):
        self.shown.append(img)
        self.first.set()

    def wait_key(self, ms):
        return ord(self.keys.pop(0)) if self.keys else 0xFF

    def closed(self):
        return False

    def close(self):
        self.closes += 1


class RecordingViewer(DebugViewer):
    """Collects payloads instead of running a display thread."""

    def __init__(self):
        super().__init__(display=FakeDisplay())
        self.payloads = []
        self.stream_payloads = []

    def start(self):
        return self

    def submit(self, payload):
        t = time.perf_counter()
        super().submit(payload)
        self.payloads.append((payload, (time.perf_counter() - t) * 1000))

    def submit_stream(self, payload):
        self.stream_payloads.append(payload)


def app(tmp_path, **kw):
    return TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t" / "latency.jsonl",
            landmarks="stub",
            **kw,
        )
    )


def post(client, n=12, **meta):
    files = [*meta_part(client_request_id="c-1", **meta).items(), *frames_files(n)]
    return client.post("/v1/recognize/frames", files=files)


def _threads():
    return [t for t in threading.enumerate() if t.name == THREAD]


def test_disabled_by_default_no_thread(tmp_path, monkeypatch):
    monkeypatch.delenv("ASL_DEBUG_VIEW", raising=False)
    before = len(_threads())
    c = app(tmp_path)
    assert c.app.state.debug_viewer is None
    assert post(c).status_code == 200
    assert len(_threads()) == before


def test_env_flag_enables_viewer(tmp_path, monkeypatch):
    monkeypatch.setenv("ASL_DEBUG_VIEW", "1")
    monkeypatch.setattr(debug_view, "OpenCvDisplay", FakeDisplay)
    c = app(tmp_path)
    assert isinstance(c.app.state.debug_viewer, DebugViewer)
    assert isinstance(c.app.state.debug_viewer.display, FakeDisplay)
    assert c.app.state.debug_viewer._thread.daemon


def test_response_unchanged_by_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("ASL_DEBUG_VIEW", raising=False)
    off = post(app(tmp_path)).json()
    on = post(app(tmp_path, debug_viewer=RecordingViewer())).json()
    for body in (off, on):
        body.pop("request_id"), body.pop("timings")
    assert on == off


def test_payload_is_what_the_model_got(tmp_path):
    viewer = RecordingViewer()
    body = post(app(tmp_path, debug_viewer=viewer), n=12, fps=12).json()
    ((p, _),) = viewer.payloads
    assert len(p.trace.images) == len(p.trace.landmarks) == len(p.timestamps_ms) == 12
    assert p.trace.model_input.shape == (32, len(p.keypoint_indices), 2)  # dev-fake num_frames
    assert p.result.request_id == body["request_id"]
    assert p.result.status == body["status"]
    assert p.source == "mock" and p.fps == 12
    assert p.confidence_threshold == 0.5


def test_handoff_is_fast_and_never_blocks(tmp_path):
    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)
    for _ in range(5):
        post(c)
    assert max(ms for _, ms in viewer.payloads) < 5


def test_submit_replaces_older_payload_while_consumer_is_busy(tmp_path):
    release = threading.Event()

    class StuckDisplay(FakeDisplay):
        def show(self, img):
            super().show(img)
            release.wait(10)  # the viewer thread is stuck rendering

    display = StuckDisplay()
    viewer = RecordingViewer()
    viewer.display = display
    c = app(tmp_path, debug_viewer=viewer)
    viewer._thread = threading.Thread(target=viewer._run, name=THREAD, daemon=True)
    viewer._thread.start()
    post(c)
    assert display.first.wait(30)
    for _ in range(3):  # consumer blocked: these must neither wait nor pile up
        post(c)
    assert max(ms for _, ms in viewer.payloads) < 5
    newest = viewer.payloads[-1][0]
    assert viewer.take() is newest and viewer.take() is None
    release.set()


def test_viewer_thread_renders_and_q_closes(tmp_path):
    display = FakeDisplay(keys=["q"])
    viewer = DebugViewer(display=display)
    c = app(tmp_path, debug_viewer=viewer)
    assert viewer._thread.name == THREAD and viewer._thread.daemon
    assert post(c).status_code == 200
    assert display.first.wait(30)  # mediapipe connections import on first use
    deadline = time.time() + 5
    while display.closes == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert display.closes == 1
    img = display.shown[0]
    assert img.ndim == 3 and img.dtype == np.uint8
    assert img.shape[0] == debug_view.PANE + debug_view.TEXT_H


def test_compose_no_hands_has_no_model_input(tmp_path):
    from asl_ml.view import connections

    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)
    files = [*meta_part().items(), *frames_files(10, color=(0, 0, 0))]
    assert c.post("/v1/recognize/frames", files=files).json()["status"] == "no_hands"
    p = viewer.payloads[-1][0]
    assert p.trace.model_input is None
    img = debug_view.compose(p, 1e9, connections())  # past the end: last frame, no crash
    assert img.shape[0] == debug_view.PANE + debug_view.TEXT_H


def test_compose_draws_frames_at_native_size(tmp_path):
    import io

    from PIL import Image

    from asl_ml.view import connections

    buf = io.BytesIO()
    Image.new("RGB", (720, 1280), (0, 0, 0)).save(buf, format="JPEG", quality=70)
    files = [*meta_part().items()] + [
        ("frames", (f"f{i}.jpg", buf.getvalue(), "image/jpeg")) for i in range(12)
    ]
    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)
    assert c.post("/v1/recognize/frames", files=files).status_code == 200
    p = viewer.payloads[-1][0]
    assert debug_view.frame_size(p.trace.images) == "720x1280"
    img = debug_view.compose(p, 0, connections())
    assert img.shape[:2] == (1280 + debug_view.TEXT_H, 720 + 1280)  # frames 1:1, model pane square


def test_nothing_written_to_disk(tmp_path, monkeypatch):
    work, tmp = tmp_path / "cwd", tmp_path / "tmp"
    work.mkdir(), tmp.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("TMP", str(tmp)), monkeypatch.setenv("TEMP", str(tmp))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    logs = tmp_path / "logs"
    display = FakeDisplay()
    c = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=logs / "latency.jsonl",
            landmarks="stub",
            debug_viewer=DebugViewer(display=display),
        )
    )
    assert post(c).status_code == 200
    assert display.first.wait(30)
    time.sleep(0.2)  # let the viewer render a few frames
    assert os.listdir(work) == [] and os.listdir(tmp) == []
    assert sorted(os.listdir(logs)) == ["server_timings.jsonl"]  # pre-existing, no frame data


def test_a_push_window_reaches_the_viewer(tmp_path):
    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)
    colors = [(100 + 5 * i,) * 3 for i in range(12)]
    sid = c.post("/v1/sessions", json={"source": "mock", "fps": 15, "mode": "window"}).json()[
        "session_id"
    ]
    c.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, colors[:6], 0))

    body = c.post(f"/v1/sessions/{sid}/recognize", files=stream_chunk(1, colors[6:], 6 * 66)).json()

    ((p, _),) = viewer.payloads
    assert len(p.trace.images) == len(p.trace.landmarks) == len(p.timestamps_ms) == 12
    assert p.trace.model_input is not None
    assert p.result.request_id == body["request_id"]
    assert p.source == "mock" and p.fps == 15


def test_device_landmarks_reach_the_viewer_without_frames(tmp_path):
    from asl_ml.view import connections

    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)

    body = c.post("/v1/recognize/landmarks", json=landmarks_body(source_resolution=[360, 640]))

    ((p, _),) = viewer.payloads
    assert p.trace.images == [] and len(p.trace.landmarks) == len(p.timestamps_ms) == 16
    assert p.trace.model_input is not None
    assert p.result.request_id == body.json()["request_id"]
    img = debug_view.compose(p, 0, connections())
    assert img.shape[0] == debug_view.PANE + debug_view.TEXT_H


def test_a_device_landmarks_stream_draws_its_skeleton(tmp_path):
    from asl_ml.view import connections

    viewer = RecordingViewer()
    c = app(tmp_path, debug_viewer=viewer)
    sid = c.post("/v1/sessions", json={"source": "mock", "fps": 15}).json()["session_id"]
    chunk = {"seq": 0, "fps": 15, "frames": landmarks_body(n=6)["frames"]}

    assert c.post(f"/v1/sessions/{sid}/landmarks", json=chunk).status_code == 200

    tl = debug_view.Timeline(sid)
    tl.add(viewer.stream_payloads[-1])
    assert tl.last is not None
    img = debug_view.compose_stream(tl, 0, connections())
    assert img.shape[0] > debug_view.PANE
