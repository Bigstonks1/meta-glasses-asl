"""Dev stream viewer (ASL_DEBUG_VIEW + FR12 sessions): hand-off, timeline, drawing. No GUI opens."""

import numpy as np
from fastapi.testclient import TestClient
from helpers import BLACK, FIXTURE_MODEL, MOVING, STILL, stream_chunk
from test_debug_view import FakeDisplay
from test_stream import CFG, SESSION

from asl_ml import landmarks
from asl_ml.segment import Segmenter
from asl_server.debug_view import (
    PANE,
    STREAM_WINDOW_MS,
    DebugViewer,
    StreamDebugPayload,
    Timeline,
    compose_stream,
)
from asl_server.main import create_app
from asl_server.schemas import Prediction, Segment, StageTimings


class StreamRecorder(DebugViewer):
    def __init__(self):
        super().__init__(display=FakeDisplay())
        self.streams: list[StreamDebugPayload] = []

    def start(self):
        return self

    def submit_stream(self, payload):
        self.streams.append(payload)


def _client(tmp_path, viewer):
    c = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t" / "latency.jsonl",
            landmarks="stub",
            debug_viewer=viewer,
        )
    )
    c.app.state.sessions.segmenter_config = CFG
    return c


def test_each_chunk_and_the_end_reach_the_viewer(tmp_path):
    viewer = StreamRecorder()
    c = _client(tmp_path, viewer)
    sid = c.post("/v1/sessions", json=SESSION).json()["session_id"]
    c.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, [STILL] * 5 + MOVING * 8, 0))
    c.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, [STILL] * 5, 0))  # repeat: no call
    c.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(1, [BLACK] * 20, 21 * 66))
    c.delete(f"/v1/sessions/{sid}")
    first, second, end = viewer.streams
    assert (first.seq, len(first.images), len(first.trace)) == (0, 21, 21)
    assert first.trace[0][0] == first.timestamps_ms[0] and first.trace[-1][3] == "signing"
    assert len(first.landmarks) == 21 and first.motion_threshold == CFG.motion_threshold
    assert second.seq == 1 and [s.end_ms for s in second.segments]  # the sign ended here
    assert end.ended and end.images == [] and end.trace == []


def test_no_viewer_no_trace_recording(tmp_path):
    c = _client(tmp_path, None)
    sid = c.post("/v1/sessions", json=SESSION).json()["session_id"]
    s = c.app.state.sessions.get(sid)
    assert s.segmenter.record is False and c.app.state.sessions.on_chunk is None
    assert Segmenter().take_trace() == []


def _payload(session="s1", t0=0, n=10, images=True, segments=()):
    lm = landmarks.empty(n)
    ts = [t0 + 70 * k for k in range(n)]
    from PIL import Image

    return StreamDebugPayload(
        session_id=session,
        seq=0,
        images=[Image.new("RGB", (36, 64))] * n if images else [],
        landmarks=lm if images else None,
        timestamps_ms=ts if images else [],
        trace=[(t, k % 2 == 0, 0.1 * k, "signing" if k > 3 else "rest") for k, t in enumerate(ts)],
        segments=list(segments),
        signing=True,
        timings=StageTimings(total_server_ms=12.0),
        motion_threshold=0.3,
        source="glasses",
    )


def test_timeline_rolls_and_draws(tmp_path):
    seg = Segment(
        segment_id="seg_1",
        start_ms=100,
        end_ms=500,
        status="recognized",
        predictions=[Prediction(gloss_id=0, gloss="THANKYOU", english="thank you", score=0.9)],
        speak_text="thank you",
    )
    tl = Timeline("s1")
    tl.add(_payload(segments=[seg]))
    tl.add(_payload(t0=STREAM_WINDOW_MS + 5_000, images=False))  # old rows and segment roll off
    assert tl.rows[0][0] >= STREAM_WINDOW_MS + 5_000 - STREAM_WINDOW_MS and tl.segments == []
    assert tl.total_segments == 1 and tl.chunks == 2 and tl.last is not None

    from asl_ml.view import connections

    img = compose_stream(tl, 0, connections())
    assert img.ndim == 3 and img.shape[0] > PANE and img.dtype == np.uint8
    empty = compose_stream(Timeline("s2"), 0, connections())  # nothing yet: still draws
    assert empty.shape[0] > PANE


def test_viewer_thread_shows_stream_chunks():
    display = FakeDisplay()
    viewer = DebugViewer(display=display).start()
    viewer.submit_stream(_payload())
    assert display.first.wait(10)
    assert display.shown[-1].shape[0] > PANE
