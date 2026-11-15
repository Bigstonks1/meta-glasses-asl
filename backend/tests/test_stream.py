"""Stream sessions (FR12): lifecycle, de-duplication, errors, finalization. Stub extractor."""

from fastapi.testclient import TestClient
from helpers import BLACK, FIXTURE_MODEL, MOVING, STILL, stream_chunk

from asl_ml.segment import SegmenterConfig
from asl_server.inference import FALLBACK_PHRASE
from asl_server.main import create_app
from asl_server.stream import StreamSettings

SESSION = {"source": "mock", "fps": 15, "client_session_id": "c-s"}
# Fixed segmenter parameters, so these tests don't depend on the tuned configs/segmenter.yaml.
CFG = SegmenterConfig(
    motion_threshold=0.4,
    pre_pad_ms=100,
    post_pad_ms=100,
    end_still_ms=600,
    lost_tolerance_ms=300,
    min_segment_ms=600,
)


def start(client) -> str:
    client.app.state.sessions.segmenter_config = CFG
    r = client.post("/v1/sessions", json=SESSION)
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def post(client, sid, seq, colors, start_ms):
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(seq, colors, start_ms))
    assert r.status_code == 200, r.text
    return r.json()


def test_create_returns_server_limits(client):
    body = client.post("/v1/sessions", json=SESSION).json()
    assert body["client_session_id"] == "c-s"
    assert body["model_id"] == "dev-fake"
    assert (body["idle_timeout_s"], body["max_session_s"]) == (10, 120)
    assert (body["max_chunk_frames"], body["recommended_chunk_ms"]) == (45, 2000)


def test_settings_come_from_env(monkeypatch):
    monkeypatch.setenv("ASL_STREAM_MAX_CHUNK_FRAMES", "30")
    assert StreamSettings.from_env().max_chunk_frames == 30


def test_sign_is_reported_once_when_its_segment_ends(model_with_threshold):
    client = model_with_threshold(0.0)
    sid = start(client)
    # 0.66 s still, 1.5 s moving, then 1.3 s without hands.
    r0 = post(client, sid, 0, [STILL] * 10 + MOVING * 10, 0)
    assert r0["segments"] == [] and r0["signing"] and r0["hands_in_view"]
    assert r0["seq"] == 0 and r0["session_id"] == sid
    r1 = post(client, sid, 1, MOVING * 2 + [BLACK] * 20, 30 * 66)
    assert r1["signing"] is False and r1["hands_in_view"] is False
    (seg,) = r1["segments"]
    assert seg["status"] == "recognized"
    assert seg["speak_text"] == seg["predictions"][0]["english"]
    assert len(seg["predictions"]) == 3
    assert 400 <= seg["start_ms"] <= 700 and 2100 <= seg["end_ms"] <= 2400
    r2 = post(client, sid, 2, [BLACK] * 10, 54 * 66)
    assert r2["segments"] == []


def test_low_confidence_segment_uses_fallback(model_with_threshold):
    client = model_with_threshold(1.0)
    sid = start(client)
    post(client, sid, 0, MOVING * 12, 0)
    (seg,) = post(client, sid, 1, [BLACK] * 20, 24 * 66)["segments"]
    assert seg["status"] == "low_confidence" and seg["speak_text"] == FALLBACK_PHRASE


def test_overlapping_chunks_are_deduplicated_and_repeated_seq_is_idempotent(client):
    sid = start(client)
    session = client.app.state.sessions.get(sid)
    post(client, sid, 0, MOVING * 10, 0)  # t 0..1254
    post(client, sid, 1, MOVING * 10, 10 * 66)  # t 660..1914: 10 frames overlap
    assert session.segmenter.n == 30
    r = post(client, sid, 2, [BLACK] * 20, 30 * 66)
    assert len(r["segments"]) == 1
    again = post(client, sid, 2, [BLACK] * 20, 30 * 66)  # retry of seq 2
    assert again["segments"] == [] and again["seq"] == 2
    post(client, sid, 7, [BLACK] * 5, 50 * 66)  # a gap in seq is accepted
    assert session.segmenter.n == 55


def test_buffer_is_bounded(client):
    sid = start(client)
    session = client.app.state.sessions.get(sid)
    for seq in range(6):
        post(client, sid, seq, [STILL] * 30, seq * 30 * 66)
    assert session.segmenter.n == 180
    assert len(session.buffer) <= 5  # still hands: only the pre-padding is kept


def test_delete_finalizes_a_sign_in_progress_then_404(client):
    sid = start(client)
    assert post(client, sid, 0, MOVING * 15, 0)["signing"]
    r = client.delete(f"/v1/sessions/{sid}")
    assert r.status_code == 200
    body = r.json()
    assert len(body["segments"]) == 1 and body["signing"] is False
    assert client.delete(f"/v1/sessions/{sid}").json()["code"] == "session_not_found"
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(1, [STILL]))
    assert r.status_code == 404


def test_delete_without_a_sign_returns_no_segments(client):
    sid = start(client)
    post(client, sid, 0, [STILL] * 10, 0)
    assert client.delete(f"/v1/sessions/{sid}").json()["segments"] == []


def test_no_hands_never_emits_a_segment(client):
    sid = start(client)
    post(client, sid, 0, [BLACK] * 40, 0)
    assert client.delete(f"/v1/sessions/{sid}").json()["segments"] == []


def test_idle_timeout_and_max_session_length(client):
    now = [1000.0]
    mgr = client.app.state.sessions
    mgr.clock = lambda: now[0]
    sid = start(client)
    now[0] += 11  # > idle_timeout_s
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, [STILL]))
    assert r.status_code == 404 and r.json()["code"] == "session_not_found"

    sid = start(client)
    for seq in range(13):  # a chunk every 9.5 s keeps it alive until max_session_s (120)
        now[0] += 9.5
        r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(seq, [STILL], seq * 9500))
        assert r.status_code == (200 if seq < 12 else 404)
    # expired sessions are swept on the next create
    start(client)
    assert sid not in mgr._sessions


def test_bad_chunks(client):
    sid = start(client)
    files = stream_chunk(0, [STILL] * 3)
    files[0] = ("meta", (None, '{"seq": 0, "fps": 15, "frame_timestamps_ms": [0]}', "text/plain"))
    assert client.post(f"/v1/sessions/{sid}/frames", files=files).status_code == 400
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, [STILL] * 3, step=0))
    assert r.status_code == 400
    r = client.post(f"/v1/sessions/{sid}/frames", files=stream_chunk(0, [STILL] * 46))
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"


def test_no_model_is_503(no_model_client):
    r = no_model_client.post("/v1/sessions/abc/frames", files=stream_chunk(0, [STILL]))
    assert r.status_code == 503
    assert no_model_client.delete("/v1/sessions/abc").status_code == 503


def test_streams_never_touch_the_landmark_store(tmp_path):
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
    sid = start(client)
    post(client, sid, 0, MOVING * 15, 0)
    client.delete(f"/v1/sessions/{sid}")
    assert not store.exists() or not any(store.rglob("*"))


def test_latency_report_accepts_stream_fields(client, telemetry_log):
    report = {
        "request_id": "chunk-1",
        "source": "glasses",
        "capture_start_ms_epoch": 1,
        "capture_end_ms_epoch": 2,
        "request_sent_ms_epoch": 3,
        "response_received_ms_epoch": 4,
        "mode": "stream",
        "segment_id": "seg_abc",
    }
    assert client.post("/v1/telemetry/latency", json=report).status_code == 204
    line = telemetry_log.read_text(encoding="utf-8")
    assert '"mode":"stream"' in line and '"segment_id":"seg_abc"' in line
    bad = {**report, "mode": "live"}
    assert client.post("/v1/telemetry/latency", json=bad).status_code == 400
