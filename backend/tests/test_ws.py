"""Sessions over a WebSocket (x-websocket in the contract). Stub extractor."""

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from helpers import BLACK, FIXTURE_MODEL, MOVING, STILL, jpeg, landmarks_body
from openapi_schema_validator import OAS31Validator
from starlette.websockets import WebSocketDisconnect
from test_debug_view import RecordingViewer
from test_stream import CFG
from test_window import COLORS, push_frames

from asl_server.main import create_app

SPEC = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml").read_text(encoding="utf-8")
)
KEYS = ("status", "predictions", "speak_text", "hands_detected_ratio")


def check(message: dict, schema: str = "WsServerMessage") -> dict:
    """Validates a server message against the contract's WebSocket schemas."""
    ref = {"$ref": f"#/components/schemas/{schema}", "components": SPEC["components"]}
    OAS31Validator(ref).validate(message)
    return message


def open_session(client, mode="stream") -> str:
    client.app.state.sessions.segmenter_config = CFG
    r = client.post("/v1/sessions", json={"source": "mock", "fps": 15, "mode": mode})
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def send_frames(ws, seq, colors, start_ms):
    ts = [start_ms + i * 66 for i in range(len(colors))]
    header = {
        "type": "frames",
        "seq": seq,
        "fps": 15,
        "frame_timestamps_ms": ts,
        "count": len(colors),
    }
    ws.send_text(json.dumps(header))
    for c in colors:
        ws.send_bytes(jpeg(c))
    return check(ws.receive_json())


def test_a_window_over_the_socket_gives_the_one_request_result(client):
    sid = open_session(client, "window")

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        first = send_frames(ws, 0, COLORS[:8], 0)
        send_frames(ws, 1, COLORS[8:], 8 * 66)
        ws.send_text(json.dumps({"type": "finish", "seq": 2, "client_request_id": "c-7"}))
        result = check(ws.receive_json())
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()

    assert first["type"] == "chunk_result" and first["seq"] == 0
    assert result["type"] == "result" and result["client_request_id"] == "c-7"
    whole = push_frames(client, COLORS).json()
    assert {k: result[k] for k in KEYS} == {k: whole[k] for k in KEYS}
    assert closed.value.code == 1000


def test_a_stream_over_the_socket_reports_the_sign_and_ends(model_with_threshold):
    client = model_with_threshold(0.0)
    sid = open_session(client)

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        send_frames(ws, 0, [STILL] * 10 + MOVING * 10, 0)
        r1 = send_frames(ws, 1, MOVING * 2 + [BLACK] * 20, 30 * 66)
        ws.send_text(json.dumps({"type": "finish", "seq": 2}))
        ended = check(ws.receive_json())

    (seg,) = r1["segments"]
    assert seg["status"] == "recognized"
    assert ended["type"] == "ended" and ended["segments"] == []
    assert client.delete(f"/v1/sessions/{sid}").status_code == 404


def test_a_bad_message_gets_an_error_and_the_session_stays_open(client):
    sid = open_session(client, "window")

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        ws.send_text("not json")
        bad = check(ws.receive_json())
        ws.send_text(
            json.dumps(
                {"type": "frames", "seq": 0, "fps": 15, "frame_timestamps_ms": [0], "count": 2}
            )
        )
        mismatch = check(ws.receive_json())
        ok = send_frames(ws, 1, COLORS[:8], 0)

    assert bad["type"] == "error" and bad["code"] == "bad_request"
    assert mismatch["type"] == "error" and mismatch["code"] == "bad_request"
    assert ok["type"] == "chunk_result"


def test_closing_without_finish_ends_the_session(client):
    sid = open_session(client)

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        send_frames(ws, 0, MOVING * 4, 0)

    assert client.delete(f"/v1/sessions/{sid}").status_code == 404


def test_an_unknown_session_is_closed_with_1008(client):
    with client.websocket_connect("/v1/sessions/nope/ws") as ws:
        error = check(ws.receive_json())
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()

    assert error["code"] == "session_not_found"
    assert closed.value.code == 1008


def test_the_api_key_is_required_on_the_upgrade(tmp_path):
    app = create_app(
        model_dir=str(FIXTURE_MODEL),
        api_key="s3cret",
        telemetry_log=tmp_path / "t",
        landmarks="stub",
    )
    c = TestClient(app)
    headers = {"X-API-Key": "s3cret"}
    sid = c.post("/v1/sessions", json={"source": "mock", "fps": 15}, headers=headers).json()[
        "session_id"
    ]

    with c.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        error = check(ws.receive_json())
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    with c.websocket_connect(f"/v1/sessions/{sid}/ws", headers=headers) as ws:
        ok = send_frames(ws, 0, MOVING * 2, 0)

    assert error["code"] == "unauthorized" and closed.value.code == 1008
    assert ok["type"] == "chunk_result"


def test_a_window_over_the_socket_reaches_the_debug_viewer(tmp_path):
    viewer = RecordingViewer()
    c = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t",
            landmarks="stub",
            debug_viewer=viewer,
        )
    )
    sid = open_session(c, "window")

    with c.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        send_frames(ws, 0, COLORS[:12], 0)
        ws.send_text(json.dumps({"type": "finish", "seq": 1}))
        result = ws.receive_json()

    ((p, _),) = viewer.payloads
    assert len(p.trace.images) == 12 and p.result.request_id == result["request_id"]


def test_a_server_failure_sends_internal_and_closes_with_1011(client, monkeypatch):
    sid = open_session(client)

    def boom(*a, **k):
        raise RuntimeError("extractor crashed")

    monkeypatch.setattr(client.app.state.sessions, "process_chunk", boom)
    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        ws.send_text(
            json.dumps(
                {"type": "frames", "seq": 0, "fps": 15, "frame_timestamps_ms": [0], "count": 1}
            )
        )
        ws.send_bytes(jpeg(STILL))
        error = check(ws.receive_json())
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()

    assert error["code"] == "internal" and "extractor" not in error["message"]
    assert closed.value.code == 1011
    assert client.delete(f"/v1/sessions/{sid}").status_code == 404


def test_device_landmarks_over_the_socket_give_the_one_request_result(client):
    sid = open_session(client, "window")
    frames = landmarks_body(n=16)["frames"]

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        for seq, part in enumerate((frames[:8], frames[8:])):
            msg = {
                "type": "landmarks",
                "seq": seq,
                "fps": 15,
                "frames": part,
                "source_resolution": [360, 640],
            }
            ws.send_text(json.dumps(msg))
            assert check(ws.receive_json())["type"] == "chunk_result"
        ws.send_text(json.dumps({"type": "finish", "seq": 2}))
        result = check(ws.receive_json())

    whole = client.post(
        "/v1/recognize/landmarks", json=landmarks_body(n=16, top_k=3, source_resolution=[360, 640])
    ).json()
    assert result["type"] == "result"
    assert {k: result[k] for k in KEYS} == {k: whole[k] for k in KEYS}


def test_landmarks_after_frames_on_one_socket_are_rejected_and_the_session_stays_open(client):
    sid = open_session(client)

    with client.websocket_connect(f"/v1/sessions/{sid}/ws") as ws:
        send_frames(ws, 0, MOVING * 2, 0)
        msg = {"type": "landmarks", "seq": 1, "fps": 15, "frames": landmarks_body(n=2)["frames"]}
        ws.send_text(json.dumps(msg))
        error = check(ws.receive_json())
        ok = send_frames(ws, 1, MOVING * 2, 4 * 66)

    assert error["code"] == "bad_request" and "frames" in error["message"]
    assert ok["type"] == "chunk_result"
