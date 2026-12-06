"""Focused behaviour tests (status logic, errors, auth, privacy)."""

import json

from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, frames_files, landmarks_body, meta_part

from asl_server import API_VERSION
from asl_server.inference import FALLBACK_PHRASE
from asl_server.main import create_app


def post_frames(client, n=12, color=(200, 80, 40), **meta):
    return client.post(
        "/v1/recognize/frames", files=[*meta_part(**meta).items(), *frames_files(n, color)]
    )


def test_health_reports_model_state(client, no_model_client):
    assert client.get("/v1/health").json() == {
        "status": "ok",
        "model_loaded": True,
        "api_version": API_VERSION,
    }
    body = no_model_client.get("/v1/health").json()
    assert body["status"] == "degraded" and body["model_loaded"] is False


def test_model_info_comes_from_config_json(client):
    cfg = json.loads((FIXTURE_MODEL / "config.json").read_text())
    labels = json.loads((FIXTURE_MODEL / "labels.json").read_text())
    info = client.get("/v1/model").json()
    assert info["model_id"] == cfg["model_id"]
    assert info["confidence_threshold"] == cfg["confidence_threshold"]
    assert info["num_classes"] == len(labels)
    assert "normalization" not in info
    assert client.get("/v1/vocabulary").json() == {"glosses": labels}


def test_503_error_shape(no_model_client):
    r = no_model_client.get("/v1/model")
    assert r.status_code == 503
    assert r.json()["code"] == "model_not_loaded"
    assert r.json()["request_id"]


def test_frames_recognized_echoes_ids_and_top_k(model_with_threshold):
    client = model_with_threshold(0.0)
    r = post_frames(client, top_k=4, client_request_id="c-1")
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "recognized"
    assert body["client_request_id"] == "c-1"
    assert body["request_id"]
    assert len(body["predictions"]) == 4
    scores = [p["score"] for p in body["predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert body["speak_text"] == body["predictions"][0]["english"]
    assert body["hands_detected_ratio"] == 1.0
    assert body["model_id"] == "dev-fake"
    t = body["timings"]
    assert {"decode_ms", "landmarks_ms", "inference_ms", "total_server_ms"} <= t.keys()


def test_low_confidence_uses_fallback(model_with_threshold):
    client = model_with_threshold(1.0)
    body = post_frames(client).json()
    assert body["status"] == "low_confidence"
    assert body["speak_text"] == FALLBACK_PHRASE
    assert body["predictions"]  # still returned for the UI


def test_black_frames_are_no_hands(client):
    body = post_frames(client, color=(0, 0, 0)).json()
    assert body["status"] == "no_hands"
    assert body["predictions"] == []
    assert body["speak_text"] == FALLBACK_PHRASE
    assert body["hands_detected_ratio"] == 0.0


def test_fake_classifier_is_deterministic(client):
    a = client.post("/v1/recognize/landmarks", json=landmarks_body(x=0.3)).json()
    b = client.post("/v1/recognize/landmarks", json=landmarks_body(x=0.3)).json()
    assert a["predictions"] == b["predictions"]
    assert a["request_id"] != b["request_id"]


def test_landmarks_path_has_no_decode_timings(client):
    body = client.post("/v1/recognize/landmarks", json=landmarks_body()).json()
    assert "decode_ms" not in body["timings"] and "landmarks_ms" not in body["timings"]
    assert "client_request_id" not in body  # omitted, not null


def test_frame_count_limits(client):
    assert post_frames(client, n=7).status_code == 400
    assert post_frames(client, n=8).status_code == 200
    assert post_frames(client, n=90).status_code == 200
    r = post_frames(client, n=91)
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"


def test_bad_inputs_return_400_error_shape(client):
    cases = [
        post_frames(client, fps=0),
        post_frames(client, top_k=11),
        post_frames(client, source="webcam"),
        post_frames(client, frame_timestamps_ms=[0, 1]),
        client.post("/v1/recognize/frames", files=[*frames_files(10)]),  # no meta
        client.post(
            "/v1/recognize/frames",
            files=[("meta", (None, "{not json", "application/json")), *frames_files(10)],
        ),
        client.post(
            "/v1/recognize/frames",
            files=[*meta_part().items(), *[("frames", ("x.jpg", b"nope", "image/jpeg"))] * 10],
        ),
        client.post("/v1/recognize/landmarks", json={"source": "mock", "fps": 15, "frames": []}),
        client.post("/v1/recognize/landmarks", content=b"not json"),
        client.post("/v1/telemetry/latency", json={"request_id": "x"}),
    ]
    for r in cases:
        assert r.status_code == 400, r.text
        assert r.json()["code"] == "bad_request"
        assert r.json()["message"]


def test_telemetry_appends_jsonl(client, telemetry_log):
    report = {
        "request_id": "r1",
        "source": "glasses",
        "capture_start_ms_epoch": 1,
        "capture_end_ms_epoch": 2,
        "request_sent_ms_epoch": 3,
        "response_received_ms_epoch": 4,
        "network": "wifi",
    }
    r = client.post("/v1/telemetry/latency", json=report)
    assert r.status_code == 204 and r.content == b""
    assert json.loads(telemetry_log.read_text().strip()) == report


def test_server_timings_logged_per_request(client, telemetry_log):
    r = post_frames(client, client_request_id="c-1")
    assert r.status_code == 200
    log = telemetry_log.parent / "server_timings.jsonl"
    rec = json.loads(log.read_text().strip().splitlines()[-1])
    assert rec["request_id"] == r.json()["request_id"] and rec["client_request_id"] == "c-1"
    assert rec["path"] == "/v1/recognize/frames" and rec["status"] == r.json()["status"]
    assert rec["total_server_ms"] == r.json()["timings"]["total_server_ms"]
    assert set(rec) <= {
        "request_id",
        "client_request_id",
        "ts_ms_epoch",
        "path",
        "status",
        "model_id",
        "decode_ms",
        "landmarks_ms",
        "inference_ms",
        "total_server_ms",
    }  # timings only: never frames or landmarks


def test_sentence_is_501(client):
    r = client.post("/v1/sentence", json={"glosses": ["ME"]})
    assert r.status_code == 501 and r.json()["code"] == "not_implemented"


def test_api_key_enforced_only_when_set(tmp_path):
    open_client = TestClient(create_app(model_dir="", api_key="", telemetry_log=tmp_path / "t"))
    assert open_client.get("/v1/health").status_code == 200

    locked = TestClient(create_app(model_dir="", api_key="s3cret", telemetry_log=tmp_path / "t"))
    r = locked.get("/v1/health")
    assert r.status_code == 401 and r.json()["code"] == "unauthorized"
    assert locked.get("/v1/health", headers={"X-API-Key": "wrong"}).status_code == 401
    assert locked.get("/v1/health", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_frames_never_written_to_disk(client, monkeypatch):
    import tempfile

    def boom(*a, **k):
        raise AssertionError("frames spooled to disk")

    monkeypatch.setattr(tempfile, "TemporaryFile", boom)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", boom)
    # ~1.5 MB frames would spool to disk under Starlette's default 1 MiB limit.
    big = [("frames", (f"{i}.jpg", b"\xff" * 1_500_000, "image/jpeg")) for i in range(8)]
    r = client.post("/v1/recognize/frames", files=[*meta_part().items(), *big])
    assert r.status_code == 400  # not decodable, but it was held in memory


def test_serves_torchscript_model_from_artifact(tmp_path):
    """A tiny TorchScript model generated here (weights are never committed)."""
    import shutil

    import pytest
    import torch

    from asl_ml.models import build_model, export_torchscript
    from asl_ml.preprocess import load_keypoint_set

    d = tmp_path / "tiny"
    shutil.copytree(FIXTURE_MODEL, d)
    cfg = json.loads((d / "config.json").read_text())
    cfg.update(model_id="tiny-ts", architecture="transformer", num_frames=8)
    (d / "config.json").write_text(json.dumps(cfg))
    kps = load_keypoint_set(cfg["keypoint_set"])
    torch.manual_seed(0)
    model = build_model(
        "transformer", kps, 6, 8, {"d_model": 16, "layers": 1, "heads": 2, "ff": 32}
    )
    export_torchscript(model, 8, kps.size, d / "model.pt")

    client = TestClient(create_app(model_dir=str(d), api_key="", telemetry_log=tmp_path / "t"))
    body = client.post("/v1/recognize/landmarks", json=landmarks_body(top_k=6)).json()
    assert body["model_id"] == "tiny-ts"
    assert sum(p["score"] for p in body["predictions"]) == pytest.approx(1.0, abs=1e-5)
    assert body["timings"]["inference_ms"] > 0

    export_torchscript(
        build_model("transformer", kps, 5, 8, {"d_model": 16, "layers": 1}),
        8,
        kps.size,
        d / "model.pt",
    )
    with pytest.raises(ValueError, match="5 classes"):
        create_app(model_dir=str(d), api_key="", telemetry_log=tmp_path / "t")


def test_cors_preflight_and_simple_request(tmp_path):
    origin = "http://localhost:8091"
    c = TestClient(create_app(model_dir="", api_key="s3cret", telemetry_log=tmp_path / "t"))
    pre = c.options(
        "/v1/recognize/frames",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        },
    )
    assert pre.status_code == 200  # answered before the API-key check
    assert pre.headers["access-control-allow-origin"] == origin
    assert "x-api-key" in pre.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in pre.headers
    r = c.get("/v1/health", headers={"Origin": origin, "X-API-Key": "s3cret"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == origin
    denied = c.get("/v1/health", headers={"Origin": origin})  # errors carry CORS headers too
    assert denied.status_code == 401 and denied.headers["access-control-allow-origin"] == origin


def test_cors_rejects_unknown_origin_and_is_configurable(tmp_path):
    c = TestClient(create_app(model_dir="", api_key="", telemetry_log=tmp_path / "t"))
    r = c.get("/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    pre = c.options(
        "/v1/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert pre.status_code == 400

    other = "http://192.168.1.20:8091"
    c = TestClient(
        create_app(model_dir="", api_key="", telemetry_log=tmp_path / "t", cors_origins=other)
    )
    assert (
        c.get("/v1/health", headers={"Origin": other}).headers["access-control-allow-origin"]
        == other
    )
    off = TestClient(
        create_app(model_dir="", api_key="", telemetry_log=tmp_path / "t", cors_origins="")
    )
    assert (
        "access-control-allow-origin"
        not in off.get("/v1/health", headers={"Origin": "http://localhost:8091"}).headers
    )
