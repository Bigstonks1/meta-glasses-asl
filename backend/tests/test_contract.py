"""Validate real server responses against contracts/openapi.yaml (the source of truth)."""

from pathlib import Path

import pytest
import yaml
from helpers import MOVING, frames_files, landmarks_body, meta_part, stream_chunk
from openapi_core import OpenAPI
from openapi_core.testing import MockRequest, MockResponse

from asl_server import API_VERSION

SPEC_PATH = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
SPEC = OpenAPI.from_file_path(str(SPEC_PATH))
HOST = "http://localhost:8001"

LATENCY = {
    "request_id": "abc",
    "source": "mock",
    "capture_start_ms_epoch": 1,
    "capture_end_ms_epoch": 2,
    "request_sent_ms_epoch": 3,
    "response_received_ms_epoch": 4,
}

SESSION = {"source": "mock", "fps": 15}
WINDOW = {**SESSION, "mode": "window"}
SID_FRAMES = "/v1/sessions/{session_id}/frames"
SID_RECOGNIZE = "/v1/sessions/{session_id}/recognize"
SID_LANDMARKS = "/v1/sessions/{session_id}/landmarks"
LANDMARK_CHUNK = {"seq": 0, "fps": 15, "frames": landmarks_body(n=4)["frames"]}

# (client fixture, method, path, request kwargs, expected status). A {session_id} path gets a
# fresh session (kwargs["_session"] is its request body), or kwargs["_sid"], e.g. an unknown one.
CASES = [
    ("client", "get", "/v1/health", {}, 200),
    ("locked_client", "get", "/v1/health", {}, 401),
    ("locked_client", "post", "/v1/recognize/landmarks", {"json": landmarks_body()}, 401),
    ("no_model_client", "get", "/v1/health", {}, 200),
    ("client", "get", "/v1/model", {}, 200),
    ("no_model_client", "get", "/v1/model", {}, 503),
    ("client", "get", "/v1/vocabulary", {}, 200),
    ("no_model_client", "get", "/v1/vocabulary", {}, 503),
    (
        "client",
        "post",
        "/v1/recognize/frames",
        {"files": [*meta_part().items(), *frames_files(12)]},
        200,
    ),
    (
        "client",
        "post",
        "/v1/recognize/frames",
        {"files": [*meta_part().items(), *frames_files(12, (0, 0, 0))]},
        200,
    ),
    (
        "client",
        "post",
        "/v1/recognize/frames",
        {"files": [*meta_part().items(), *frames_files(3)]},
        400,
    ),
    (
        "client",
        "post",
        "/v1/recognize/frames",
        {"files": [*meta_part().items(), *frames_files(91)]},
        413,
    ),
    (
        "no_model_client",
        "post",
        "/v1/recognize/frames",
        {"files": [*meta_part().items(), *frames_files(12)]},
        503,
    ),
    ("client", "post", "/v1/recognize/landmarks", {"json": landmarks_body()}, 200),
    ("client", "post", "/v1/recognize/landmarks", {"json": landmarks_body(hand=False)}, 200),
    ("client", "post", "/v1/recognize/landmarks", {"json": {"fps": 15}}, 400),
    ("client", "post", "/v1/recognize/landmarks", {"json": landmarks_body(n=301)}, 413),
    ("no_model_client", "post", "/v1/recognize/landmarks", {"json": landmarks_body()}, 503),
    ("client", "post", "/v1/telemetry/latency", {"json": LATENCY}, 204),
    ("client", "post", "/v1/telemetry/latency", {"json": {"request_id": "x"}}, 400),
    ("client", "post", "/v1/sentence", {"json": {"glosses": ["ME", "WANT", "COFFEE"]}}, 501),
    ("client", "post", SID_LANDMARKS, {"json": LANDMARK_CHUNK}, 200),
    ("client", "post", SID_LANDMARKS, {"json": LANDMARK_CHUNK, "_session": WINDOW}, 200),
    ("client", "post", SID_LANDMARKS, {"json": LANDMARK_CHUNK, "_sid": "nope"}, 404),
    ("client", "post", SID_LANDMARKS, {"json": {"seq": 0, "fps": 15, "frames": []}}, 400),
    (
        "client",
        "post",
        "/v1/debug/compare",
        {
            "files": [
                *meta_part(client_landmarks=landmarks_body(n=8)["frames"]).items(),
                *frames_files(8),
            ]
        },
        501,
    ),
    ("client", "post", "/v1/sessions", {"json": SESSION}, 201),
    ("client", "post", "/v1/sessions", {"json": {"fps": 15}}, 400),
    ("locked_client", "post", "/v1/sessions", {"json": SESSION}, 401),
    ("no_model_client", "post", "/v1/sessions", {"json": SESSION}, 503),
    ("client", "post", SID_FRAMES, {"files": stream_chunk(0, MOVING * 6)}, 200),
    ("client", "post", SID_FRAMES, {"files": stream_chunk(0, MOVING * 6), "_sid": "nope"}, 404),
    ("client", "post", SID_FRAMES, {"files": stream_chunk(0, MOVING * 23)}, 413),
    ("client", "post", SID_FRAMES, {"files": stream_chunk(0, [])}, 400),
    ("client", "post", "/v1/sessions", {"json": WINDOW}, 201),
    ("client", "post", SID_FRAMES, {"files": stream_chunk(0, MOVING * 6), "_session": WINDOW}, 200),
    (
        "client",
        "post",
        SID_RECOGNIZE,
        {"files": stream_chunk(0, MOVING * 6), "_session": WINDOW},
        200,
    ),
    ("client", "post", SID_RECOGNIZE, {"files": stream_chunk(0, MOVING), "_session": WINDOW}, 400),
    ("client", "post", SID_RECOGNIZE, {"files": stream_chunk(0, MOVING * 6)}, 400),
    ("client", "post", SID_RECOGNIZE, {"files": stream_chunk(0, MOVING * 6), "_sid": "nope"}, 404),
    (
        "client",
        "post",
        SID_RECOGNIZE,
        {"files": stream_chunk(0, MOVING * 23), "_session": WINDOW},
        413,
    ),
    (
        "no_model_client",
        "post",
        SID_RECOGNIZE,
        {"files": stream_chunk(0, MOVING * 6), "_sid": "x"},
        503,
    ),
    ("client", "delete", "/v1/sessions/{session_id}", {}, 200),
    ("client", "delete", "/v1/sessions/{session_id}", {"_sid": "nope"}, 404),
]


@pytest.mark.parametrize(("fixture", "method", "path", "kwargs", "status"), CASES)
def test_response_matches_contract(request, fixture, method, path, kwargs, status):
    client = request.getfixturevalue(fixture)
    kwargs = dict(kwargs)
    if "{session_id}" in path:
        body = kwargs.pop("_session", SESSION)
        sid = (
            kwargs.pop("_sid", None) or client.post("/v1/sessions", json=body).json()["session_id"]
        )
        path = path.replace("{session_id}", sid)
    resp = client.request(method.upper(), path, **kwargs)
    assert resp.status_code == status, resp.text

    ctype = resp.headers.get("content-type", "application/json").split(";")[0]
    SPEC.validate_response(
        MockRequest(HOST, method, path),
        MockResponse(resp.content, status_code=resp.status_code, content_type=ctype),
    )


def test_every_operation_is_covered():
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    ops = {(m, p) for p, item in spec["paths"].items() for m in item}
    covered = {(m, p) for _, m, p, _, _ in CASES}
    assert ops == covered


def test_api_version_matches_contract():
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    assert spec["info"]["version"] == API_VERSION
