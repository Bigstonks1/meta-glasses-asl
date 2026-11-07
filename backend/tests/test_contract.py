"""Validate real server responses against contracts/openapi.yaml (the source of truth)."""

from pathlib import Path

import pytest
import yaml
from helpers import frames_files, landmarks_body, meta_part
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

# (client fixture, method, path, request kwargs, expected status)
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
]


@pytest.mark.parametrize(("fixture", "method", "path", "kwargs", "status"), CASES)
def test_response_matches_contract(request, fixture, method, path, kwargs, status):
    client = request.getfixturevalue(fixture)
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
