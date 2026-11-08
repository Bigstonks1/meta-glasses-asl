import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL

from asl_server.main import create_app


@pytest.fixture
def telemetry_log(tmp_path) -> Path:
    return tmp_path / "latency.jsonl"


@pytest.fixture
def client(telemetry_log) -> TestClient:
    app = create_app(
        model_dir=str(FIXTURE_MODEL), api_key="", telemetry_log=telemetry_log, landmarks="stub"
    )
    return TestClient(app)


@pytest.fixture
def no_model_client(telemetry_log) -> TestClient:
    return TestClient(
        create_app(model_dir="", api_key="", telemetry_log=telemetry_log, landmarks="stub")
    )


@pytest.fixture
def locked_client(telemetry_log) -> TestClient:
    """ASL_API_KEY set; requests here send no X-API-Key."""
    app = create_app(
        model_dir=str(FIXTURE_MODEL),
        api_key="s3cret",
        telemetry_log=telemetry_log,
        landmarks="stub",
    )
    return TestClient(app)


@pytest.fixture
def model_with_threshold(tmp_path):
    """Client whose model is a copy of the fixture artifact with a different threshold."""

    def make(threshold: float) -> TestClient:
        d = tmp_path / f"model-{threshold}"
        shutil.copytree(FIXTURE_MODEL, d)
        cfg = json.loads((d / "config.json").read_text())
        cfg["confidence_threshold"] = threshold
        (d / "config.json").write_text(json.dumps(cfg))
        return TestClient(
            create_app(model_dir=str(d), api_key="", telemetry_log=tmp_path / "t", landmarks="stub")
        )

    return make
