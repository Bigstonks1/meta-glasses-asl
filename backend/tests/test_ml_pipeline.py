"""Slow end-to-end tests: real MediaPipe on generated video/frames, and a tiny CPU training run
whose artifact the server then serves. All inputs are synthetic."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import frames_files, meta_part
from openapi_core.testing import MockRequest, MockResponse
from test_contract import HOST, SPEC

from asl_ml import evaluate, extract, holistic, landmarks, train
from asl_ml.synthetic import make_dataset, synth_clip
from asl_server.main import create_app

pytestmark = pytest.mark.slow


def assert_contract(method, path, resp):
    SPEC.validate_response(
        MockRequest(HOST, method, path),
        MockResponse(resp.content, status_code=resp.status_code, content_type="application/json"),
    )


def write_video(path, n=12, size=(96, 64)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, size)
    for i in range(n):
        img = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.rectangle(img, (5 + 4 * i, 10), (25 + 4 * i, 40), (200, 120, 60), -1)
        w.write(img)
    w.release()


def test_extract_cli_on_generated_video_is_resumable(tmp_path, capsys):
    videos, out = tmp_path / "videos", tmp_path / "lm"
    videos.mkdir()
    write_video(videos / "111-HELLO.mp4")
    write_video(videos / "222-YES.mp4", n=8)
    extract.main(["--videos", str(videos), "--out", str(out), "--workers", "2"])
    lm, fps = landmarks.load_npz(out / "111-HELLO.npz")
    assert lm.xyz.shape == (12, 543, 3) and lm.pose_visibility.shape == (12, 33)
    assert fps == pytest.approx(15.0)
    assert lm.t_ms.tolist()[:3] == [0, 67, 133]
    assert not lm.hands_detected().any()  # nobody in the video
    assert landmarks.load_npz(out / "222-YES.npz")[0].xyz.shape[0] == 8
    extract.main(["--videos", str(videos), "--out", str(out), "--workers", "1"])
    assert "2 already done, 0 to extract" in capsys.readouterr().out


def test_warm_holistic_matches_fresh_graph_after_another_clip():
    def clip(n, offset):
        frames = []
        for i in range(n):
            img = np.full((120, 160, 3), 90, np.uint8)
            cv2.circle(img, (40 + offset + 3 * i, 60), 20, (210, 170, 140), -1)
            frames.append(img)
        return frames, [i * 66 for i in range(n)]

    warm = holistic.WarmHolistic()
    try:
        warm.extract(*clip(10, 0))
        got = warm.extract(*clip(8, 30))
    finally:
        warm.close()
    want = holistic.extract(*clip(8, 30))
    np.testing.assert_array_equal(got.xyz, want.xyz)
    np.testing.assert_array_equal(got.t_ms, want.t_ms)


def test_server_real_holistic_on_synthetic_frames(tmp_path):
    from helpers import FIXTURE_MODEL

    client = TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t",
            landmarks="holistic",
        )
    )
    for _ in range(2):  # the second request reuses the warm graph
        resp = client.post("/v1/recognize/frames", files=[*meta_part().items(), *frames_files(10)])
        assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "no_hands" and body["hands_detected_ratio"] == 0.0
    assert body["timings"]["landmarks_ms"] > 0
    assert_contract("post", "/v1/recognize/frames", resp)


def test_train_eval_serve_synthetic(tmp_path):
    data = make_dataset(tmp_path / "data", clips_per_class=4)
    art = tmp_path / "artifacts"
    cfg_path = data / "train.yaml"
    model_dir = art / "models/synthetic-transformer"
    train.main(
        [
            "--config",
            str(cfg_path),
            "--data-root",
            str(data),
            "--artifacts-root",
            str(art),
            "--device",
            "cpu",
            "--epochs",
            "6",
        ]
    )
    for name in ("model.pt", "labels.json", "config.json", "vocab.json"):
        assert (model_dir / name).is_file()
    config = json.loads((model_dir / "config.json").read_text())
    assert set(config) == {
        "model_id",
        "architecture",
        "num_frames",
        "keypoint_set",
        "normalization",
        "confidence_threshold",
        "trained_at",
    }
    log = [json.loads(line) for line in (model_dir / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 6

    evaluate.main(
        [
            "--model-dir",
            str(model_dir),
            "--data-root",
            str(data),
            "--artifacts-root",
            str(art),
            "--condition",
            "clean=landmarks/asl_citizen/clean",
            "--select-threshold",
            "0.8",
            "--write-threshold",
            "--device",
            "cpu",
        ]
    )
    results = (art / "eval/synthetic-transformer/results.csv").read_text().splitlines()
    assert results[0].startswith("condition,n,") and results[1].startswith("clean,24,0,")
    thr = json.loads((art / "eval/synthetic-transformer/threshold.json").read_text())
    assert (
        json.loads((model_dir / "config.json").read_text())["confidence_threshold"]
        == (thr["threshold"])
    )

    client = TestClient(
        create_app(
            model_dir=str(model_dir), api_key="", telemetry_log=tmp_path / "t", landmarks="stub"
        )
    )
    model = client.get("/v1/model").json()
    assert model["num_classes"] == 6 and model["architecture"] == "transformer"
    lm = synth_clip(1, np.random.default_rng(42), t=30)
    frames = []
    for i in range(len(lm)):
        f = {
            "t_ms": int(lm.t_ms[i]),
            "pose": np.c_[lm.xyz[i, 489:522], lm.pose_visibility[i]].tolist(),
        }
        for part, sl in (("left_hand", slice(468, 489)), ("right_hand", slice(522, 543))):
            if not np.isnan(lm.xyz[i, sl]).any():
                f[part] = lm.xyz[i, sl].tolist()
        frames.append(f)
    resp = client.post(
        "/v1/recognize/landmarks", json={"source": "mock", "fps": 30, "top_k": 3, "frames": frames}
    )
    assert resp.status_code == 200, resp.text
    assert_contract("post", "/v1/recognize/landmarks", resp)
    body = resp.json()
    assert body["model_id"] == "synthetic-transformer" and len(body["predictions"]) == 3
    assert body["status"] in ("recognized", "low_confidence")
    assert body["hands_detected_ratio"] == 1.0
