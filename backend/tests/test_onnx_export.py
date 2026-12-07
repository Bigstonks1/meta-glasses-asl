import json

import numpy as np
import pytest
import torch
import yaml

from asl_ml.calibrate import TemperatureScaled, bake_temperature
from asl_ml.kaggle_islr import CENTER, MAX_LEN, POINTS, KaggleNet
from asl_ml.models import build_model, export_torchscript
from asl_ml.preprocess import load_keypoint_set

pytest.importorskip("onnxruntime")

from asl_ml.model_file import OnnxModel, load_model  # noqa: E402
from asl_ml.onnx_export import eager_model, export, parity, phone_bundle, quantize  # noqa: E402

NUM_FRAMES = 8
PARAMS = {"d_model": 16, "layers": 1, "heads": 2, "ff": 32, "dropout": 0.0}


@pytest.fixture
def calibrated_artifact(tmp_path):
    """A tiny random transformer saved the way train + calibrate save the served model."""
    torch.manual_seed(0)
    kps = load_keypoint_set("hands_pose_lips")
    model = build_model("transformer", kps, 5, NUM_FRAMES, PARAMS)
    export_torchscript(model, NUM_FRAMES, kps.size, tmp_path / "model.pt")
    bake_temperature(tmp_path, tmp_path / "model.pt", 0.7, {"temperature": 0.7})
    cfg = {
        "model_id": "tiny",
        "architecture": "transformer",
        "keypoint_set": "hands_pose_lips",
        "normalization": "shoulder",
        "num_frames": NUM_FRAMES,
        "confidence_threshold": 0.5,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "labels.json").write_text(json.dumps([{"id": i} for i in range(5)]), "utf-8")
    (tmp_path / "train_config.yaml").write_text(yaml.safe_dump({"model": PARAMS}), "utf-8")
    return tmp_path, cfg, kps


@pytest.fixture
def kaggle_artifact(tmp_path):
    """A random 5-class Kaggle ISLR 1st net, calibrated and traced as asl_ml.retrain saves it."""
    torch.manual_seed(0)
    model = TemperatureScaled(KaggleNet(5), 0.7).eval()
    with torch.no_grad():
        torch.jit.trace(model, torch.zeros(1, 16, 708), check_trace=False).save(
            str(tmp_path / "model.pt")
        )
    cfg = {
        "model_id": "tiny-kaggle",
        "architecture": "kaggle-islr-1st",
        "keypoint_set": "kaggle-islr-1st",
        "normalization": "as-published",
        "num_frames": None,
        "input": "kaggle_islr",
        "confidence_threshold": 0.4,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    labels = [{"id": i, "gloss": f"G{i}", "english": f"g {i}"} for i in range(5)]
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (tmp_path / "train_config.yaml").write_text(yaml.safe_dump({}), "utf-8")
    return tmp_path, cfg


@pytest.mark.parametrize("frames", [1, 9, 40])
def test_the_kaggle_onnx_export_takes_any_window_length(kaggle_artifact, frames):
    model_dir, cfg = kaggle_artifact
    x = torch.from_numpy(np.random.default_rng(frames).normal(size=(1, frames, 708))).float()

    export(eager_model(model_dir), cfg, model_dir / "model.onnx")

    reference = torch.jit.load(str(model_dir / "model.pt"))(x).detach()
    assert OnnxModel(model_dir / "model.onnx")(x) == pytest.approx(reference, abs=1e-4)


def test_the_kaggle_phone_bundle_has_what_kaggle_input_needs(kaggle_artifact, tmp_path_factory):
    model_dir, cfg = kaggle_artifact
    export(eager_model(model_dir), cfg, model_dir / "model.onnx")
    out = tmp_path_factory.mktemp("bundle")

    phone_bundle(model_dir, out, "4:3")

    spec = json.loads((out / "phone.json").read_text(encoding="utf-8"))
    assert spec["input"] == "kaggle_islr"
    assert spec["keypoint_indices"] == POINTS
    assert (spec["center_index"], spec["max_frames"]) == (CENTER, MAX_LEN)
    assert spec["confidence_threshold"] == 0.4 and spec["aspect_ref"] == "4:3"
    assert "num_frames" not in spec


def test_the_onnx_export_gives_the_calibrated_torchscript_logits(calibrated_artifact):
    model_dir, cfg, kps = calibrated_artifact
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(3, NUM_FRAMES, kps.size, 2)))
    x = x.float()

    export(eager_model(model_dir), cfg, model_dir / "model.onnx")

    reference = torch.jit.load(str(model_dir / "model.pt"))(x).detach()
    assert OnnxModel(model_dir / "model.onnx")(x) == pytest.approx(reference, abs=1e-4)
    assert isinstance(load_model(model_dir, "cpu"), OnnxModel)


def test_the_int8_model_keeps_the_input_and_output_interface(calibrated_artifact):
    model_dir, cfg, kps = calibrated_artifact
    export(eager_model(model_dir), cfg, model_dir / "fp32.onnx")

    quantize(model_dir / "fp32.onnx", model_dir / "int8.onnx")

    out = OnnxModel(model_dir / "int8.onnx")(torch.zeros(2, NUM_FRAMES, kps.size, 2))
    assert out.shape == (2, 5)


def test_parity_counts_top1_and_tau_decision_changes():
    reference = np.log(np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]))
    candidate = np.log(np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7]]))

    report = parity(reference, candidate, np.array([0, 0, 1]), tau=0.75)

    assert report["top1_agreement"] == pytest.approx(2 / 3)
    assert report["decision_agreement"] == pytest.approx(2 / 3)
    assert report["top1_accuracy"] == {"reference": 1.0, "candidate": pytest.approx(2 / 3)}


def test_the_phone_bundle_has_the_model_and_everything_preprocessing_needs(
    calibrated_artifact, tmp_path_factory
):
    model_dir, cfg, kps = calibrated_artifact
    export(eager_model(model_dir), cfg, model_dir / "model.onnx")
    labels = [{"id": i, "gloss": f"G{i}", "english": f"g {i}"} for i in range(5)]
    (model_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    out = tmp_path_factory.mktemp("bundle")

    phone_bundle(model_dir, out, "4:3")

    spec = json.loads((out / "phone.json").read_text(encoding="utf-8"))
    assert spec["keypoint_indices"] == kps.indices.tolist()
    assert spec["num_frames"] == NUM_FRAMES and spec["aspect_ref"] == "4:3"
    assert spec["confidence_threshold"] == 0.5
    assert spec["labels"][2] == {"gloss": "G2", "english": "g 2"}
    assert (out / "model.onnx").read_bytes() == (model_dir / "model.onnx").read_bytes()
