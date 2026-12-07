"""Export a model artifact to ONNX (fp32 and int8) for the phone, and check it.

    uv run --group onnx python -m asl_ml.onnx_export --model-dir <artifacts>/models/<id>

Writes <artifacts>/models/<id>-onnx-fp32/ and <id>-onnx-int8/, each a model artifact with
model.onnx (input "x", output "logits"), labels.json, vocab.json and
config.json (the source τ; choose int8's own τ on val with asl_ml.selective --write-threshold).
model.pt is a TorchScript trace whose attention runs a fused op that ONNX cannot export, so the
eager PoseTransformer is rebuilt from train_config.yaml and loaded with model.pt's weights
(temperature included). int8 is onnxruntime's dynamic quantization (weights int8, activations
quantized per call). Each artifact gets parity.json: how often it agrees with model.pt on the
clean val clips (top-1, and accept/fallback at the source τ).

Input "x": (B, num_frames, K, 2) for the transformer. For the Kaggle ISLR 1st architecture
(config `input` kaggle_islr) it is (1, T, 708) from asl_ml.kaggle_islr.kaggle_input, T <= 384.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from asl_ml.calibrate import TemperatureScaled
from asl_ml.data import build_items, data_root, gloss_to_label, load_vocab, read_split
from asl_ml.evaluate import predict_logits
from asl_ml.kaggle_islr import CENTER, MAX_LEN, NUM_POINTS_CHANNELS, POINTS, KaggleNet
from asl_ml.model_file import OnnxModel, load_model
from asl_ml.models import build_model
from asl_ml.preprocess import load_keypoint_set
from asl_ml.selective import softmax

VARIANTS = ("fp32", "int8")
KAGGLE = "kaggle-islr-1st"
COPIED = ("labels.json", "vocab.json")


def eager_model(model_dir: Path) -> torch.nn.Module:
    """model.pt's network as an eager module that ONNX can export."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    train = yaml.safe_load((model_dir / "train_config.yaml").read_text(encoding="utf-8"))
    labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
    if cfg["architecture"] == "transformer":
        kps = load_keypoint_set(cfg["keypoint_set"])
        inner = build_model("transformer", kps, len(labels), cfg["num_frames"], train.get("model"))
    elif cfg["architecture"] == KAGGLE:
        inner = KaggleNet(len(labels))
    else:
        raise SystemExit(f"unsupported architecture {cfg['architecture']!r}")
    traced = torch.jit.load(str(model_dir / "model.pt"), map_location="cpu")
    state = traced.state_dict()
    if "inv_t" in state:  # calibrated: model.pt returns logits / T
        model = TemperatureScaled(inner, 1.0 / float(state["inv_t"]))
    else:
        model = inner
    model.load_state_dict(state)
    return model.eval()


def export(model: torch.nn.Module, cfg: dict, path: Path) -> None:
    if cfg["architecture"] == KAGGLE:
        example = torch.zeros(1, 16, NUM_POINTS_CHANNELS)
        axes = {"x": {0: "batch", 1: "frames"}, "logits": {0: "batch"}}
    else:
        example = torch.zeros(1, cfg["num_frames"], load_keypoint_set(cfg["keypoint_set"]).size, 2)
        axes = {"x": {0: "batch"}, "logits": {0: "batch"}}
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention op has no ONNX form
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )


def quantize(fp32: Path, int8: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)


def phone_bundle(model_dir: Path, out: Path, aspect_ref: str) -> dict:
    """Copy model.onnx to `out` and write phone.json (what preprocessing and the decision need)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
    common = {
        "model_id": cfg["model_id"],
        "aspect_ref": aspect_ref,
        "confidence_threshold": cfg["confidence_threshold"],
        "labels": [{"gloss": g["gloss"], "english": g["english"]} for g in labels],
    }
    if cfg.get("input") == "kaggle_islr":
        spec = {
            **common,
            "input": "kaggle_islr",
            "keypoint_indices": list(POINTS),
            "center_index": CENTER,
            "max_frames": MAX_LEN,
        }
    else:
        spec = {
            **common,
            "num_frames": cfg["num_frames"],
            "keypoint_indices": load_keypoint_set(cfg["keypoint_set"]).indices.tolist(),
            "normalization": cfg["normalization"],
            "fill": cfg.get("fill", "zero"),
        }
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_dir / "model.onnx", out / "model.onnx")
    (out / "phone.json").write_text(json.dumps(spec) + "\n", encoding="utf-8")
    return spec


def parity(reference: np.ndarray, candidate: np.ndarray, y: np.ndarray, tau: float) -> dict:
    """Agreement of a candidate's logits with the reference's on the same clips."""
    p_ref, p_new = softmax(reference), softmax(candidate)
    accept_ref, accept_new = p_ref.max(1) >= tau, p_new.max(1) >= tau
    return {
        "clips": len(y),
        "max_abs_prob_diff": float(np.abs(p_ref - p_new).max()),
        "top1_agreement": float((p_ref.argmax(1) == p_new.argmax(1)).mean()),
        "decision_agreement": float((accept_ref == accept_new).mean()),
        "tau": tau,
        "top1_accuracy": {
            "reference": float((p_ref.argmax(1) == y).mean()),
            "candidate": float((p_new.argmax(1) == y).mean()),
        },
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--val-landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--val-csv", default="asl_citizen/splits/val.csv")
    p.add_argument("--bundle-to", type=Path, help="write the phone bundle of an ONNX artifact")
    p.add_argument("--aspect-ref", default="4:3", help="frame shape the server corrects to")
    a = p.parse_args(argv)
    if a.bundle_to:
        spec = phone_bundle(a.model_dir, a.bundle_to, a.aspect_ref)
        print(f"{a.bundle_to}: {spec['model_id']}, tau {spec['confidence_threshold']:.4f}")
        return

    src = a.model_dir
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    root = data_root(a.data_root)
    g2l = gloss_to_label(load_vocab(src / "vocab.json"))
    items, _ = build_items(read_split(root / a.val_csv), root / a.val_landmarks, g2l)
    if not items:
        raise SystemExit(f"no val clips with landmarks under {root / a.val_landmarks}")
    paths, y = [it.path for it in items], np.array([it.label for it in items])
    cpu = torch.device("cpu")
    reference = predict_logits(load_model(src, cpu), cfg, paths, cpu)

    model = eager_model(src)
    dirs = {v: src.parent / f"{cfg['model_id']}-onnx-{v}" for v in VARIANTS}
    for d in dirs.values():
        d.mkdir(exist_ok=True)
        for name in COPIED:
            shutil.copy2(src / name, d / name)
    export(model, cfg, dirs["fp32"] / "model.onnx")
    quantize(dirs["fp32"] / "model.onnx", dirs["int8"] / "model.onnx")

    for variant, d in dirs.items():
        out_cfg = {**cfg, "model_id": d.name, "source_model": cfg["model_id"]}
        (d / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        logits = predict_logits(OnnxModel(d / "model.onnx"), cfg, paths, cpu)
        report = {
            "source_model": cfg["model_id"],
            "variant": variant,
            "val": f"{a.val_csv} ({a.val_landmarks})",
            "bytes": (d / "model.onnx").stat().st_size,
            **parity(reference, logits, y, cfg["confidence_threshold"]),
        }
        (d / "parity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report))


if __name__ == "__main__":
    main()
