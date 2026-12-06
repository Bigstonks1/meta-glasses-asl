"""Load a model artifact's network for evaluation: model.onnx if present, else model.pt."""

from pathlib import Path

import numpy as np
import torch


class OnnxModel:
    """An ONNX file called like the TorchScript model: torch (B, T, K, 2) in, logits out (CPU)."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        (logits,) = self.session.run(["logits"], {"x": x.cpu().numpy().astype(np.float32)})
        return torch.from_numpy(logits)


def load_model(model_dir: Path, device) -> object:
    """model.onnx when the artifact has one, else TorchScript model.pt."""
    if (model_dir / "model.onnx").exists():
        return OnnxModel(model_dir / "model.onnx")
    return torch.jit.load(str(model_dir / "model.pt"), map_location=device).eval()
