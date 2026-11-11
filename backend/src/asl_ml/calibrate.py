"""Temperature scaling: fit one temperature T on the clean VAL split and bake it into model.pt.

    uv run python -m asl_ml.calibrate --model-dir <artifacts>/models/<id> [--force]
    # then re-pick tau on val with the calibrated scores and store it in config.json:
    uv run python -m asl_ml.evaluate --model-dir <artifacts>/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean --select-threshold 0.90 --write-threshold

T minimizes the negative log-likelihood of the val clips (same preprocessing as evaluate and
the server). The original model is moved to model_uncalibrated.pt and model.pt becomes a
TorchScript wrapper returning logits / T, so the server, evaluate and config.json are unchanged
(top-1 never changes; only the scores, and so tau and coverage, do). calibration.json records T
and val NLL / ECE before and after. Refuses to run if model_uncalibrated.pt exists, unless
--force, which refits from model_uncalibrated.pt.
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from asl_ml.data import build_items, data_root, gloss_to_label, load_vocab, read_split
from asl_ml.landmarks import load_npz
from asl_ml.preprocess import model_input
from asl_ml.train import pick_device

UNCALIBRATED = "model_uncalibrated.pt"
N_BINS = 15


class TemperatureScaled(nn.Module):
    def __init__(self, inner: nn.Module, temperature: float):
        super().__init__()
        self.inner = inner
        self.register_buffer("inv_t", torch.tensor(1.0 / temperature))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x) * self.inv_t


def logits_for(model, cfg: dict, paths: list[Path], device, batch_size: int = 64) -> np.ndarray:
    if cfg.get("num_frames") is None:  # variable-length input: one clip at a time, unpadded
        batch_size = 1
    out = []
    for i in range(0, len(paths), batch_size):
        x = np.stack([model_input(load_npz(p)[0], cfg) for p in paths[i : i + batch_size]])
        with torch.no_grad():
            out.append(model(torch.from_numpy(x).to(device)).float().cpu().numpy())
    return np.concatenate(out)


def _labels(y: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(y, np.int64))


def nll(logits: np.ndarray, y: np.ndarray, t: float = 1.0) -> float:
    return float(nn.functional.cross_entropy(torch.from_numpy(logits) / t, _labels(y)))


def ece(logits: np.ndarray, y: np.ndarray, t: float = 1.0, n_bins: int = N_BINS) -> float:
    """Expected calibration error of the top-1 confidence (equal-width bins)."""
    p = torch.softmax(torch.from_numpy(logits) / t, 1).numpy()
    conf, correct = p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(
        sum(
            abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
            for b in range(n_bins)
            if (bins == b).any()
        )
    )


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z, t = torch.from_numpy(logits).double(), _labels(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def calibrate(
    model_dir: Path,
    data_dir: Path,
    val_landmarks: str = "landmarks/asl_citizen/clean",
    val_csv: str = "asl_citizen/splits/val.csv",
    device: str = "auto",
    force: bool = False,
) -> dict:
    uncal = model_dir / UNCALIBRATED
    if uncal.exists() and not force:
        raise SystemExit(f"{uncal} exists: already calibrated (use --force to refit from it)")
    source = uncal if uncal.exists() else model_dir / "model.pt"
    dev = pick_device(device)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    g2l = gloss_to_label(load_vocab(model_dir / "vocab.json"))
    items, _ = build_items(read_split(data_dir / val_csv), data_dir / val_landmarks, g2l)
    if not items:
        raise SystemExit(f"no val clips with landmarks under {data_dir / val_landmarks}")
    model = torch.jit.load(str(source), map_location=dev).eval()
    logits = logits_for(model, cfg, [it.path for it in items], dev)
    y = np.array([it.label for it in items], np.int64)

    t = fit_temperature(logits, y)
    report = {
        "temperature": t,
        "fitted_on": f"{val_csv} ({val_landmarks})",
        "val_clips": len(y),
        "before": {"nll": nll(logits, y), "ece": ece(logits, y)},
        "after": {"nll": nll(logits, y, t), "ece": ece(logits, y, t)},
        "uncalibrated_model": UNCALIBRATED,
        "fitted_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    bake_temperature(model_dir, source, t, report)
    return report


def bake_temperature(model_dir: Path, source: Path, t: float, report: dict) -> None:
    """model.pt becomes a wrapper returning logits / T; the original moves to UNCALIBRATED."""
    uncal = model_dir / UNCALIBRATED
    inner = torch.jit.load(str(source), map_location="cpu").eval()
    wrapped = torch.jit.script(TemperatureScaled(inner, t).eval())
    tmp = model_dir / "model.tmp.pt"
    wrapped.save(str(tmp))
    if not uncal.exists():
        os.replace(model_dir / "model.pt", uncal)
    os.replace(tmp, model_dir / "model.pt")
    (model_dir / "calibration.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--val-landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--val-csv", default="asl_citizen/splits/val.csv")
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true", help="refit from model_uncalibrated.pt")
    a = p.parse_args(argv)
    r = calibrate(
        a.model_dir, data_root(a.data_root), a.val_landmarks, a.val_csv, a.device, a.force
    )
    b, f = r["before"], r["after"]
    print(
        f"T = {r['temperature']:.4f} on {r['val_clips']} val clips: "
        f"NLL {b['nll']:.4f} -> {f['nll']:.4f}, ECE {b['ece']:.4f} -> {f['ece']:.4f}. "
        "Now re-pick tau: asl_ml.evaluate --select-threshold 0.90 --write-threshold"
    )


if __name__ == "__main__":
    main()
