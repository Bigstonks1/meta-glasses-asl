"""Temperature scaling on synthetic logits and a tiny synthetic model (CPU, a few seconds)."""

import json

import numpy as np
import pytest
import torch

from asl_ml import calibrate, train
from asl_ml.synthetic import make_dataset


def test_fit_recovers_overconfidence_and_lowers_ece():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, (4000, 10))
    p = torch.softmax(torch.from_numpy(z), 1).numpy()
    y = np.array([rng.choice(10, p=row) for row in p])  # labels drawn from softmax(z)
    over = z * 3.0  # a model 3x too confident
    t = calibrate.fit_temperature(over, y)
    assert t == pytest.approx(3.0, rel=0.1)
    assert calibrate.nll(over, y, t) < calibrate.nll(over, y)
    assert calibrate.ece(over, y, t) < calibrate.ece(over, y) / 2


def test_calibrate_bakes_temperature_into_artifact(tmp_path):
    data = make_dataset(tmp_path / "data", clips_per_class=2)
    art = tmp_path / "art"
    train.main(
        [
            *("--config", str(data / "train.yaml"), "--data-root", str(data)),
            *("--artifacts-root", str(art), "--device", "cpu", "--epochs", "2"),
        ]
    )
    model_dir = art / "models/synthetic-transformer"
    config_before = (model_dir / "config.json").read_text()
    calibrate.main(["--model-dir", str(model_dir), "--data-root", str(data), "--device", "cpu"])

    rep = json.loads((model_dir / "calibration.json").read_text())
    t = rep["temperature"]
    assert t > 0 and rep["val_clips"] == 12
    assert rep["after"]["nll"] <= rep["before"]["nll"] + 1e-6
    assert (model_dir / "config.json").read_text() == config_before
    x = torch.randn(3, 16, 89, 2)
    cal = torch.jit.load(str(model_dir / "model.pt"))
    raw = torch.jit.load(str(model_dir / "model_uncalibrated.pt"))
    torch.testing.assert_close(cal(x), raw(x) / t)

    with pytest.raises(SystemExit, match="already calibrated"):
        calibrate.main(["--model-dir", str(model_dir), "--data-root", str(data)])
    calibrate.main(
        ["--model-dir", str(model_dir), "--data-root", str(data), "--device", "cpu", "--force"]
    )
    rep2 = json.loads((model_dir / "calibration.json").read_text())
    assert rep2["temperature"] == pytest.approx(t)  # refit from the uncalibrated model
    torch.testing.assert_close(torch.jit.load(str(model_dir / "model.pt"))(x), raw(x) / t)
