"""Synthetic stand-in for the ASL Citizen layout, for tests and pipeline dry runs (no real data).

    uv run python -m asl_ml.synthetic --out /tmp/asl-synth
    ASL_DATA_ROOT=/tmp/asl-synth uv run python -m asl_ml.train --config /tmp/asl-synth/train.yaml

Writes, under --out: asl_citizen/splits/{train,val,test}.csv (signer-disjoint),
landmarks/asl_citizen/clean/*.npz, vocab.json, and train.yaml (a tiny CPU config). Each class
moves the right hand along its own trajectory, with per-clip noise, so a model can learn it.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from asl_ml.landmarks import empty, part_slice, save_npz

GLOSSES = ["HELLO", "THANKYOU", "YES", "NO", "PLEASE1", "HELP"]


def synth_clip(label: int, rng: np.random.Generator, t: int = 40):
    lm = empty(t)
    lm.t_ms[:] = np.arange(t) * 33
    pose = np.tile(np.linspace([0.3, 0.2, 0.0], [0.7, 0.9, 0.0], 33), (t, 1, 1))
    pose[:, 11] = [0.4, 0.5, 0.0]  # shoulders
    pose[:, 12] = [0.6, 0.5, 0.0]
    lm.xyz[:, part_slice("pose")] = pose + rng.normal(0, 0.005, pose.shape)
    lm.pose_visibility[:] = 0.99
    phase = np.linspace(0, 2 * np.pi, t) * (1 + label % 3) + label
    center = np.stack([0.5 + 0.15 * np.cos(phase), 0.6 + 0.1 * np.sin(phase), 0 * phase], -1)
    hand = center[:, None, :] + rng.normal(0, 0.01, (t, 21, 3))
    lm.xyz[:, part_slice("right_hand")] = hand
    if label % 2:
        lm.xyz[:, part_slice("left_hand")] = hand[:, :, :] * [-1, 1, 1] + [1, 0, 0]
    lm.xyz[:, part_slice("face")] = 0.5 + rng.normal(0, 0.02, (t, 468, 3))
    return lm


def make_dataset(out: Path, clips_per_class: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out)
    lm_dir = out / "landmarks/asl_citizen/clean"
    split_dir = out / "asl_citizen/splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    signers = {"train": ["P1", "P2", "P3"], "val": ["P4"], "test": ["P5"]}
    n = 0
    for split, people in signers.items():
        rows = []
        for signer in people:
            for label, gloss in enumerate(GLOSSES):
                for _ in range(clips_per_class):
                    n += 1
                    video = f"{1000 + n}-{gloss.rstrip('0123456789')}.mp4"
                    save_npz(lm_dir / f"{Path(video).stem}.npz", synth_clip(label, rng), 30.0)
                    rows.append([signer, video, gloss, f"X_{label:02d}"])
        with open(split_dir / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Participant ID", "Video file", "Gloss", "ASL-LEX Code"])
            w.writerows(rows)
    vocab = {
        "glosses": [
            {
                "id": i,
                "gloss": g,
                "english": g.rstrip("0123456789").lower(),
                "source": "synthetic",
                "asl_citizen_glosses": [g],
            }
            for i, g in enumerate(GLOSSES)
        ]
    }
    (out / "vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")
    train_cfg = {
        "model_id": "synthetic-transformer",
        "architecture": "transformer",
        "keypoint_set": "hands_pose_lips",
        "normalization": "shoulder",
        "num_frames": 16,
        "confidence_threshold": 0.3,
        "seed": 0,
        "data": {
            "vocab": "vocab.json",
            "splits_dir": "asl_citizen/splits",
            "landmarks_dir": "landmarks/asl_citizen/clean",
        },
        "model": {"d_model": 32, "layers": 1, "heads": 2, "ff": 64, "dropout": 0.0},
        "train": {"epochs": 8, "batch_size": 16, "lr": 3e-3, "amp": False},
        "augment": {"rotation_deg": 5, "jitter": 0.005, "hand_dropout": 0.05},
    }
    (out / "train.yaml").write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips-per-class", type=int, default=4)
    a = p.parse_args(argv)
    print(f"wrote synthetic dataset to {make_dataset(a.out, a.clips_per_class)}")


if __name__ == "__main__":
    main()
