"""Landmarks -> model input, shared by training, eval, and the server.

Steps: normalize (on the full 543-point array) -> select keypoints (x, y only) -> optional
augmentation -> resample to num_frames -> NaN (missing) -> 0. Output: (num_frames, K, 2) float32.
The model input is (B, num_frames, K, 2).
"""

import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import yaml

from asl_ml.landmarks import PARTS, Landmarks

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
NORMALIZATIONS = ("none", "shoulder")


@dataclass(frozen=True)
class KeypointSet:
    name: str
    indices: np.ndarray  # (K,) into the 543-point layout
    groups: dict[str, np.ndarray]  # part name -> positions within the K list
    center: int | None = None
    inward_edges: list[list[int]] | None = None

    @property
    def size(self) -> int:
        return len(self.indices)


@cache
def load_keypoint_set(name: str, path: Path = CONFIGS_DIR / "keypoint_sets.yaml") -> KeypointSet:
    sets = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if name not in sets:
        raise KeyError(f"unknown keypoint_set {name!r} (known: {', '.join(sets)})")
    spec = sets[name]
    indices, groups = [], {}
    for part, sel in spec["parts"].items():
        start, n = PARTS[part]
        local = list(range(n)) if sel == "all" else list(sel)
        if any(not 0 <= i < n for i in local):
            raise ValueError(f"{name}.{part}: index out of range 0..{n - 1}")
        groups[part] = np.arange(len(indices), len(indices) + len(local))
        indices += [start + i for i in local]
    return KeypointSet(
        name=name,
        indices=np.array(indices),
        groups=groups,
        center=spec.get("center"),
        inward_edges=spec.get("inward_edges"),
    )


def normalize(xy: np.ndarray, method: str) -> np.ndarray:
    """xy: (T, 543, 2). 'shoulder': center on the clip-mean shoulder midpoint and divide by the
    clip-mean shoulder width (as ASL Citizen's ST-GCN does), ignoring frames without a pose."""
    if method == "none":
        return xy
    if method != "shoulder":
        raise ValueError(f"unknown normalization {method!r} (known: {NORMALIZATIONS})")
    pose = PARTS["pose"][0]
    ls, rs = xy[:, pose + 11], xy[:, pose + 12]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice" on no-pose clips
        center = np.nanmean((ls + rs) / 2, axis=0)
        width = np.nanmean(np.linalg.norm(ls - rs, axis=-1))
    if not np.all(np.isfinite(center)) or not np.isfinite(width) or width < 1e-6:
        return xy - 0.5  # no usable pose in the clip: just center the image coordinates
    return (xy - center) / width


def resample(x: np.ndarray, num_frames: int) -> np.ndarray:
    """Nearest-index resampling along time to exactly num_frames (up- or down-sampling)."""
    idx = np.linspace(0, len(x) - 1, num_frames).round().astype(int)
    return x[idx]


def preprocess(
    lm: Landmarks,
    kps: KeypointSet,
    normalization: str,
    num_frames: int,
    augment=None,
) -> np.ndarray:
    x = select(lm, kps, normalization)
    if augment is not None:
        x = augment(x, kps)
    return finalize(x, num_frames)


def select(lm: Landmarks, kps: KeypointSet, normalization: str) -> np.ndarray:
    """Normalize and select keypoints: (T, K, 2) float32 with NaN kept."""
    xy = normalize(lm.xyz[:, :, :2].astype(np.float32), normalization)
    return xy[:, kps.indices].astype(np.float32)


def finalize(x: np.ndarray, num_frames: int) -> np.ndarray:
    return np.nan_to_num(resample(x, num_frames), nan=0.0).astype(np.float32)
