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
    center, width = shoulder_frame(xy[:, pose + 11], xy[:, pose + 12])
    return (xy - center) / width


def shoulder_frame(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, float]:
    """Clip-mean (center, width) from the (T, 2) shoulders, ignoring NaN frames; no usable pose
    in the clip -> (0.5, 1.0), i.e. just center the image coordinates."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice" on no-pose clips
        center = np.nanmean((left + right) / 2, axis=0)
        width = np.nanmean(np.linalg.norm(left - right, axis=-1))
    if not np.all(np.isfinite(center)) or not np.isfinite(width) or width < 1e-6:
        return np.full(2, 0.5, np.float32), 1.0
    return center, width


def parse_aspect(spec: str) -> float:
    """'4:3' or '640x480' -> width / height."""
    for sep in (":", "x"):
        if sep in spec:
            w, h = (float(v) for v in spec.split(sep))
            if w > 0 and h > 0:
                return w / h
    raise ValueError(f"aspect must look like 4:3 or 640x480, got {spec!r}")


def correct_aspect(lm: Landmarks, width: int, height: int, ref_aspect: float) -> Landmarks:
    """Give landmarks from a width x height frame the geometry of a ref_aspect (w/h) frame.

    MediaPipe x and y are fractions of the frame's width and height, so the frame shape
    distorts the geometry: a unit of y spans `height` px, a unit of x spans `width` px.
    Scaling y by ref_aspect * height / width removes that difference (1 for a 640x480 frame
    against 4:3, 2.37 for a 360x640 portrait frame). Shoulder normalization is
    translation-invariant, so scaling about y = 0 is fine. z is left alone (models use x, y).
    """
    k = ref_aspect * height / width
    if abs(k - 1) < 1e-9:
        return lm
    xyz = lm.xyz.copy()
    xyz[..., 1] *= k
    return Landmarks(xyz=xyz, pose_visibility=lm.pose_visibility, t_ms=lm.t_ms)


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


def model_input(lm: Landmarks, cfg: dict) -> np.ndarray:
    """One clip's input for a model artifact: from config.json's fields, or, for the comparison
    retrains of external architectures, that baseline's own preprocessing (config `input`)."""
    if cfg.get("input"):
        from asl_ml.baselines import INPUTS

        return INPUTS[cfg["input"]](lm)
    kps = load_keypoint_set(cfg["keypoint_set"])
    return preprocess(lm, kps, cfg["normalization"], cfg["num_frames"])


def select(lm: Landmarks, kps: KeypointSet, normalization: str) -> np.ndarray:
    """Normalize and select keypoints: (T, K, 2) float32 with NaN kept."""
    xy = normalize(lm.xyz[:, :, :2].astype(np.float32), normalization)
    return xy[:, kps.indices].astype(np.float32)


def finalize(x: np.ndarray, num_frames: int) -> np.ndarray:
    return np.nan_to_num(resample(x, num_frames), nan=0.0).astype(np.float32)
