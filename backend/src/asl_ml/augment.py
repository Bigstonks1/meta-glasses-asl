"""Landmark-level augmentations on a selected, normalized clip (T, K, 2) with NaN = missing.

Every augmentation is off unless its config value is set (0 / null disables it). Config keys
(the `augment:` block of a training YAML):
    rotation_deg  uniform rotation in [-v, v] degrees about the clip's mean point
    scale         uniform scale factor in [1 - v, 1 + v]
    shear         uniform x-shear coefficient in [-v, v]
    jitter        Gaussian noise std per coordinate (normalized units)
    speed         [lo, hi]: resample the clip to round(T * U(lo, hi)) frames
    frame_drop    probability of dropping each frame (at least 2 frames are kept)
    hand_dropout  probability, per hand, of removing that hand for the whole clip
    aspect        y scale factor log-uniform in [1/v, v] (a frame shape that is not corrected)
    view_deg      [yaw, pitch]: rotate the 3D skeleton about the shoulder midpoint by uniform
                  angles in [-yaw, yaw] and [-pitch, pitch] degrees, project it orthographically,
                  and normalize it again on the shoulders (a camera at another angle). It needs
                  (T, K, 3) input (preprocess.select with_z) and a keypoint set with both
                  shoulders; it returns (T, K, 2). Units assume 4:3 frames (REF_ASPECT).
"""

from dataclasses import dataclass

import numpy as np

from asl_ml.landmarks import PARTS
from asl_ml.preprocess import KeypointSet, resample

REF_ASPECT = 4 / 3


@dataclass
class Augment:
    rotation_deg: float = 0.0
    scale: float = 0.0
    shear: float = 0.0
    jitter: float = 0.0
    speed: tuple[float, float] | None = None
    frame_drop: float = 0.0
    hand_dropout: float = 0.0
    aspect: float = 0.0
    view_deg: tuple[float, float] | None = None
    seed: int | None = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    @classmethod
    def from_config(cls, cfg: dict | None, seed: int | None = None) -> "Augment | None":
        if not cfg:
            return None
        cfg = {k: v for k, v in cfg.items() if v}
        return cls(**cfg, seed=seed) if cfg else None

    @property
    def needs_z(self) -> bool:
        return self.view_deg is not None

    def __call__(self, x: np.ndarray, kps: KeypointSet) -> np.ndarray:
        rng = self.rng
        if self.view_deg is not None:
            yaw, pitch = (rng.uniform(-v, v) for v in self.view_deg)
            x = rotate_view(x, kps, yaw, pitch)
        x = x[..., :2].copy()
        if self.aspect:
            x[..., 1] *= np.exp(rng.uniform(-np.log(self.aspect), np.log(self.aspect)))
        if self.rotation_deg or self.scale or self.shear:
            a = np.deg2rad(rng.uniform(-self.rotation_deg, self.rotation_deg))
            s = rng.uniform(1 - self.scale, 1 + self.scale)
            sh = rng.uniform(-self.shear, self.shear)
            m = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            m = m @ np.array([[1.0, sh], [0.0, 1.0]])
            c = np.nanmean(x, axis=(0, 1)) if not np.isnan(x).all() else np.zeros(2)
            x = (x - c) @ m.T.astype(np.float32) + c
        if self.jitter:
            x = x + rng.normal(0, self.jitter, x.shape).astype(np.float32)
        if self.speed:
            lo, hi = self.speed
            x = resample(x, max(2, round(len(x) * rng.uniform(lo, hi))))
        if self.frame_drop and len(x) > 2:
            keep = rng.random(len(x)) >= self.frame_drop
            if keep.sum() >= 2:
                x = x[keep]
        if self.hand_dropout:
            for part in ("left_hand", "right_hand"):
                if part in kps.groups and rng.random() < self.hand_dropout:
                    x[:, kps.groups[part]] = np.nan
        return x.astype(np.float32)


def shoulder_positions(kps: KeypointSet) -> tuple[int, int]:
    pose = PARTS["pose"][0]
    found = [np.nonzero(kps.indices == pose + i)[0] for i in (11, 12)]
    if any(len(f) == 0 for f in found):
        raise ValueError(f"keypoint set {kps.name} has no shoulders; view_deg needs them")
    return int(found[0][0]), int(found[1][0])


def rotate_view(x: np.ndarray, kps: KeypointSet, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """(T, K, 3) shoulder-normalized skeleton -> (T, K, 2) seen from a camera turned by yaw
    (about the vertical axis) and pitch (about the horizontal axis), normalized on the shoulders."""
    ls, rs = shoulder_positions(kps)
    p = x.astype(np.float64).copy()
    p[..., 1] /= REF_ASPECT  # y in the same units as x and z
    a, b = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    yaw = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    pitch = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    p = p @ (pitch @ yaw).T
    xy = p[..., :2]
    xy[..., 1] *= REF_ASPECT
    with np.errstate(invalid="ignore"):
        center = np.nanmean((xy[:, ls] + xy[:, rs]) / 2, axis=0)
        width = np.nanmean(np.linalg.norm(xy[:, ls] - xy[:, rs], axis=-1))
    if not np.all(np.isfinite(center)) or not np.isfinite(width) or width < 1e-6:
        return x[..., :2].astype(np.float32)
    return ((xy - center) / width).astype(np.float32)
