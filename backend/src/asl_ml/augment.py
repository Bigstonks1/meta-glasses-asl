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
"""

from dataclasses import dataclass

import numpy as np

from asl_ml.preprocess import KeypointSet, resample


@dataclass
class Augment:
    rotation_deg: float = 0.0
    scale: float = 0.0
    shear: float = 0.0
    jitter: float = 0.0
    speed: tuple[float, float] | None = None
    frame_drop: float = 0.0
    hand_dropout: float = 0.0
    seed: int | None = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    @classmethod
    def from_config(cls, cfg: dict | None, seed: int | None = None) -> "Augment | None":
        if not cfg:
            return None
        cfg = {k: v for k, v in cfg.items() if v}
        return cls(**cfg, seed=seed) if cfg else None

    def __call__(self, x: np.ndarray, kps: KeypointSet) -> np.ndarray:
        rng = self.rng
        x = x.copy()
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
