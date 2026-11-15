"""Full MediaPipe Holistic landmarks as arrays, and the on-disk cache format.

Layout (Kaggle ISLR order): 543 points per frame, x/y/z, NaN where a part was not detected.
    face        0..467
    left_hand   468..488
    pose        489..521   (pose visibility is kept separately, shape (T, 33))
    right_hand  522..542

Cache file: one compressed .npz per clip with keys xyz (T,543,3) float32, pose_visibility
(T,33) float32, t_ms (T,) int64, fps () float32, and optionally frame_size (2,) int32 = the
source frame's (width, height), needed for aspect correction (written by the server's landmark
store; absent from the ASL Citizen cache, whose sizes aspect_eval reads from the videos).
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARTS = {"face": (0, 468), "left_hand": (468, 21), "pose": (489, 33), "right_hand": (522, 21)}
N_POINTS = 543


def part_slice(part: str) -> slice:
    start, n = PARTS[part]
    return slice(start, start + n)


@dataclass
class Landmarks:
    xyz: np.ndarray  # (T, 543, 3) float32, NaN = missing
    pose_visibility: np.ndarray  # (T, 33) float32, NaN = no pose
    t_ms: np.ndarray  # (T,) int64

    def __len__(self) -> int:
        return len(self.xyz)

    def hands_detected(self) -> np.ndarray:
        """(T,) bool: at least one hand detected in the frame."""
        lh = ~np.isnan(self.xyz[:, part_slice("left_hand"), 0]).all(axis=1)
        rh = ~np.isnan(self.xyz[:, part_slice("right_hand"), 0]).all(axis=1)
        return lh | rh


def empty(t: int) -> Landmarks:
    return Landmarks(
        xyz=np.full((t, N_POINTS, 3), np.nan, np.float32),
        pose_visibility=np.full((t, 33), np.nan, np.float32),
        t_ms=np.zeros(t, np.int64),
    )


def from_frames(frames) -> Landmarks:
    """From API LandmarkFrame objects (or dicts with the same keys)."""

    def get(f, key):
        return f.get(key) if isinstance(f, dict) else getattr(f, key)

    lm = empty(len(frames))
    for i, f in enumerate(frames):
        lm.t_ms[i] = get(f, "t_ms")
        pose = np.asarray(get(f, "pose"), np.float32)
        lm.xyz[i, part_slice("pose")] = pose[:, :3]
        lm.pose_visibility[i] = pose[:, 3]
        for part in ("left_hand", "right_hand", "face"):
            pts = get(f, part)
            if pts is not None:
                lm.xyz[i, part_slice(part)] = np.asarray(pts, np.float32)
    return lm


def save_npz(
    path: str | Path, lm: Landmarks, fps: float, frame_size: tuple[int, int] | None = None
) -> None:
    """Atomic write (tmp file + rename) so an interrupted batch run never leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    extra = {} if frame_size is None else {"frame_size": np.asarray(frame_size, np.int32)}
    np.savez_compressed(
        tmp,
        xyz=lm.xyz,
        pose_visibility=lm.pose_visibility,
        t_ms=lm.t_ms,
        fps=np.float32(fps),
        **extra,
    )
    os.replace(tmp, path)


def load_frame_size(path: str | Path) -> tuple[int, int] | None:
    """(width, height) of the source frames, if the file records it."""
    with np.load(path) as z:
        if "frame_size" not in z:
            return None
        w, h = (int(v) for v in z["frame_size"])
        return w, h


def load_npz(path: str | Path) -> tuple[Landmarks, float]:
    with np.load(path) as z:
        lm = Landmarks(xyz=z["xyz"], pose_visibility=z["pose_visibility"], t_ms=z["t_ms"])
        return lm, float(z["fps"])
