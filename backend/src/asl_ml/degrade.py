"""Simulated glasses-domain video degradations (PRD §8.3), streamed straight into extraction.

    uv run python -m asl_ml.degrade --vocab configs/vocab_250.json --condition all --workers 8
    uv run python -m asl_ml.degrade --vocab configs/vocab_250.json --condition crf36 \\
        --condition glasses_like --split test --split train [--save-videos DIR] [--limit N]

For each condition in configs/degradations.yaml, every selected clip is decoded, degraded in
memory, and run through the same Holistic extraction as asl_ml.extract; landmarks go to
<data>/landmarks/asl_citizen/<condition>/<stem>.npz. Degraded videos are not written by default
(saves ~1 GB per condition and avoids an extra lossy encode for non-CRF conditions);
--save-videos DIR also writes them as near-lossless H.264 (CRF 18) for inspection.
Resumable (existing .npz are skipped), multiprocess, deterministic per (seed, condition, clip).
ffmpeg: the one on PATH, else the imageio-ffmpeg wheel's binary.
"""

import argparse
import os
import shutil
import subprocess
import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import yaml

from asl_ml.data import data_root
from asl_ml.extract import run_batch, select_videos
from asl_ml.preprocess import CONFIGS_DIR, parse_aspect

DEFAULT_CONFIG = CONFIGS_DIR / "degradations.yaml"


@cache
def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run_ffmpeg(args: list[str], data: bytes) -> bytes:
    r = subprocess.run([ffmpeg_exe(), "-v", "error", *args], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='replace')[-500:]}")
    return r.stdout


def _raw_input(frames: list[np.ndarray], fps: float) -> list[str]:
    h, w = frames[0].shape[:2]
    return ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0"]


def _x264(crf: int) -> list[str]:
    # One thread: deterministic output and no oversubscription inside the worker pool.
    return "-c:v libx264 -preset medium -threads 1 -pix_fmt yuv420p -crf".split() + [str(crf)]


def _even(frames: list[np.ndarray]) -> np.ndarray:
    """yuv420p needs even dimensions: pad the last row/column by edge replication."""
    x = np.stack(frames)
    h, w = x.shape[1:3]
    return np.pad(x, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")


def h264_roundtrip(frames: list[np.ndarray], fps: float, crf: int) -> list[np.ndarray]:
    """Encode RGB frames with libx264 at this CRF and decode them again, in memory."""
    h, w = frames[0].shape[:2]
    x = _even(frames)
    stream = _run_ffmpeg(
        [*_raw_input(list(x), fps), *_x264(crf), "-f", "h264", "pipe:1"],
        x.tobytes(),
    )
    raw = _run_ffmpeg(
        ["-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], stream
    )
    out = np.frombuffer(raw, np.uint8).reshape(-1, *x.shape[1:])
    if len(out) != len(frames):
        raise RuntimeError(f"h264 round trip returned {len(out)} frames, expected {len(frames)}")
    return list(out[:, :h, :w].copy())


def write_h264(path: Path, frames: list[np.ndarray], fps: float, crf: int = 18) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = _even(frames)
    _run_ffmpeg([*_raw_input(list(x), fps), *_x264(crf), "-y", str(path)], x.tobytes())


def subsample_fps(frames: list[np.ndarray], fps: float, target: float):
    if target >= fps:
        return frames, fps
    n = max(1, int(len(frames) * target / fps))
    idx = np.minimum(np.round(np.arange(n) * fps / target).astype(int), len(frames) - 1)
    return [frames[i] for i in idx], float(target)


def downscale(frames: list[np.ndarray], short_side: int) -> list[np.ndarray]:
    import cv2

    h, w = frames[0].shape[:2]
    if min(h, w) <= short_side:
        return frames
    s = short_side / min(h, w)
    size = (round(w * s), round(h * s))
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]


def pad_to_aspect(frames: list[np.ndarray], aspect: float) -> list[np.ndarray]:
    """Center each frame on a black canvas of the given width / height (no scaling)."""
    h, w = frames[0].shape[:2]
    cw, ch = max(w, round(h * aspect)), max(h, round(w / aspect))
    top, left = (ch - h) // 2, (cw - w) // 2
    out = []
    for f in frames:
        c = np.zeros((ch, cw, *f.shape[2:]), f.dtype)
        c[top : top + h, left : left + w] = f
        out.append(c)
    return out


def viewpoint_homography(w: int, h: int, pitch_deg: float, scale: float, shift: tuple):
    """Tilt the image plane about its horizontal center line by pitch_deg (bottom away from the
    camera, focal length ~0.9 w, i.e. ~60 deg HFOV), then zoom about the center and shift."""
    import cv2

    f, cx, cy = 0.9 * w, w / 2, h / 2
    t = np.deg2rad(pitch_deg)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = []
    for x, y in src:
        dx, dy = x - cx, y - cy
        z = f + dy * np.sin(t)
        u, v = f * dx / z, f * dy * np.cos(t) / z
        dst.append([cx + scale * u + shift[0] * w, cy + scale * v + shift[1] * h])
    return cv2.getPerspectiveTransform(src, np.float32(dst))


def motion_affines(n: int, w: int, h: int, fps: float, cfg: dict, rng) -> np.ndarray:
    """(n, 3, 3) per-frame affines: smoothed Gaussian noise with the configured std."""
    import cv2

    sigma = max(cfg.get("smooth_s", 0.3) * fps, 1e-6)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= np.sqrt((k**2).sum())  # unit-variance output for unit-variance white noise
    noise = rng.normal(0, 1, (n + 2 * r, 3))
    walk = np.stack([np.convolve(noise[:, j], k, mode="valid") for j in range(3)], 1)
    out = np.tile(np.eye(3), (n, 1, 1))
    for i, (a, tx, ty) in enumerate(walk):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a * cfg.get("rotation_deg", 0.0), 1.0)
        m[0, 2] += tx * cfg.get("shift", 0.0) * w
        m[1, 2] += ty * cfg.get("shift", 0.0) * h
        out[i, :2] = m
    return out


@dataclass(frozen=True)
class Degradation:
    """One condition from degradations.yaml; called as transform(frames, fps, clip_id)."""

    name: str
    resolution: int | None = None
    fps: float | None = None
    crf: int | None = None
    viewpoint: dict | None = None
    motion: dict | None = None
    frame: str | None = None
    seed: int = 0

    def rng(self, clip_id: str) -> np.random.Generator:
        return np.random.default_rng(zlib.crc32(f"{self.seed}:{self.name}:{clip_id}".encode()))

    def __call__(self, frames: list[np.ndarray], fps: float, clip_id: str):
        import cv2

        rng = self.rng(clip_id)
        if self.fps:
            frames, fps = subsample_fps(frames, fps, self.fps)
        if self.frame:
            frames = pad_to_aspect(frames, parse_aspect(self.frame))
        if self.viewpoint or self.motion:
            h, w = frames[0].shape[:2]
            m = np.tile(np.eye(3), (len(frames), 1, 1))
            if self.viewpoint:
                v = self.viewpoint
                hom = viewpoint_homography(
                    w,
                    h,
                    rng.uniform(*v.get("pitch_deg", (0, 0))),
                    rng.uniform(*v.get("scale", (1, 1))),
                    rng.uniform(-v.get("shift", 0), v.get("shift", 0), 2),
                )
                m = m @ hom
            if self.motion:
                m = motion_affines(len(frames), w, h, fps, self.motion, rng) @ m
            frames = [cv2.warpPerspective(f, mi, (w, h)) for f, mi in zip(frames, m, strict=True)]
        if self.resolution:
            frames = downscale(frames, self.resolution)
        if self.crf is not None:
            frames = h264_roundtrip(frames, fps, self.crf)
        return frames, fps


def load_conditions(path: Path = DEFAULT_CONFIG) -> dict[str, Degradation]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 0))
    return {
        name: Degradation(name=name, seed=seed, **(spec or {}))
        for name, spec in cfg["conditions"].items()
    }


@dataclass(frozen=True)
class SaveThenDegrade:
    """Picklable transform wrapper that also writes the degraded clip for inspection."""

    degradation: Degradation
    video_dir: Path

    def __call__(self, frames, fps, clip_id):
        frames, fps = self.degradation(frames, fps, clip_id)
        write_h264(self.video_dir / f"{clip_id}.mp4", frames, fps)
        return frames, fps


def main(argv=None) -> None:
    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--condition", action="append", required=True, help="condition name (repeat) or 'all'"
    )
    p.add_argument("--videos", type=Path, default=root / "asl_citizen/videos")
    p.add_argument("--out-root", type=Path, default=root / "landmarks/asl_citizen")
    p.add_argument("--vocab", type=Path, default=None, help="only clips of this vocab's glosses")
    p.add_argument("--splits-dir", type=Path, default=root / "asl_citizen/splits")
    p.add_argument(
        "--split",
        action="append",
        default=None,
        help="split(s) to degrade with --vocab (default: test; add train for E3 augmentation)",
    )
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--limit", type=int, default=None, help="at most N clips per condition")
    p.add_argument("--save-videos", type=Path, default=None, help="also write <DIR>/<cond>/*.mp4")
    a = p.parse_args(argv)

    conditions = load_conditions(a.config)
    names = list(conditions) if a.condition == ["all"] else a.condition
    unknown = [n for n in names if n not in conditions]
    if unknown:
        raise SystemExit(f"unknown condition(s) {unknown}; known: {', '.join(conditions)}")
    videos = select_videos(a.videos, a.vocab, a.splits_dir, a.split or ["test"])
    print(f"ffmpeg: {ffmpeg_exe()}", flush=True)

    todo, done = [], 0
    for name in names:
        transform = conditions[name]
        if a.save_videos:
            transform = SaveThenDegrade(transform, a.save_videos / name)
        out = a.out_root / name
        items = [(v, out / f"{v.stem}.npz", transform) for v in videos]
        pending = [it for it in items if not it[1].exists()]
        done += len(items) - len(pending)
        todo += pending[: a.limit]
    print(
        f"{len(names)} condition(s) x {len(videos)} clips: {done} already done, "
        f"{len(todo)} to extract with {a.workers} workers -> {a.out_root}",
        flush=True,
    )
    if run_batch(todo, a.workers, a.out_root / "degrade_failures.csv"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
