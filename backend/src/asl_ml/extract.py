"""Batch video -> full Holistic landmarks cache (one compressed .npz per clip; asl_ml.landmarks).

    uv run python -m asl_ml.extract   # data/asl_citizen/videos -> data/landmarks/asl_citizen/clean
    uv run python -m asl_ml.extract --videos DIR --out DIR --workers 8 \\
        [--vocab configs/vocab_250.json]

Resumable: clips whose .npz already exists are skipped, and files are written atomically.
Failures are listed in <out>/extract_failures.csv and retried on the next run.
"""

import argparse
import csv
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

from asl_ml.data import data_root, gloss_to_label, load_vocab, read_split
from asl_ml.landmarks import save_npz

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def read_video_rgb(path: Path):
    """(RGB frames, fps). Read eagerly: clips are a few seconds long."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def extract_one(args: tuple[Path, Path]) -> tuple[str, str | None]:
    video, out = args
    from asl_ml import holistic

    try:
        frames, fps = read_video_rgb(video)
        if not frames:
            raise ValueError("no frames decoded")
        lm = holistic.extract(frames, [round(i * 1000 / fps) for i in range(len(frames))])
        save_npz(out, lm, fps)
        return video.name, None
    except Exception as e:  # keep the batch going; report at the end
        return video.name, f"{type(e).__name__}: {e}"


def plan(videos_dir: Path, out_dir: Path, vocab: Path | None, splits_dir: Path | None):
    videos = sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if vocab is not None:
        g2l = gloss_to_label(load_vocab(vocab))
        wanted = {
            c.stem
            for f in sorted(splits_dir.glob("*.csv"))
            for c in read_split(f)
            if c.gloss in g2l
        }
        videos = [v for v in videos if v.stem in wanted]
    todo = [(v, out_dir / f"{v.stem}.npz") for v in videos]
    return [(v, o) for v, o in todo if not o.exists()], len(todo)


def main(argv=None) -> None:
    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--videos", type=Path, default=root / "asl_citizen/videos")
    p.add_argument("--out", type=Path, default=root / "landmarks/asl_citizen/clean")
    p.add_argument(
        "--vocab",
        type=Path,
        default=None,
        help="only extract clips whose gloss is in this vocab (needs --splits-dir)",
    )
    p.add_argument("--splits-dir", type=Path, default=root / "asl_citizen/splits")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--limit", type=int, default=None, help="process at most N clips (smoke test)")
    a = p.parse_args(argv)

    todo, total = plan(a.videos, a.out, a.vocab, a.splits_dir)
    if a.limit is not None:
        todo = todo[: a.limit]
    print(
        f"{total} clips, {total - len(todo)} already done, {len(todo)} to extract "
        f"with {a.workers} workers -> {a.out}",
        flush=True,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    failures, t0 = [], time.time()
    # spawn: same behavior on Windows and Linux, and no forked MediaPipe/OpenCV state.
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (name, err) in enumerate(pool.imap_unordered(extract_one, todo), 1):
            if err:
                failures.append((name, err))
                print(f"FAILED {name}: {err}", file=sys.stderr, flush=True)
            if i % 50 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                print(f"{i}/{len(todo)} ({rate:.1f} clips/s)", flush=True)
    if failures:
        with open(a.out / "extract_failures.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("video", "error"), *failures])
    print(f"done: {len(todo) - len(failures)} ok, {len(failures)} failed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
