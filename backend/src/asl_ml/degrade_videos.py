"""Save the degraded training videos that the I3D comparison retrains read (asl_ml.retrain).

    python -m asl_ml.degrade_videos --limit 40    # sample: prints the projected total size
    python -m asl_ml.degrade_videos --workers 4

For the ASL Citizen train split of the vocabulary and the conditions of the base config's
augment_video block, writes <data>/degraded_videos/train/<condition>/<stem>.mp4 for every
clip/condition pair that has landmarks (pairs without landmarks are skipped, as the landmark
models skip them). The frames come from asl_ml.degrade with the same per-clip seed as those
landmarks, then a near-lossless H.264 encode (CRF 18). Resumable: finished files are skipped and
each file appears atomically. Stops if the disk would drop below --min-free-gb.
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from asl_ml.data import data_root, gloss_to_label, load_vocab, read_split
from asl_ml.degrade import Degradation, load_conditions, write_h264
from asl_ml.extract import read_video_rgb
from asl_ml.preprocess import CONFIGS_DIR

SAVED_DIR = "degraded_videos/train"


def saved_video(root: Path, condition: str, stem: str) -> Path:
    return root / SAVED_DIR / condition / f"{stem}.mp4"


def pairs(root: Path, base: dict) -> list[tuple[Path, str, str]]:
    """(source video, condition, stem) for each train clip/condition pair that has landmarks."""
    g2l = gloss_to_label(load_vocab(CONFIGS_DIR / base["data"]["vocab"]))
    clips = read_split(root / base["data"]["splits_dir"] / "train.csv")
    clean = root / base["data"]["landmarks_dir"]
    out = []
    for d in base["augment_video"]["landmarks_dirs"]:
        for c in clips:
            usable = c.gloss in g2l and (clean / f"{c.stem}.npz").is_file()
            if usable and (root / d / f"{c.stem}.npz").is_file():
                out.append((root / "asl_citizen/videos" / c.video, Path(d).name, c.stem))
    return out


def save_one(video: Path, degradation: Degradation, out: Path) -> None:
    frames, fps = read_video_rgb(video)
    frames, fps = degradation(frames, fps, video.stem)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    write_h264(tmp, frames, fps)
    os.replace(tmp, out)


def _size_gb(paths: list[Path]) -> float:
    return sum(p.stat().st_size for p in paths) / 1e9


def main(argv=None) -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base-config", default="train_transformer_vidaug.yaml")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="evenly spaced sample per condition")
    p.add_argument("--min-free-gb", type=float, default=15.0)
    a = p.parse_args(argv)

    root = data_root()
    base = yaml.safe_load((CONFIGS_DIR / a.base_config).read_text(encoding="utf-8"))
    all_pairs = pairs(root, base)
    selected = all_pairs
    if a.limit:
        selected = []
        for cond in sorted({c for _, c, _ in all_pairs}):
            of_cond = [x for x in all_pairs if x[1] == cond]
            selected += of_cond[:: max(1, len(of_cond) // a.limit)][: a.limit]
    todo = [x for x in selected if not saved_video(root, x[1], x[2]).is_file()]
    print(f"{len(all_pairs)} pairs; selected {len(selected)}; to write {len(todo)}", flush=True)

    conditions = load_conditions()
    failures: list[str] = []
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {}
        for video, cond, stem in todo:
            out = saved_video(root, cond, stem)
            out.parent.mkdir(parents=True, exist_ok=True)
            futures[pool.submit(save_one, video, conditions[cond], out)] = f"{cond}/{stem}"
        for i, f in enumerate(as_completed(futures), 1):
            if f.exception():
                failures.append(f"{futures[f]}: {f.exception()}")
            if i % 200 == 0:
                free = shutil.disk_usage(root).free / 1e9
                print(f"{i}/{len(todo)} written; {free:.1f} GB free", flush=True)
                if free < a.min_free_gb:
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit(f"stopping: under {a.min_free_gb} GB free")

    for line in failures:
        print(f"FAILED {line}", flush=True)
    for cond in sorted({c for _, c, _ in selected}):
        done = [saved_video(root, c, s) for _, c, s in selected if c == cond]
        have = [q for q in done if q.is_file()]
        total = sum(1 for x in all_pairs if x[1] == cond)
        gb = _size_gb(have)
        print(
            f"{cond}: {len(have)} files, {gb:.3f} GB; "
            f"projected {gb / max(len(have), 1) * total:.1f} GB for {total} clips",
            flush=True,
        )
    print(f"{len(failures)} failures", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
