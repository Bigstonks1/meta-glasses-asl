"""Full ASL Citizen (all 2,731 glosses, ~83k clips) -> landmarks cache, without storing videos.

    uv run python -m asl_ml.fetch_full --workers 8            # all splits
    uv run python -m asl_ml.fetch_full --limit 20             # smoke test
    uv run python -m asl_ml.fetch_full --index-only           # just read and cache the zip index

Each worker fetches one clip from Microsoft's ASL_Citizen.zip with a single explicit HTTP
byte-range request (no 45.9 GB download), extracts the full Holistic landmarks into the same
cache as asl_ml.extract (landmarks/asl_citizen/clean/<stem>.npz, plus frame_size), and deletes
the video. Clips already in asl_citizen/videos/ are read from there and kept.

Resumable like asl_ml.extract: existing .npz files are skipped; failures go to
<out>/fetch_failures.csv and are retried on the next run. If free disk space drops below
--min-free-gb, workers pause (and say so) until space is freed, instead of failing.

License: ASL Citizen is non-commercial research only, no redistribution of the data or
modifications. The cache stays under ASL_DATA_ROOT and is never committed.
"""

import argparse
import csv
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

from asl_ml.data import data_root, read_split

URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
UA = {"User-Agent": "glasssign-research-fetch"}


# --- zip index over HTTP --------------------------------------------------------------------


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using explicit byte ranges (never suffix
    ranges, which some Microsoft CDN edges reject with 501)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        data = get_range(self.url, self.pos, end - 1)
        self.pos += len(data)
        return data


def get_range(url: str, start: int, end: int, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"range request returned {r.status}")
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError


def load_index(cache: Path, url: str = URL) -> dict[str, dict]:
    """{video file name: {offset, csize, size, crc, method, name_len}}, cached as JSON."""
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    with zipfile.ZipFile(HttpRangeFile(url)) as z:
        index = {
            Path(i.filename).name: {
                "offset": i.header_offset,
                "csize": i.compress_size,
                "size": i.file_size,
                "crc": i.CRC,
                "method": i.compress_type,
                "name_len": len(i.filename.encode("utf-8")),
            }
            for i in z.infolist()
            if i.filename.lower().endswith(".mp4")
        }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index), encoding="utf-8")
    return index


def read_member(info: dict, url: str = URL) -> bytes:
    """One member's bytes, from its local header offset, CRC-checked."""
    start = info["offset"]
    end = start + 30 + info["name_len"] + 512 + info["csize"] - 1  # 512: extra-field slack
    buf = get_range(url, start, end)
    if buf[:4] != b"PK\x03\x04":
        raise OSError("bad local header")
    n, m = struct.unpack("<HH", buf[26:30])
    data_start = 30 + n + m
    if data_start + info["csize"] > len(buf):  # extra field bigger than the slack
        buf = get_range(url, start, start + data_start + info["csize"] - 1)
    raw = buf[data_start : data_start + info["csize"]]
    if info["method"] == 0:
        data = raw
    elif info["method"] == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise OSError(f"unsupported compression {info['method']}")
    if zlib.crc32(data) & 0xFFFFFFFF != info["crc"] or len(data) != info["size"]:
        raise OSError("CRC/size mismatch")
    return data


# --- per clip -------------------------------------------------------------------------------


def wait_for_space(path: Path, min_free_gb: float) -> None:
    warned = False
    while shutil.disk_usage(path).free / 1e9 < min_free_gb:
        if not warned:
            print(
                f"PAUSED: less than {min_free_gb} GB free on {path.anchor}; "
                "free some space and this continues by itself",
                file=sys.stderr,
                flush=True,
            )
            warned = True
        time.sleep(30)


def fetch_one(args: tuple) -> tuple[str, str | None]:
    """(video name, local video or None, zip info or None, out .npz, tmp dir, min free GB)."""
    name, local, info, out, tmp_dir, min_free_gb = args
    from asl_ml import holistic
    from asl_ml.extract import read_video_rgb
    from asl_ml.landmarks import save_npz

    tmp = None
    try:
        wait_for_space(out.parent, min_free_gb)
        if local is not None:
            video = local
        else:
            fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=tmp_dir)
            with os.fdopen(fd, "wb") as f:
                f.write(read_member(info))
            video = Path(tmp)
        frames, fps = read_video_rgb(video)
        if not frames:
            raise ValueError("no frames decoded")
        h, w = frames[0].shape[:2]
        lm = holistic.extract(frames, [round(i * 1000 / fps) for i in range(len(frames))])
        save_npz(out, lm, fps, frame_size=(w, h))
        return name, None
    except Exception as e:  # keep the batch going; report at the end
        return name, f"{type(e).__name__}: {e}"
    finally:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)


def plan(
    splits_dir: Path, videos_dir: Path, out_dir: Path, index: dict, splits: list[str]
) -> tuple[list[tuple], int, list[str]]:
    clips = [c for s in splits for c in read_split(splits_dir / f"{s}.csv")]
    todo, missing = [], []
    for c in clips:
        name = Path(c.video.replace("\\", "/")).name
        out = out_dir / f"{c.stem}.npz"
        if out.exists():
            continue
        local = videos_dir / name
        if local.is_file():
            todo.append((name, local, None, out))
        elif name in index:
            todo.append((name, None, index[name], out))
        else:
            missing.append(name)
    return todo, len(clips), missing


def main(argv=None) -> None:
    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--splits-dir", type=Path, default=root / "asl_citizen/splits")
    p.add_argument("--videos", type=Path, default=root / "asl_citizen/videos")
    p.add_argument("--out", type=Path, default=root / "landmarks/asl_citizen/clean")
    p.add_argument("--index", type=Path, default=root / "asl_citizen/zip_index.json")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-free-gb", type=float, default=5.0)
    p.add_argument("--limit", type=int, default=None, help="process at most N clips")
    p.add_argument("--index-only", action="store_true")
    a = p.parse_args(argv)

    index = load_index(a.index)
    print(f"zip index: {len(index):,} videos", flush=True)
    if a.index_only:
        return
    todo, total, missing = plan(a.splits_dir, a.videos, a.out, index, a.splits)
    if missing:
        print(f"WARNING: {len(missing)} split rows have no video in the zip", file=sys.stderr)
    done = total - len(todo) - len(missing)
    if a.limit is not None:
        todo = todo[: a.limit]
    print(
        f"{total:,} clips, {done:,} already done, {len(todo):,} to "
        f"fetch+extract with {a.workers} workers -> {a.out}",
        flush=True,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    tmp_dir = a.out.parent / "_fetch_tmp"
    tmp_dir.mkdir(exist_ok=True)
    jobs = [(n, loc, info, out, tmp_dir, a.min_free_gb) for n, loc, info, out in todo]
    if run_batch_with(fetch_one, jobs, a.workers, a.out / "fetch_failures.csv"):
        raise SystemExit(1)


def run_batch_with(worker, todo, workers, failures_csv) -> int:
    from multiprocessing import get_context

    failures, t0 = [], time.time()
    with get_context("spawn").Pool(workers) as pool:
        for i, (name, err) in enumerate(pool.imap_unordered(worker, todo, chunksize=4), 1):
            if err:
                failures.append((name, err))
                print(f"FAILED {name}: {err}", file=sys.stderr, flush=True)
            if i % 200 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                eta_h = (len(todo) - i) / rate / 3600 if rate else 0
                free = shutil.disk_usage(failures_csv.parent).free / 1e9
                print(
                    f"{i:,}/{len(todo):,} ({rate:.2f} clips/s, ETA {eta_h:.1f} h, "
                    f"{free:.1f} GB free)",
                    flush=True,
                )
    if failures:
        with open(failures_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("video", "error"), *failures])
    print(f"done: {len(todo) - len(failures)} ok, {len(failures)} failed")
    return len(failures)


if __name__ == "__main__":
    main()
