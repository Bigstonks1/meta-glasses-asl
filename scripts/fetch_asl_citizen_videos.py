"""Fetch only the ASL Citizen videos a vocabulary needs, straight from Microsoft's server.

Reads the zip's index with HTTP range requests (remotezip), then downloads each needed
member with one explicit byte-range request, inflates it, and checks CRC and size.
Videos already present (with the right size) are skipped, so re-running resumes.
Nothing is written outside <data_root>/asl_citizen/ (gitignored, never committed).

    uv run --with remotezip --with requests python scripts/fetch_asl_citizen_videos.py \
        --vocab backend/configs/vocab_250.json [--data-root DIR] [--workers 16] [--dry-run]

Same code path as scripts/colab/glasssign_fetch_data.ipynb section 5; works on the HPC too.
"""

import argparse
import concurrent.futures as cf
import csv
import json
import os
import struct
import threading
import time
import zlib
from pathlib import Path

import requests
from remotezip import RemoteZip

URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
_tls = threading.local()


def read_index(retries: int = 6):
    for attempt in range(retries):
        try:
            with RemoteZip(URL) as z:
                return z.infolist()
        except Exception as e:  # some CDN edges reject suffix ranges (HTTP 501)
            print(f"index read failed ({e}); retrying")
            time.sleep(3 * (attempt + 1))
    raise SystemExit("could not read the zip index")


def read_member(info) -> bytes:
    s = getattr(_tls, "s", None) or requests.Session()
    _tls.s = s
    start = info.header_offset
    end = start + 30 + len(info.filename.encode("utf-8")) + 512 + info.compress_size - 1
    r = s.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    r.raise_for_status()
    buf = r.content
    if r.status_code != 206 or buf[:4] != b"PK\x03\x04":
        raise OSError(f"bad range response (status {r.status_code})")
    n, m = struct.unpack("<HH", buf[26:30])
    data_start = 30 + n + m
    if data_start + info.compress_size > len(buf):
        end = start + data_start + info.compress_size - 1
        buf = s.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=120).content
    raw = buf[data_start : data_start + info.compress_size]
    if info.compress_type == 0:
        data = raw
    elif info.compress_type == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise OSError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC or len(data) != info.file_size:
        raise OSError("CRC/size mismatch")
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=os.environ.get("ASL_DATA_ROOT"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.data_root:
        raise SystemExit("set ASL_DATA_ROOT or pass --data-root")

    vocab = json.loads(a.vocab.read_text(encoding="utf-8"))
    entries = vocab["glosses"] if isinstance(vocab, dict) else vocab
    wanted = {g for e in entries for g in e.get("asl_citizen_glosses", [e["gloss"]])}

    asl = Path(a.data_root) / "asl_citizen"
    videos = asl / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    needed = []
    for split in ("train", "val", "test"):
        with open(asl / "splits" / f"{split}.csv", newline="", encoding="utf-8") as f:
            needed += [r["Video file"] for r in csv.DictReader(f) if r["Gloss"] in wanted]

    infos = {Path(i.filename).name: i for i in read_index() if i.filename.endswith(".mp4")}
    missing_in_zip = [v for v in needed if v not in infos]

    def have(name: str) -> bool:
        path = videos / name
        return path.exists() and path.stat().st_size == infos[name].file_size

    todo = [v for v in needed if v in infos and not have(v)]
    gb = sum(infos[v].file_size for v in todo) / 1e9
    print(f"{len(wanted)} glosses, {len(needed)} videos needed, {len(needed) - len(todo) - len(missing_in_zip)} present, "
          f"{len(todo)} to fetch ({gb:.2f} GB), {len(missing_in_zip)} not in zip")
    if a.dry_run or not todo:
        return

    def fetch(chunk: list[str]) -> int:
        done = 0
        for name in chunk:
            for attempt in range(5):
                try:
                    tmp = videos / (name + ".part")
                    tmp.write_bytes(read_member(infos[name]))
                    tmp.replace(videos / name)
                    done += 1
                    break
                except Exception as e:
                    if attempt == 4:
                        print("FAILED", name, e)
                    time.sleep(2**attempt)
        return done

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        got = sum(ex.map(fetch, [todo[i :: a.workers] for i in range(a.workers)]))
    left = [v for v in todo if not have(v)]
    print(f"fetched {got} in {(time.time() - t0) / 60:.1f} min; {len(left)} still missing" + (" (re-run to retry)" if left else ""))


if __name__ == "__main__":
    main()
