"""Latency report (PRD §6, §10.1): client telemetry joined with server stage timings.

    uv run python -m asl_server.latency [--telemetry data/telemetry/latency.jsonl] \\
        [--server-timings data/telemetry/server_timings.jsonl] [--source glasses] \
        [--mode push|stream] [--out FILE.md]

Reads the JSONL written by POST /v1/telemetry/latency (ASL_TELEMETRY_LOG) and the per-request
server timings (ASL_SERVER_TIMINGS_LOG), joins them on request_id, and prints a markdown table
with the median and p90 of the headline metric, tts_start - capture_end (O3: median <= 1.5 s),
and of each stage. Reports without tts_start (TTS skipped) count only for the other stages.
--mode (default push) keeps push-to-recognize and always-on (FR12) reports apart; reports
written before the field existed count as push.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_TELEMETRY_LOG = Path(__file__).resolve().parents[3] / "data/telemetry/latency.jsonl"


def _diff(c: dict, a: str, b: str) -> float | None:
    return c[a] - c[b] if c.get(a) is not None and c.get(b) is not None else None


def _server(key: str):
    return lambda c, s: (s or {}).get(key)


def _network(c: dict, s: dict | None) -> float | None:
    rt = _diff(c, "response_received_ms_epoch", "request_sent_ms_epoch")
    return None if rt is None or s is None else rt - s["total_server_ms"]


def _client(a: str, b: str):
    """Client interval a - b, given event names without the _ms_epoch suffix."""
    return lambda c, s: _diff(c, f"{a}_ms_epoch", f"{b}_ms_epoch")


# (label, fn(client report, server timings or None) -> ms or None)
STAGES = [
    ("**End to end: sign end -> TTS start**", _client("tts_start", "capture_end")),
    ("Capture window", _client("capture_end", "capture_start")),
    ("Client prep (capture end -> request sent)", _client("request_sent", "capture_end")),
    ("Round trip (request sent -> response)", _client("response_received", "request_sent")),
    ("- server total", _server("total_server_ms")),
    ("&nbsp;&nbsp;- decode", _server("decode_ms")),
    ("&nbsp;&nbsp;- landmarks (MediaPipe)", _server("landmarks_ms")),
    ("&nbsp;&nbsp;- inference", _server("inference_ms")),
    ("- network + HTTP (round trip - server total)", _network),
    ("Response -> TTS start", _client("tts_start", "response_received")),
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def report(
    client: list[dict], server: list[dict], source: str | None = None, mode: str = "push"
) -> str:
    by_id = {s["request_id"]: s for s in server}
    client = [
        c
        for c in client
        if (source is None or c.get("source") == source) and c.get("mode", "push") == mode
    ]
    matched = sum(c["request_id"] in by_id for c in client)
    lines = [
        f"Latency over {len(client)} recognitions (mode = {mode}"
        + (f", source = {source})" if source else ")")
        + f"; {matched} matched to server timings. Times in ms.",
        "",
        "| Stage | n | Median | p90 |",
        "|---|---:|---:|---:|",
    ]
    for label, fn in STAGES:
        vals = [v for c in client if (v := fn(c, by_id.get(c["request_id"]))) is not None]
        if vals:
            med, p90 = np.percentile(vals, [50, 90])
            lines.append(f"| {label} | {len(vals)} | {med:.0f} | {p90:.0f} |")
        else:
            lines.append(f"| {label} | 0 | n/a | n/a |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--telemetry",
        type=Path,
        default=Path(os.environ.get("ASL_TELEMETRY_LOG") or DEFAULT_TELEMETRY_LOG),
    )
    p.add_argument(
        "--server-timings",
        type=Path,
        default=os.environ.get("ASL_SERVER_TIMINGS_LOG"),
        help="default: ASL_SERVER_TIMINGS_LOG, else server_timings.jsonl next to --telemetry",
    )
    p.add_argument("--source", default=None, help="only glasses | phone_camera | mock")
    p.add_argument("--mode", default="push", choices=["push", "stream"])
    p.add_argument("--out", type=Path, default=None, help="also write the table to this file")
    a = p.parse_args(argv)
    server_path = (
        Path(a.server_timings) if a.server_timings else a.telemetry.parent / "server_timings.jsonl"
    )
    md = report(read_jsonl(a.telemetry), read_jsonl(server_path), a.source, a.mode)
    print(md, end="")
    if a.out:
        a.out.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
