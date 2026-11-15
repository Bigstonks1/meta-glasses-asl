"""Latency report: telemetry JSONL joined with server stage timings (synthetic numbers)."""

from helpers import frames_files, meta_part

from asl_server import latency


def test_report_medians_and_join():
    client = [
        {
            "request_id": f"r{i}",
            "source": "glasses" if i < 4 else "mock",
            "capture_start_ms_epoch": 0,
            "capture_end_ms_epoch": 1000,
            "request_sent_ms_epoch": 1100,
            "response_received_ms_epoch": 1100 + 500 + 100 * i,
            **({"tts_start_ms_epoch": 1700 + 100 * i} if i != 1 else {}),  # r1: TTS skipped
        }
        for i in range(5)
    ]
    server = [
        {"request_id": f"r{i}", "total_server_ms": 400.0, "landmarks_ms": 300.0}
        for i in (0, 2, 3, 4)
    ]
    md = latency.report(client, server, source="glasses")
    rows = {
        line.split(" | ")[0].strip("| *"): line for line in md.splitlines() if line.startswith("|")
    }
    assert "4 recognitions" in md and "3 matched" in md
    # glasses r0, r2, r3 with TTS: e2e 700, 900, 1000 -> median 900
    assert rows["End to end: sign end -> TTS start"].endswith("| 3 | 900 | 980 |")
    assert rows["- server total"].startswith("| - server total | 3 | 400 |")
    # network = round trip (500, 700, 800) - 400 -> median 300
    assert "| 3 | 300 |" in rows["- network + HTTP (round trip - server total)"]
    assert rows["&nbsp;&nbsp;- inference"].endswith("| 0 | n/a | n/a |")


def test_push_and_stream_reports_are_kept_apart():
    row = {"capture_end_ms_epoch": 0, "tts_start_ms_epoch": 900}
    client = [
        {"request_id": "old", "source": "glasses", **row},  # written before `mode` existed
        {"request_id": "p", "source": "glasses", "mode": "push", **row},
        {"request_id": "s", "source": "glasses", "mode": "stream", **row, "tts_start_ms_epoch": 5},
    ]
    assert "2 recognitions (mode = push" in latency.report(client, [], source="glasses")
    stream = latency.report(client, [], mode="stream")
    assert "1 recognitions (mode = stream)" in stream and "| 1 | 5 | 5 |" in stream


def test_cli_on_live_server_logs(client, telemetry_log, capsys):
    r = client.post("/v1/recognize/frames", files=[*meta_part().items(), *frames_files(10)])
    rid = r.json()["request_id"]
    client.post(
        "/v1/telemetry/latency",
        json={
            "request_id": rid,
            "source": "mock",
            "capture_start_ms_epoch": 0,
            "capture_end_ms_epoch": 1000,
            "request_sent_ms_epoch": 1050,
            "response_received_ms_epoch": 1400,
            "tts_start_ms_epoch": 1450,
        },
    )
    out = telemetry_log.parent / "report.md"
    latency.main(["--telemetry", str(telemetry_log), "--out", str(out)])
    md = capsys.readouterr().out
    assert "1 matched" in md and "| 1 | 450 | 450 |" in md and out.read_text() == md
