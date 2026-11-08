"""E2 progress viewer logic on synthetic landmark files."""

import csv
import json

import numpy as np

from asl_ml import progress
from asl_ml.landmarks import save_npz
from asl_ml.synthetic import synth_clip


def make_fixture(tmp_path):

    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps([{"id": 0, "gloss": "HELLO", "english": "hello"}]))
    splits = tmp_path / "splits"
    splits.mkdir()
    with open(splits / "test.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [["Participant ID", "Video file", "Gloss"]]
            + [["P9", f"{i}-HELLO.mp4", "HELLO"] for i in range(4)]
            + [["P9", "9-OTHER.mp4", "OTHER"]]  # not in the vocab
        )
    lm = tmp_path / "lm"
    rng = np.random.default_rng(0)
    for i in range(4):
        save_npz(lm / "clean" / f"{i}-HELLO.npz", synth_clip(0, rng, t=10), 30.0)  # hands: 1.0
    half = synth_clip(0, rng, t=10)
    half.xyz[:5, 468:] = np.nan  # no hands in 5 of 10 frames
    save_npz(lm / "crf36" / "0-HELLO.npz", half, 30.0)
    (lm / "crf36" / "1-HELLO.tmp.npz").write_bytes(b"partial")
    return vocab, splits, lm


def test_progress_counts_ratios_cache_and_eta(tmp_path, capsys):
    vocab, splits, lm = make_fixture(tmp_path)
    expected = progress.expected_stems(vocab, splits, ["test"], None)
    assert expected == {f"{i}-HELLO" for i in range(4)}
    prog = progress.Progress(lm, ["crf36", "fps10"], expected)
    rows = prog.refresh(now=0.0)
    assert rows[0] == {
        "condition": "crf36",
        "done": 1,
        "expected": 4,
        "hands": 0.5,
        "clean_hands": 1.0,
    }
    assert rows[1]["done"] == 0 and rows[1]["hands"] is None
    assert prog.eta_s() is None
    cached = len(prog._ratio)
    save_npz(lm / "fps10" / "0-HELLO.npz", synth_clip(0, np.random.default_rng(1), t=5), 10.0)
    prog.refresh(now=10.0)
    assert len(prog._ratio) == cached + 1  # only the new file was read
    assert prog.eta_s() == 60.0  # 1 clip / 10 s, 6 of 8 left

    progress.main(
        [
            *("--vocab", str(vocab), "--splits-dir", str(splits), "--lm-root", str(lm)),
            *("--videos", str(tmp_path / "none"), "--conditions", "crf36", "--once"),
        ]
    )
    out = capsys.readouterr().out
    assert "1/4 clips" in out and "0.50 (1.00)" in out
