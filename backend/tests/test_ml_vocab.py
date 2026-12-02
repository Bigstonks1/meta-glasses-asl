"""Vocabulary builder on small synthetic Kaggle/ASL Citizen-shaped fixtures."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter

import pytest

from asl_ml.vocab import DEFAULT_MANUAL, base_gloss, build_vocab, main


def test_base_gloss():
    assert base_gloss("SAIL1") == "SAIL"
    assert base_gloss("Thank-You") == "THANKYOU"
    assert base_gloss("HE/SHE/IT") == "HESHEIT"
    assert base_gloss("7") == "7"  # all digits: kept


def test_build_vocab_match_types_and_topup():
    kaggle = ["apple", "sail", "thankyou", "zebra", "hesheit"]
    asl = Counter(
        {
            "APPLE": 5,
            "SAIL1": 4,
            "SAIL2": 6,
            "THANK-YOU": 3,
            "HE/SHE/IT": 2,
            "DOG": 9,
            "CAT1": 7,
            "CAT2": 1,
        }
    )
    entries, review = build_vocab(kaggle, Counter(), asl, size=6)
    by_gloss = {e["gloss"]: e for e in entries}
    assert [e["id"] for e in entries] == list(range(6))
    assert by_gloss["APPLE"]["match"] == "exact"
    assert by_gloss["SAIL2"]["match"] == "ambiguous"  # most frequent variant chosen
    assert by_gloss["THANK-YOU"]["english"] == "thank you"
    assert by_gloss["HE/SHE/IT"]["source"] == "kaggle+asl_citizen"
    # zebra unmatched; top-up by ASL Citizen frequency: DOG (9) then CAT1 (7), never CAT2 too
    assert by_gloss["DOG"]["source"] == "asl_citizen_topup"
    assert "CAT1" in by_gloss and "CAT2" not in by_gloss
    # punctuation-only differences (THANK-YOU, HE/SHE/IT) count as exact
    assert {r["kaggle_sign"] for r in review} == {"sail"}


def test_cli_writes_vocab_and_review(tmp_path):
    (tmp_path / "map.json").write_text(json.dumps({"apple": 0, "sail": 1}))
    with open(tmp_path / "train.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["path", "participant_id", "sequence_id", "sign"],
                ["a", "1", "1", "apple"],
                ["b", "1", "2", "sail"],
            ]
        )
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, rows in {
        "train": [["P1", "1-APPLE.mp4", "APPLE"], ["P1", "2-SAIL.mp4", "SAIL1"]],
        "test": [["P9", "3-DOG.mp4", "DOG"]],
    }.items():
        with open(splits / f"{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows([["Participant ID", "Video file", "Gloss"], *rows])
    out = tmp_path / "vocab.json"
    empty_manual = tmp_path / "manual.json"
    empty_manual.write_text("{}")
    main(
        [
            "--kaggle-map",
            str(tmp_path / "map.json"),
            "--kaggle-train",
            str(tmp_path / "train.csv"),
            "--splits-dir",
            str(splits),
            "--size",
            "3",
            "--out",
            str(out),
            "--manual-matches",
            str(empty_manual),
        ]
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [g["gloss"] for g in doc["glosses"]] == ["APPLE", "DOG", "SAIL1"]
    review = list(csv.DictReader(open(tmp_path / "vocab_review.csv", encoding="utf-8")))
    assert [(r["kaggle_sign"], r["match"]) for r in review] == [("sail", "variant")]


def test_manual_matches_fill_unmatched_signs_and_reduce_topups():
    kaggle = ["apple", "dad", "police", "zebra"]
    asl = Counter({"APPLE": 5, "FATHER": 4, "POLICEMAN1": 3, "POLICEMAN2": 1, "DOG": 9, "CAT": 7})
    auto, _ = build_vocab(kaggle, Counter(), asl, size=4)
    assert sum(e["source"] == "asl_citizen_topup" for e in auto) == 3
    manual = {"dad": "FATHER", "police": "POLICEMAN1", "apple": "CAT"}  # apple auto-matches
    entries, _ = build_vocab(kaggle, Counter(), asl, size=4, manual=manual)
    by_gloss = {e["gloss"]: e for e in entries}
    assert by_gloss["FATHER"] | {"id": 0} == {
        "id": 0,
        "gloss": "FATHER",
        "english": "dad",
        "source": "kaggle+asl_citizen",
        "kaggle_sign": "dad",
        "match": "manual",
        "asl_citizen_glosses": ["FATHER"],
    }
    assert by_gloss["POLICEMAN1"]["match"] == "manual"
    assert by_gloss["APPLE"]["match"] == "exact" and "CAT" not in by_gloss
    # two manual matches -> two fewer top-ups; never a second POLICEMAN variant
    assert [e["gloss"] for e in entries if e["source"] == "asl_citizen_topup"] == ["DOG"]


def test_manual_matches_reject_unknown_sign_gloss_and_duplicates():
    kaggle, asl = ["dad", "mom"], Counter({"FATHER": 2, "MOTHER": 1})
    with pytest.raises(ValueError, match="Kaggle sign"):
        build_vocab(kaggle, Counter(), asl, manual={"grandpa": "FATHER"})
    with pytest.raises(ValueError, match="ASL Citizen gloss"):
        build_vocab(kaggle, Counter(), asl, manual={"dad": "PAPA"})
    with pytest.raises(ValueError, match="more than one"):
        build_vocab(kaggle, Counter(), asl, manual={"dad": "FATHER", "mom": "FATHER"})


def test_shipped_manual_matches_file():
    manual = json.loads(DEFAULT_MANUAL.read_text(encoding="utf-8"))
    assert len(manual) == 12 and manual["dad"] == "FATHER"
    assert "wake" not in manual  # Kaggle "awake" already matches AWAKE exactly
    assert len(set(manual.values())) == len(manual)


def test_help_is_ascii_safe_on_cp1252_console():
    r = subprocess.run(
        [sys.executable, "-m", "asl_ml.vocab", "--help"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert b"--manual-matches" in r.stdout


def test_full_vocab_keeps_variants_and_reuses_english():
    from collections import Counter

    from asl_ml.vocab import build_full_vocab

    counts = Counter({"SAIL1": 3, "SAIL2": 2, "THANKYOU": 5, "TOY 3": 1})
    known = [{"english": "thank you", "asl_citizen_glosses": ["THANKYOU"]}]
    entries = build_full_vocab(counts, known)
    assert [e["id"] for e in entries] == [0, 1, 2, 3]
    assert {e["gloss"]: e["english"] for e in entries} == {
        "SAIL1": "sail",
        "SAIL2": "sail",
        "THANKYOU": "thank you",
        "TOY 3": "toy",
    }


def test_build_full_vocab_merge_variants():
    from asl_ml.vocab import build_full_vocab

    counts = Counter({"SAIL1": 3, "SAIL2": 2, "THANKYOU": 5, "W.H.A.T": 1, "WHAT1": 4})
    known = [{"english": "what", "asl_citizen_glosses": ["WHAT1"]}]
    entries = build_full_vocab(counts, known, merge_variants=True)
    assert [(e["id"], e["gloss"], e["english"], e["asl_citizen_glosses"]) for e in entries] == [
        (0, "SAIL", "sail", ["SAIL1", "SAIL2"]),
        (1, "THANKYOU", "thankyou", ["THANKYOU"]),
        (2, "WHAT", "what", ["W.H.A.T", "WHAT1"]),
    ]
