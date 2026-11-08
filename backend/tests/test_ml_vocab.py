"""Vocabulary builder on small synthetic Kaggle/ASL Citizen-shaped fixtures."""

import csv
import json
from collections import Counter

from asl_ml.vocab import base_gloss, build_vocab, main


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
        ]
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [g["gloss"] for g in doc["glosses"]] == ["APPLE", "DOG", "SAIL1"]
    review = list(csv.DictReader(open(tmp_path / "vocab_review.csv", encoding="utf-8")))
    assert [(r["kaggle_sign"], r["match"]) for r in review] == [("sail", "variant")]
