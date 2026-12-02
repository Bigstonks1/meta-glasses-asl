"""Build the ~250-sign vocabulary: Kaggle ISLR signs AND ASL Citizen glosses (PRD 8.1).

    uv run python -m asl_ml.vocab                    # paths default to ASL_DATA_ROOT layout
    uv run python -m asl_ml.vocab --kaggle-map ... --kaggle-train ... --splits-dir ... --out ...

Matching: both sides are normalized (upper case, punctuation and spaces removed); ASL Citizen
glosses also drop a trailing variant number (SAIL1 -> SAIL). A Kaggle sign matching exactly one
ASL Citizen gloss is auto-matched ("exact" if no suffix was stripped, else "variant"). Several
candidates (e.g. SAIL1 and SAIL2: same English word, different signs) -> "ambiguous": the most
frequent one is used and all candidates go to the review CSV. Kaggle signs with no automatic
match can be matched by hand in --manual-matches (JSON: {"kaggle sign": "ASL Citizen gloss"},
default configs/vocab_manual_matches.json if present; match "manual"). If fewer than --size
signs match,
the most frequent unmatched ASL Citizen glosses are added ("asl_citizen_topup"). To merge
variants into one class after review, list them all in that entry's asl_citizen_glosses.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from asl_ml.data import data_root, read_split

DEFAULT_MANUAL = Path(__file__).resolve().parents[2] / "configs/vocab_manual_matches.json"

# Kaggle sign names that are run-together English (TTS should speak them with spaces).
ENGLISH_OVERRIDES = {
    "callonphone": "call on phone",
    "frenchfries": "french fries",
    "glasswindow": "glass window",
    "haveto": "have to",
    "hesheit": "he, she, it",
    "icecream": "ice cream",
    "minemy": "mine",
    "thankyou": "thank you",
    "weus": "we",
    "shhh": "shh",
}


def normalize(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def base_gloss(asl_citizen_gloss: str) -> str:
    """Normalized gloss without a trailing variant number (unless it is all digits)."""
    n = normalize(asl_citizen_gloss)
    stripped = re.sub(r"\d+$", "", n)
    return stripped or n


def english_for(kaggle_sign: str | None, gloss: str) -> str:
    if kaggle_sign is not None:
        return ENGLISH_OVERRIDES.get(kaggle_sign, kaggle_sign.replace("_", " ").lower())
    name = re.sub(r"\d+$", "", gloss).replace("_", " ").replace("-", " ").strip().lower()
    return name or gloss.lower()


def build_vocab(
    kaggle_signs: list[str],
    kaggle_counts: Counter,
    asl_citizen_counts: Counter,
    size: int = 250,
    manual: dict[str, str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Returns (entries, review_rows). manual maps Kaggle sign -> ASL Citizen gloss and is used
    only for Kaggle signs without an automatic match; unknown signs or glosses raise ValueError."""
    manual = manual or {}
    if bad := sorted(set(manual) - set(kaggle_signs)):
        raise ValueError(f"manual matches: unknown Kaggle sign(s) {bad}")
    if bad := sorted(g for g in manual.values() if g not in asl_citizen_counts):
        raise ValueError(f"manual matches: unknown ASL Citizen gloss(es) {bad}")
    by_base: dict[str, list[str]] = {}
    for g in asl_citizen_counts:
        by_base.setdefault(base_gloss(g), []).append(g)

    def rank(glosses):  # most frequent first, then alphabetical
        return sorted(glosses, key=lambda g: (-asl_citizen_counts[g], g))

    matched, review = [], []
    for sign in sorted(kaggle_signs, key=lambda s: (-kaggle_counts[s], s)):
        cands = by_base.get(normalize(sign), [])
        if not cands:
            if sign in manual:
                matched.append((sign, manual[sign], "manual"))
            continue
        cands = rank(cands)
        chosen = cands[0]
        if len(cands) > 1:
            match = "ambiguous"
        elif normalize(chosen) == normalize(sign):
            match = "exact"
        else:
            match = "variant"
        matched.append((sign, chosen, match))
        if match != "exact":
            review.append(
                {
                    "kaggle_sign": sign,
                    "chosen": chosen,
                    "match": match,
                    "candidates": " ".join(f"{c}({asl_citizen_counts[c]})" for c in cands),
                }
            )

    matched = matched[:size]
    dupes = [g for g, n in Counter(g for _, g, _ in matched).items() if n > 1]
    if dupes:
        raise ValueError(f"ASL Citizen gloss(es) matched by more than one Kaggle sign: {dupes}")
    entries = [
        {
            "gloss": g,
            "english": english_for(s, g),
            "source": "kaggle+asl_citizen",
            "kaggle_sign": s,
            "match": m,
            "asl_citizen_glosses": [g],
        }
        for s, g, m in matched
    ]
    used_bases = {base_gloss(e["gloss"]) for e in entries}
    for g in rank(asl_citizen_counts):
        if len(entries) >= size:
            break
        if base_gloss(g) in used_bases:
            continue
        used_bases.add(base_gloss(g))
        entries.append(
            {
                "gloss": g,
                "english": english_for(None, g),
                "source": "asl_citizen_topup",
                "kaggle_sign": None,
                "match": "topup",
                "asl_citizen_glosses": [g],
            }
        )
    entries.sort(key=lambda e: e["gloss"])
    return [{"id": i, **e} for i, e in enumerate(entries)], review


def build_full_vocab(
    asl_citizen_counts: Counter, known: list[dict] | None = None, merge_variants: bool = False
) -> list[dict]:
    """Every ASL Citizen gloss as its own class (the dataset's 2,731-way protocol; variants such
    as SAIL1/SAIL2 stay separate signs). English comes from `known` entries (e.g. vocab_250,
    with its Kaggle-based names) when the gloss is there, else from the gloss itself.

    merge_variants: glosses with the same base_gloss (SAIL1, SAIL2 -> SAIL; W.H.A.T, WHAT1 ->
    WHAT) become one class named by that base, i.e. one class per spoken word. English is the
    first known name among the variants (most frequent first), else from the most frequent one."""
    english = {g: e["english"] for e in known or [] for g in e.get("asl_citizen_glosses", [])}
    groups: dict[str, list[str]] = {}
    for g in sorted(asl_citizen_counts):
        groups.setdefault(base_gloss(g) if merge_variants else g, []).append(g)
    entries = []
    for key, members in groups.items():
        members = sorted(members, key=lambda g: (-asl_citizen_counts[g], g))
        name = next((english[g] for g in members if english.get(g)), None)
        entries.append(
            {
                "gloss": key if len(members) > 1 else members[0],
                "english": name or english_for(None, members[0]),
                "source": "asl_citizen",
                "asl_citizen_glosses": sorted(members),
            }
        )
    entries.sort(key=lambda e: e["gloss"])
    return [{"id": i, **e} for i, e in enumerate(entries)]


def main(argv=None) -> None:
    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--kaggle-map", type=Path, default=root / "kaggle_islr/sign_to_prediction_index_map.json"
    )
    p.add_argument(
        "--kaggle-train",
        type=Path,
        default=root / "kaggle_islr/train.csv",
        help="optional; used to rank Kaggle signs by clip count",
    )
    p.add_argument("--splits-dir", type=Path, default=root / "asl_citizen/splits")
    p.add_argument("--size", type=int, default=250)
    p.add_argument(
        "--manual-matches",
        type=Path,
        default=DEFAULT_MANUAL if DEFAULT_MANUAL.is_file() else None,
        help="JSON {kaggle sign: ASL Citizen gloss} for signs without an automatic match "
        "(default: configs/vocab_manual_matches.json if it exists)",
    )
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[2] / "configs/vocab_250.json"
    )
    p.add_argument(
        "--review-csv", type=Path, default=None, help="default: <out>_review.csv next to --out"
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="every ASL Citizen gloss (default --out configs/vocab_full.json); English names "
        "reuse configs/vocab_250.json where it has the gloss",
    )
    p.add_argument(
        "--merge-variants",
        action="store_true",
        help="with --all: one class per base gloss (SAIL1 + SAIL2 -> SAIL); default --out "
        "configs/vocab_full_merged.json",
    )
    a = p.parse_args(argv)

    if a.merge_variants and not a.all:
        raise SystemExit("--merge-variants needs --all")
    if a.all:
        configs = Path(__file__).resolve().parents[2] / "configs"
        default = "vocab_full_merged.json" if a.merge_variants else "vocab_full.json"
        out = a.out if "--out" in (argv or sys.argv) else configs / default
        counts = Counter()
        for f in sorted(a.splits_dir.glob("*.csv")):
            counts.update(c.gloss for c in read_split(f))
        if not counts:
            raise SystemExit(f"no split CSVs in {a.splits_dir}")
        known_path = configs / "vocab_250.json"
        known = json.loads(known_path.read_text(encoding="utf-8"))["glosses"]
        entries = build_full_vocab(counts, known, a.merge_variants)
        what = "one class per base gloss (variants merged)"
        if not a.merge_variants:
            what = "one class each"
        doc = {
            "description": f"All ASL Citizen glosses, {what}, built by asl_ml.vocab --all",
            "glosses": entries,
        }
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}: {len(entries)} glosses")
        return

    kaggle_signs = list(json.loads(a.kaggle_map.read_text(encoding="utf-8")))
    kaggle_counts = Counter()
    if a.kaggle_train and a.kaggle_train.is_file():
        with open(a.kaggle_train, newline="", encoding="utf-8") as f:
            kaggle_counts = Counter(row["sign"] for row in csv.DictReader(f))
    asl_counts = Counter()
    split_files = sorted(a.splits_dir.glob("*.csv"))
    if not split_files:
        raise SystemExit(f"no split CSVs in {a.splits_dir}")
    for f in split_files:
        asl_counts.update(c.gloss for c in read_split(f))

    manual = json.loads(a.manual_matches.read_text(encoding="utf-8")) if a.manual_matches else None
    try:
        entries, review = build_vocab(kaggle_signs, kaggle_counts, asl_counts, a.size, manual)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "description": "Kaggle ISLR ∩ ASL Citizen vocabulary (PRD §8.1), built by asl_ml.vocab",
        "inputs": {"kaggle_map": a.kaggle_map.name, "splits": [f.name for f in split_files]},
        "glosses": entries,
    }
    a.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    review_csv = a.review_csv or a.out.with_name(a.out.stem + "_review.csv")
    with open(review_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["kaggle_sign", "chosen", "match", "candidates"])
        w.writeheader()
        w.writerows(review)
    src = Counter(e["source"] for e in entries)
    print(
        f"wrote {a.out}: {len(entries)} glosses {dict(src)}; {len(review)} rows to review in "
        f"{review_csv}"
    )


if __name__ == "__main__":
    main()
