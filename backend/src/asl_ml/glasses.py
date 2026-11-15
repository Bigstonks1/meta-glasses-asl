"""Glasses test set (PRD §8.2, docs/glasses-test-protocol.md): sign list and recording session.

    # once: the protocol's sign list (seeded random sample of the vocabulary; commit the output)
    uv run python -m asl_ml.glasses signs --n 50 --seed 0 --out configs/glasses_signs.json

    # per signer and lighting condition, next to a server started with ASL_LANDMARK_STORE=<store>
    uv run python -m asl_ml.glasses record --store <store> --signs configs/glasses_signs.json \\
        --signer S1 --lighting bright

`record` shows the next sign to perform, waits for the app's next frames request with
`store_landmarks: true` (the server appends it to <store>/index.jsonl), and asks keep / redo /
skip. Kept attempts go to <store>/labels.csv (split-CSV format: `evaluate --condition
glasses=<store>,<store>/labels.csv`); every attempt goes to <store>/attempts.csv. The prompt
order is shuffled per (seed, signer, lighting) and the session resumes where it stopped.

Predictions are never shown. Redo only for signer error (wrong or unfinished sign) or a capture
problem (window closed early, nothing arrived): never because a result looked wrong or hands
looked lost, or the test set stops measuring what the glasses do.
"""

import argparse
import csv
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from asl_ml.data import load_vocab
from asl_ml.preprocess import CONFIGS_DIR

INDEX = "index.jsonl"  # written by asl_server.landmark_store
LABEL_FIELDS = ["Participant ID", "Video file", "Gloss", "Lighting", "Take", "Request time"]
ATTEMPT_FIELDS = ["Participant ID", "Lighting", "Gloss", "Take", "Request id", "Decision", "Note"]


@dataclass(frozen=True)
class Prompt:
    gloss: str  # label as the split CSVs use it (an ASL Citizen gloss of the vocab entry)
    english: str
    take: int


def label_gloss(entry: dict) -> str:
    """The gloss evaluate maps back to this vocab entry (asl_ml.data.gloss_to_label)."""
    return (entry.get("asl_citizen_glosses") or [entry["gloss"]])[0]


def pick_signs(vocab: list[dict], n: int, seed: int) -> list[dict]:
    if not 0 < n <= len(vocab):
        raise ValueError(f"n must be in 1..{len(vocab)}")
    chosen = random.Random(seed).sample(vocab, n)
    return sorted(chosen, key=lambda e: e["id"])


def prompts(signs: list[dict], reps: int, seed: int, signer: str, lighting: str) -> list[Prompt]:
    """Every sign `reps` times; take k+1 of every sign comes after take k of all signs."""
    rng = random.Random(f"{seed}-{signer}-{lighting}")
    out = []
    for take in range(1, reps + 1):
        block = [Prompt(label_gloss(e), e["english"], take) for e in signs]
        rng.shuffle(block)
        out += block
    return out


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(path: Path, fields: list[str], row: dict) -> None:
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def read_index(store: Path) -> list[dict]:
    p = store / INDEX
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wait_for_request(store: Path, seen: int, poll_s: float = 0.25) -> tuple[dict, int]:
    """Block until index.jsonl has more than `seen` entries; return the next one and the count."""
    while True:
        entries = read_index(store)
        if len(entries) > seen:
            return entries[seen], len(entries)
        time.sleep(poll_s)


def record(
    store: Path,
    signs: list[dict],
    signer: str,
    lighting: str,
    reps: int = 1,
    seed: int = 0,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    wait: Callable[[Path, int], tuple[dict, int]] = wait_for_request,
) -> int:
    """Run one session; returns the number of attempts kept in it."""
    store.mkdir(parents=True, exist_ok=True)
    labels, attempts = store / "labels.csv", store / "attempts.csv"
    done = {
        (r["Gloss"], int(r["Take"]))
        for r in read_rows(labels)
        if r["Participant ID"] == signer and r["Lighting"] == lighting
    }
    order = prompts(signs, reps, seed, signer, lighting)
    todo = [p for p in order if (p.gloss, p.take) not in done]
    say(
        f"{signer} / {lighting}: {len(todo)} prompts left of {len(signs) * reps}. "
        "Redo only for a wrong or unfinished sign or a capture problem. "
        "Ctrl+C stops; rerun resumes."
    )
    seen = len(read_index(store))  # ignore anything stored before this session
    kept = 0
    for i, p in enumerate(todo, 1):
        while True:
            say(f"\n[{i}/{len(todo)}]  SIGN:  {p.english.upper()}   ({p.gloss}, take {p.take})")
            say("  Tap Listen in the app and sign once.")
            entry, seen = wait(store, seen)
            say(
                f"  received {entry['n_frames']} frames at {entry['fps']:.1f} fps, "
                f"{entry['width']}x{entry['height']}, source {entry['source']}"
            )
            choice = ask("  Enter = keep, r = redo, s = skip this sign, q = quit: ").strip().lower()
            note = ask("  reason: ").strip() if choice in ("r", "s") else ""
            decision = {"": "keep", "r": "redo", "s": "skip", "q": "quit"}.get(choice, "redo")
            append_row(
                attempts,
                ATTEMPT_FIELDS,
                {
                    "Participant ID": signer,
                    "Lighting": lighting,
                    "Gloss": p.gloss,
                    "Take": p.take,
                    "Request id": entry["request_id"],
                    "Decision": decision,
                    "Note": note,
                },
            )
            if decision == "keep":
                append_row(
                    labels,
                    LABEL_FIELDS,
                    {
                        "Participant ID": signer,
                        "Video file": f"{entry['request_id']}.npz",
                        "Gloss": p.gloss,
                        "Lighting": lighting,
                        "Take": p.take,
                        "Request time": entry.get("stored_at", ""),
                    },
                )
                kept += 1
            if decision == "quit":
                say(f"Stopped. Kept {kept} this session.")
                return kept
            if decision != "redo":
                break
    say(f"\nSession complete. Kept {kept}.")
    return kept


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("signs", help="write the protocol's sign list")
    s.add_argument("--vocab", type=Path, default=CONFIGS_DIR / "vocab_250.json")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, default=CONFIGS_DIR / "glasses_signs.json")
    r = sub.add_parser("record", help="run a recording session")
    r.add_argument("--store", type=Path, required=True, help="the server's ASL_LANDMARK_STORE")
    r.add_argument("--signs", type=Path, default=CONFIGS_DIR / "glasses_signs.json")
    r.add_argument("--signer", required=True, help="pseudonymous code, e.g. S1 (never a name)")
    r.add_argument("--lighting", required=True, choices=["bright", "dim"])
    r.add_argument("--reps", type=int, default=1, help="takes per sign per lighting")
    r.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    if a.cmd == "signs":
        chosen = pick_signs(load_vocab(a.vocab), a.n, a.seed)
        a.out.write_text(
            json.dumps(
                {
                    "vocab": a.vocab.name,
                    "n": a.n,
                    "seed": a.seed,
                    "method": "uniform random sample without replacement (random.Random(seed))",
                    "signs": chosen,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {len(chosen)} signs to {a.out}")
    else:
        signs = json.loads(a.signs.read_text(encoding="utf-8"))["signs"]
        try:
            record(a.store, signs, a.signer, a.lighting, a.reps, a.seed)
        except KeyboardInterrupt:
            print("\nStopped. Rerun the same command to resume.")


if __name__ == "__main__":
    main()
