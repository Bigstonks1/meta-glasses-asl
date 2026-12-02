"""Compare a full-vocabulary model with a 250-sign model on the 250 signs' test clips.

    uv run python -m asl_ml.vocab_compare \\
        --small ../artifacts/models/transformer-hpl-v1 \\
        --full ../artifacts/models/transformer-hpl-full-v1

On the unseen test signers' clips of the small model's signs (asl_citizen/splits/test.csv), reports
top-1/top-5 with 95% bootstrap CIs for:
  small            the 250-sign model (its own 250-way output)
  full_restricted  the full model, scores restricted to the same signs (a like-for-like 250-way
                   comparison; isolates the effect of training with 2,481 extra signs)
  full_open        the full model's own 2,731-way output (what the wearer would get if it were
                   served: other signs can now be confused with these)
and paired deltas vs `small`. Writes <artifacts>/eval/vocab_compare/<full id>/results.{md,csv}.
Each small-vocab entry must map to exactly one full-vocab entry (by ASL Citizen gloss); merged
entries are mapped to the full entries of all their glosses, and a prediction of any of them counts.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from asl_ml.data import (
    artifacts_root,
    build_items,
    data_root,
    gloss_to_label,
    load_vocab,
    read_split,
)
from asl_ml.evaluate import bootstrap_ci, paired_delta, predict_probs
from asl_ml.train import pick_device


def class_map(small: list[dict], full: list[dict]) -> list[list[int]]:
    """For each small entry id: the full-vocab ids of its ASL Citizen glosses."""
    g2full = gloss_to_label(full)
    out = []
    for e in small:
        ids = sorted(
            {g2full[g] for g in e.get("asl_citizen_glosses") or [e["gloss"]] if g in g2full}
        )
        if not ids:
            raise ValueError(f"small-vocab entry {e['gloss']!r} has no full-vocab class")
        out.append(ids)
    return out


def scores(probs_full: np.ndarray, cmap: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """(restricted (N, n_small): each small class's summed full probs, renormalized;
    open (N, n_small + 1): the same sums plus one 'any other sign' column, unnormalized)."""
    sums = np.stack([probs_full[:, ids].sum(1) for ids in cmap], 1)
    restricted = sums / np.clip(sums.sum(1, keepdims=True), 1e-12, None)
    other = 1.0 - sums.sum(1, keepdims=True)
    return restricted, np.concatenate([sums, other], 1)


def topk(probs: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    return (np.argsort(-probs, 1)[:, :k] == labels[:, None]).any(1)


def open_topk(probs_full: np.ndarray, labels: np.ndarray, cmap, k: int) -> np.ndarray:
    """Correct if any of the true small class's full ids is among the full model's top-k."""
    top = np.argsort(-probs_full, 1)[:, :k]
    return np.array([bool(set(top[i]) & set(cmap[labels[i]])) for i in range(len(labels))])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--small", type=Path, required=True, help="250-sign model dir")
    p.add_argument("--full", type=Path, required=True, help="full-vocabulary model dir")
    p.add_argument("--landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--split-csv", default="asl_citizen/splits/test.csv")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    root = data_root(a.data_root)
    device = pick_device(a.device)
    small_v, full_v = load_vocab(a.small / "vocab.json"), load_vocab(a.full / "vocab.json")
    cmap = class_map(small_v, full_v)
    items, missing = build_items(
        read_split(root / a.split_csv), root / a.landmarks, gloss_to_label(small_v)
    )
    paths, labels = [it.path for it in items], np.array([it.label for it in items])
    keys = [pth.stem for pth in paths]

    def run(model_dir):
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = torch.jit.load(str(model_dir / "model.pt"), map_location=device).eval()
        return predict_probs(model, cfg, paths, device), cfg["model_id"]

    p_small, small_id = run(a.small)
    p_full, full_id = run(a.full)
    restricted, _ = scores(p_full, cmap)
    rows = {
        "small": (small_id, topk(p_small, labels, 1), topk(p_small, labels, 5)),
        "full_restricted": (full_id, topk(restricted, labels, 1), topk(restricted, labels, 5)),
        "full_open": (
            full_id,
            open_topk(p_full, labels, cmap, 1),
            open_topk(p_full, labels, cmap, 5),
        ),
    }
    ref1 = dict(zip(keys, rows["small"][1], strict=True))
    ref5 = dict(zip(keys, rows["small"][2], strict=True))
    table = []
    for name, (mid, c1, c5) in rows.items():
        lo1, hi1 = bootstrap_ci(c1)
        lo5, hi5 = bootstrap_ci(c5)
        d1 = paired_delta(ref1, dict(zip(keys, c1, strict=True)))
        d5 = paired_delta(ref5, dict(zip(keys, c5, strict=True)))
        table.append([name, mid, len(c1), c1.mean(), lo1, hi1, c5.mean(), lo5, hi5, *d1, *d5])

    out = a.out or artifacts_root() / "eval" / "vocab_compare" / full_id
    out.mkdir(parents=True, exist_ok=True)
    header = [
        "scoring",
        "model",
        "n",
        "top1",
        "top1_lo",
        "top1_hi",
        "top5",
        "top5_lo",
        "top5_hi",
        "d_top1",
        "d_top1_lo",
        "d_top1_hi",
        "d_top5",
        "d_top5_lo",
        "d_top5_hi",
    ]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *table])
    pct = lambda v: f"{100 * v:.2f}"  # noqa: E731
    pp = lambda d, lo, hi: f"{100 * d:+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f})"  # noqa: E731
    md = [
        f"# Vocabulary comparison: {small_id} vs {full_id}",
        "",
        f"Test-signer clips of the {len(small_v)} signs of `{small_id}` ({a.split_csv}; "
        f"n={len(items)}, {missing} without landmarks). Top-k (%) with 95% bootstrap CIs; "
        f"delta in percentage points vs `small` on the same clips (95% paired bootstrap). "
        f"`full_restricted`: `{full_id}` scored only over these {len(small_v)} signs. "
        f"`full_open`: its own {len(full_v)}-way output.",
        "",
        "| Scoring | Model | n | Top-1 | 95% CI | Top-5 | 95% CI | Delta top-1 | Delta top-5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        md.append(
            f"| {r[0]} | {r[1]} | {r[2]} | {pct(r[3])} | {pct(r[4])}-{pct(r[5])} | {pct(r[6])} | "
            f"{pct(r[7])}-{pct(r[8])} | {pp(*r[9:12])} | {pp(*r[12:15])} |"
        )
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
