"""Top-1 by signer group (ASL Citizen demographics) and the spread over test signers.

    uv run python -m asl_ml.signer_groups --model-dir artifacts/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean \\
        --condition glasses_like=landmarks/asl_citizen/glasses_like

Groups come from <data>/asl_citizen/demographics/demographics.csv (columns id, gender, age, ...).
A group is reported only if it has at least --min-signers test signers, so that no row
describes one or two people. CIs resample signers (clips stay with their signer). Writes
<artifacts>/eval/<model_id>/signer_groups.md.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

ATTRIBUTES = ("gender", "age", "ASL level", "region")


def signer_bootstrap_ci(correct, signer, n_boot: int = 1000, seed: int = 0):
    """95% CI of clip-level accuracy, resampling signers with replacement."""
    ids = np.unique(signer)
    hits = np.array([correct[signer == s].sum() for s in ids], float)
    clips = np.array([(signer == s).sum() for s in ids], float)
    w = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), n_boot)
    acc = (w @ hits) / (w @ clips)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return float(lo), float(hi)


def group_rows(correct, signer, demographics: dict[str, dict], attributes, min_signers: int):
    """Rows (attribute, value, n_signers, n_clips, top1, ci) for groups with >= min_signers."""
    rows = []
    for attr in attributes:
        values = {s: (demographics.get(s, {}).get(attr) or "").strip() for s in np.unique(signer)}
        for v in sorted({v for v in values.values() if v}):
            members = [s for s, sv in values.items() if sv == v]
            if len(members) < min_signers:
                continue
            m = np.isin(signer, members)
            ci = signer_bootstrap_ci(correct[m], signer[m])
            rows.append((attr, v, len(members), int(m.sum()), float(correct[m].mean()), ci))
    return rows


def main(argv=None) -> None:
    from asl_ml.data import (
        artifacts_root,
        build_items,
        data_root,
        gloss_to_label,
        load_vocab,
        read_split,
    )
    from asl_ml.evaluate import parse_condition, predict_probs
    from asl_ml.train import pick_device

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--condition", action="append", default=[], metavar="NAME=DIR[,CSV]")
    p.add_argument("--demographics", default="asl_citizen/demographics/demographics.csv")
    p.add_argument("--min-signers", type=int, default=3)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    root = data_root(a.data_root)
    with open(root / a.demographics, newline="", encoding="utf-8-sig") as f:
        demo = {r["id"].strip(): r for r in csv.DictReader(f)}
    cfg = json.loads((a.model_dir / "config.json").read_text(encoding="utf-8"))
    g2l = gloss_to_label(load_vocab(a.model_dir / "vocab.json"))
    device = pick_device(a.device)
    model = torch.jit.load(str(a.model_dir / "model.pt"), map_location=device).eval()
    out = artifacts_root(a.artifacts_root) / "eval" / cfg["model_id"]
    out.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Signer groups: {cfg['model_id']}",
        "",
        "Top-1 (%) on the test split by ASL Citizen demographic group, only for groups with at "
        f"least {a.min_signers} test signers. 95% CIs resample signers (1000 resamples).",
    ]
    for spec in a.condition or ["clean=landmarks/asl_citizen/clean"]:
        c = parse_condition(spec, root)
        items, _ = build_items(read_split(c.split_csv), c.landmarks_dir, g2l)
        probs = predict_probs(model, cfg, [it.path for it in items], device, aspect_ref=c.aspect)
        correct = probs.argmax(1) == np.array([it.label for it in items])
        signer = np.array([it.signer for it in items])
        per_signer = sorted(correct[signer == s].mean() for s in np.unique(signer))
        lines += [
            "",
            f"## {c.name}",
            "",
            f"All: {100 * correct.mean():.2f} over {len(np.unique(signer))} signers, "
            f"{len(correct)} clips. Per-signer top-1: min {100 * per_signer[0]:.2f}, median "
            f"{100 * float(np.median(per_signer)):.2f}, max {100 * per_signer[-1]:.2f}.",
            "",
            "| Attribute | Group | Signers | Clips | Top-1 | 95% CI |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for attr, v, ns, nc, acc, (lo, hi) in group_rows(
            correct, signer, demo, ATTRIBUTES, a.min_signers
        ):
            lines.append(
                f"| {attr} | {v} | {ns} | {nc} | {100 * acc:.2f} | {100 * lo:.2f}-{100 * hi:.2f} |"
            )
    (out / "signer_groups.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "signer_groups.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
