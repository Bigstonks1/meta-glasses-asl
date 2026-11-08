"""Evaluate a model artifact: top-1/top-5 with 95% bootstrap CIs per condition, plus tau selection.

    uv run python -m asl_ml.evaluate --model-dir artifacts/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean \\
        --condition crf36=landmarks/asl_citizen/crf36 \\
        --condition glasses=landmarks/glasses,glasses/labels.csv \\
        --select-threshold 0.90 [--write-threshold]

A condition is NAME=LANDMARKS_DIR[,SPLIT_CSV]; relative paths are under the data root and the
split CSV defaults to asl_citizen/splits/test.csv (unseen test signers). --select-threshold P
picks tau on the VAL split (clean landmarks, asl_citizen/splits/val.csv) as the lowest score
threshold whose accepted predictions reach precision P, and reports its coverage there and on
every condition. Writes <artifacts>/eval/<model_id>/results.{md,csv} (+ threshold.json).
It evaluates the exported TorchScript model with the same preprocessing the server uses.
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
from asl_ml.landmarks import load_npz
from asl_ml.preprocess import load_keypoint_set, preprocess
from asl_ml.train import pick_device

N_BOOT = 1000


def predict_probs(model, cfg: dict, paths: list[Path], device, batch_size: int = 64) -> np.ndarray:
    kps = load_keypoint_set(cfg["keypoint_set"])
    out = []
    for i in range(0, len(paths), batch_size):
        x = np.stack(
            [
                preprocess(load_npz(p)[0], kps, cfg["normalization"], cfg["num_frames"])
                for p in paths[i : i + batch_size]
            ]
        )
        with torch.no_grad():
            logits = model(torch.from_numpy(x).to(device))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def topk_correct(probs: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return (topk == labels[:, None]).any(axis=1)


def bootstrap_ci(correct: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of the mean over clips (clip-level resampling)."""
    if len(correct) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, len(correct), (N_BOOT, len(correct)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def select_threshold(top1: np.ndarray, correct: np.ndarray, target_precision: float):
    """Lowest tau (among observed top-1 scores) whose accepted set has precision >= target.
    Returns (tau, precision, coverage); tau = 1.0 with coverage 0 if no threshold reaches it."""
    order = np.argsort(-top1)
    s, c = top1[order], correct[order].astype(float)
    precision = np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.nonzero(precision >= target_precision)[0]
    if len(ok) == 0:
        return 1.0, float("nan"), 0.0
    # Accepting the top-(i+1) scores; ties at s[i] are all accepted by `score >= tau`.
    i = ok[-1]
    tau = float(s[i])
    acc = top1 >= tau
    return tau, float(correct[acc].mean()), float(acc.mean())


def resolve(p: str, root: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--vocab", type=Path, default=None, help="vocab JSON (default: the copy in the model dir)"
    )
    p.add_argument("--condition", action="append", required=True, metavar="NAME=DIR[,CSV]")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="default: <artifacts>/eval/<model_id>")
    p.add_argument("--select-threshold", type=float, default=None, metavar="PRECISION")
    p.add_argument("--val-landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--val-csv", default="asl_citizen/splits/val.csv")
    p.add_argument(
        "--write-threshold",
        action="store_true",
        help="store the selected tau in the artifact's config.json",
    )
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    root = data_root(a.data_root)
    device = pick_device(a.device)
    cfg = json.loads((a.model_dir / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((a.model_dir / "labels.json").read_text(encoding="utf-8"))
    vocab_path = a.vocab or a.model_dir / "vocab.json"
    g2l = gloss_to_label(load_vocab(vocab_path))
    if len(set(g2l.values())) != len(labels):
        raise SystemExit(f"{vocab_path} has {len(set(g2l.values()))} classes, model {len(labels)}")
    model = torch.jit.load(str(a.model_dir / "model.pt"), map_location=device).eval()
    out = a.out or artifacts_root(a.artifacts_root) / "eval" / cfg["model_id"]
    out.mkdir(parents=True, exist_ok=True)

    def run(lm_dir: Path, split_csv: Path):
        items, missing = build_items(read_split(split_csv), lm_dir, g2l)
        probs = predict_probs(model, cfg, [it.path for it in items], device)
        y = np.array([it.label for it in items], np.int64)
        return probs, y, missing

    tau = cfg["confidence_threshold"]
    tau_note = f"tau = {tau:.4f} from config.json"
    thr = None
    if a.select_threshold is not None:
        probs, y, _ = run(resolve(a.val_landmarks, root), resolve(a.val_csv, root))
        t, prec, cov = select_threshold(probs.max(1), topk_correct(probs, y, 1), a.select_threshold)
        thr = {
            "target_precision": a.select_threshold,
            "threshold": t,
            "val_precision": prec,
            "val_coverage": cov,
            "val_clips": len(y),
        }
        tau = t
        tau_note = (
            f"tau = {t:.4f} selected on val (n={len(y)}) for precision >= "
            f"{a.select_threshold:.2f}: val precision {prec:.4f}, coverage {cov:.4f}"
        )
        (out / "threshold.json").write_text(json.dumps(thr, indent=2) + "\n", encoding="utf-8")
        if a.write_threshold:
            cfg["confidence_threshold"] = t
            (a.model_dir / "config.json").write_text(
                json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
            )

    rows = []
    for spec in a.condition:
        name, _, rest = spec.partition("=")
        lm_dir, _, split_csv = rest.partition(",")
        probs, y, missing = run(
            resolve(lm_dir, root), resolve(split_csv or "asl_citizen/splits/test.csv", root)
        )
        c1, c5 = topk_correct(probs, y, 1), topk_correct(probs, y, 5)
        accepted = probs.max(1) >= tau if len(y) else np.zeros(0, bool)
        rows.append(
            {
                "condition": name,
                "n": len(y),
                "missing": missing,
                "top1": c1.mean() if len(y) else float("nan"),
                "top1_ci": bootstrap_ci(c1),
                "top5": c5.mean() if len(y) else float("nan"),
                "top5_ci": bootstrap_ci(c5),
                "coverage": accepted.mean() if len(y) else float("nan"),
                "selective_acc": c1[accepted].mean() if accepted.any() else float("nan"),
            }
        )

    write_tables(out, cfg["model_id"], rows, tau_note)
    print((out / "results.md").read_text(encoding="utf-8"))


def write_tables(out: Path, model_id: str, rows: list[dict], tau_note: str) -> None:
    def pct(x):
        return "n/a" if x != x else f"{100 * x:.2f}"

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "condition",
                "n",
                "missing",
                "top1",
                "top1_lo",
                "top1_hi",
                "top5",
                "top5_lo",
                "top5_hi",
                "coverage",
                "selective_acc",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["condition"],
                    r["n"],
                    r["missing"],
                    r["top1"],
                    *r["top1_ci"],
                    r["top5"],
                    *r["top5_ci"],
                    r["coverage"],
                    r["selective_acc"],
                ]
            )
    lines = [
        f"# Evaluation: {model_id}",
        "",
        f"Top-k accuracy (%) with 95% bootstrap CIs ({N_BOOT} clip-level resamples). {tau_note}.",
        "",
        "| Condition | n | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {pct(r['top1'])} | {pct(r['top1_ci'][0])}-"
            f"{pct(r['top1_ci'][1])} | {pct(r['top5'])} | {pct(r['top5_ci'][0])}-"
            f"{pct(r['top5_ci'][1])} | {pct(r['coverage'])} | {pct(r['selective_acc'])} |"
        )
    if any(r["missing"] for r in rows):
        lines += [
            "",
            "Clips without landmarks were skipped: "
            + ", ".join(f"{r['condition']} {r['missing']}" for r in rows if r["missing"]),
        ]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
