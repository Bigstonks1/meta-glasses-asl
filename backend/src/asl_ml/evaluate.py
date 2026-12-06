"""Evaluate a model artifact: top-1/top-5 with 95% bootstrap CIs per condition, plus tau selection.

    uv run python -m asl_ml.evaluate --model-dir artifacts/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean \\
        --condition crf36=landmarks/asl_citizen/crf36 \\
        --condition glasses=glasses/store,glasses/store/labels.csv \
        --condition glasses_aspect=glasses/store,glasses/store/labels.csv,aspect=4:3 \\
        --select-threshold 0.90 [--write-threshold]
    # E2: clean + every condition of configs/degradations.yaml that has landmarks
    uv run python -m asl_ml.evaluate --model-dir artifacts/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean --degradations

A condition is NAME=LANDMARKS_DIR[,SPLIT_CSV][,aspect=W:H]; relative paths are under the data root
and the split CSV defaults to asl_citizen/splits/test.csv (unseen test signers). aspect=W:H applies
asl_ml.preprocess.correct_aspect with that reference shape (what ASL_ASPECT_REF does in the server);
its clips must record frame_size (the server's landmark store does). --select-threshold P picks tau
on the VAL split (clean landmarks, asl_citizen/splits/val.csv) as the lowest score threshold whose
accepted predictions reach precision P, and reports its coverage there and on every condition. Each
condition also reports the share of its frames with at least one hand detected (Hands), and gets
its change vs the reference condition (default "clean"), in percentage points,
computed on the clips both conditions have, with a 95% paired bootstrap CI. Writes
<artifacts>/eval/<model_id>/results.{md,csv} (+ threshold.json).
It evaluates the exported TorchScript model with the same preprocessing the server uses.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from asl_ml.data import (
    artifacts_root,
    build_items,
    data_root,
    gloss_to_label,
    load_vocab,
    read_split,
)
from asl_ml.landmarks import Landmarks, load_frame_size, load_npz
from asl_ml.preprocess import CONFIGS_DIR, correct_aspect, model_input, parse_aspect
from asl_ml.selective import Scored, choose_tau, softmax
from asl_ml.train import pick_device

N_BOOT = 1000
DEGRADATIONS_CONFIG = CONFIGS_DIR / "degradations.yaml"


def load_clip(path: Path, aspect_ref: float | None = None) -> Landmarks:
    lm = load_npz(path)[0]
    if aspect_ref is None:
        return lm
    size = load_frame_size(path)
    if size is None:
        raise SystemExit(f"{path}: no frame_size recorded, so aspect= can't be applied")
    return correct_aspect(lm, *size, aspect_ref)


@dataclass(frozen=True)
class Condition:
    name: str
    landmarks_dir: Path
    split_csv: Path
    aspect: float | None


def parse_condition(spec: str, root: Path, default_csv: str = "asl_citizen/splits/test.csv"):
    """NAME=LANDMARKS_DIR[,SPLIT_CSV][,aspect=W:H] -> Condition, relative paths under root."""
    name, _, rest = spec.partition("=")
    fields = rest.split(",")
    opts = [f for f in fields[1:] if f.startswith("aspect=")]
    split_csv = next((f for f in fields[1:] if f not in opts), "") or default_csv
    aspect = parse_aspect(opts[0].removeprefix("aspect=")) if opts else None
    return Condition(name, resolve(fields[0], root), resolve(split_csv, root), aspect)


def predict_logits(
    model, cfg: dict, paths: list[Path], device, batch_size: int = 64, aspect_ref=None
) -> np.ndarray:
    if cfg.get("num_frames") is None:  # variable-length input: one clip at a time, unpadded
        batch_size = 1
    out = []
    for i in range(0, len(paths), batch_size):
        batch = paths[i : i + batch_size]
        x = np.stack([model_input(load_clip(p, aspect_ref), cfg) for p in batch])
        with torch.no_grad():
            out.append(model(torch.from_numpy(x).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def predict_probs(model, cfg: dict, paths: list[Path], device, **kw) -> np.ndarray:
    logits = predict_logits(model, cfg, paths, device, **kw)
    return softmax(logits) if len(logits) else logits


def hands_ratio(paths: list[Path]) -> float:
    """Share of all frames, over the clips, with at least one hand detected."""
    frames = [load_npz(p)[0].hands_detected() for p in paths]
    return float(np.concatenate(frames).mean()) if frames else float("nan")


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


def paired_delta(a: dict[str, bool], b: dict[str, bool], seed: int = 0):
    """mean(b - a) over common clips, with a 95% paired bootstrap CI. Returns (delta, lo, hi)."""
    common = sorted(a.keys() & b.keys())
    if not common:
        return float("nan"), float("nan"), float("nan")
    d = np.array([float(b[k]) - float(a[k]) for k in common])
    lo, hi = bootstrap_ci(d, seed)
    return float(d.mean()), lo, hi


def select_threshold(top1: np.ndarray, correct: np.ndarray, target_precision: float):
    """Lowest tau (among observed top-1 scores) whose accepted set has precision >= target.
    Returns (tau, precision, coverage); tau = 1.0 with coverage 0 if no threshold reaches it."""
    tau = choose_tau([Scored(top1, correct.astype(bool), np.zeros(len(top1)))], target_precision)
    if tau is None:
        return 1.0, float("nan"), 0.0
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
    p.add_argument("--condition", action="append", default=[], metavar="NAME=DIR[,CSV]")
    p.add_argument(
        "--degradations",
        nargs="?",
        const=DEGRADATIONS_CONFIG,
        type=Path,
        default=None,
        metavar="YAML",
        help="also evaluate NAME=landmarks/asl_citizen/NAME for every condition in this config "
        "(default configs/degradations.yaml) whose landmarks exist",
    )
    p.add_argument("--reference", default="clean", help="condition the deltas are relative to")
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
    if a.degradations:
        conds = yaml.safe_load(a.degradations.read_text(encoding="utf-8"))["conditions"]
        a.condition += [
            f"{n}=landmarks/asl_citizen/{n}"
            for n in conds
            if (root / "landmarks/asl_citizen" / n).is_dir()
        ]
    if not a.condition:
        p.error("give at least one --condition (or --degradations)")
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

    def run(lm_dir: Path, split_csv: Path, aspect_ref: float | None = None):
        items, missing = build_items(read_split(split_csv), lm_dir, g2l)
        paths = [it.path for it in items]
        probs = predict_probs(model, cfg, paths, device, aspect_ref=aspect_ref)
        y = np.array([it.label for it in items], np.int64)
        return probs, y, missing, [it.path.stem for it in items], paths

    tau = cfg["confidence_threshold"]
    tau_note = f"tau = {tau:.4f} from config.json"
    thr = None
    if a.select_threshold is not None:
        probs, y, *_ = run(resolve(a.val_landmarks, root), resolve(a.val_csv, root))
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
        c = parse_condition(spec, root)
        name = c.name
        probs, y, missing, stems, paths = run(c.landmarks_dir, c.split_csv, c.aspect)
        c1, c5 = topk_correct(probs, y, 1), topk_correct(probs, y, 5)
        accepted = probs.max(1) >= tau if len(y) else np.zeros(0, bool)
        rows.append(
            {
                "condition": name,
                "n": len(y),
                "missing": missing,
                "hands": hands_ratio(paths),
                "top1": c1.mean() if len(y) else float("nan"),
                "top1_ci": bootstrap_ci(c1),
                "top5": c5.mean() if len(y) else float("nan"),
                "top5_ci": bootstrap_ci(c5),
                "coverage": accepted.mean() if len(y) else float("nan"),
                "selective_acc": c1[accepted].mean() if accepted.any() else float("nan"),
                "per_clip": {
                    k: dict(zip(stems, c, strict=True)) for k, c in (("1", c1), ("5", c5))
                },
            }
        )
    ref = next((r for r in rows if r["condition"] == a.reference), None)
    for r in rows:
        for k in ("1", "5"):
            r[f"d_top{k}"] = (
                paired_delta(ref["per_clip"][k], r["per_clip"][k])
                if ref is not None
                else (float("nan"),) * 3
            )

    write_tables(out, cfg["model_id"], rows, tau_note, a.reference)
    print((out / "results.md").read_text(encoding="utf-8"))


def write_tables(
    out: Path, model_id: str, rows: list[dict], tau_note: str, reference: str = "clean"
) -> None:
    def pct(x):
        return "n/a" if x != x else f"{100 * x:.2f}"

    def delta(d):
        if d[0] != d[0]:
            return "n/a"
        return f"{100 * d[0]:+.2f} ({100 * d[1]:+.2f} to {100 * d[2]:+.2f})"

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "condition",
                "n",
                "missing",
                "hands",
                "top1",
                "top1_lo",
                "top1_hi",
                "top5",
                "top5_lo",
                "top5_hi",
                "coverage",
                "selective_acc",
                "d_top1",
                "d_top1_lo",
                "d_top1_hi",
                "d_top5",
                "d_top5_lo",
                "d_top5_hi",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["condition"],
                    r["n"],
                    r["missing"],
                    r.get("hands", float("nan")),
                    r["top1"],
                    *r["top1_ci"],
                    r["top5"],
                    *r["top5_ci"],
                    r["coverage"],
                    r["selective_acc"],
                    *r["d_top1"],
                    *r["d_top5"],
                ]
            )
    lines = [
        f"# Evaluation: {model_id}",
        "",
        f"Top-k accuracy (%) with 95% bootstrap CIs ({N_BOOT} clip-level resamples). {tau_note}.",
        "",
        f"Delta: percentage points vs `{reference}` on the clips both have (95% paired bootstrap).",
        "",
        "| Condition | n | Hands | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau "
        "| Delta top-1 | Delta top-5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {pct(r.get('hands', float('nan')))} | "
            f"{pct(r['top1'])} | {pct(r['top1_ci'][0])}-"
            f"{pct(r['top1_ci'][1])} | {pct(r['top5'])} | {pct(r['top5_ci'][0])}-"
            f"{pct(r['top5_ci'][1])} | {pct(r['coverage'])} | {pct(r['selective_acc'])} | "
            f"{delta(r['d_top1'])} | {delta(r['d_top5'])} |"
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
