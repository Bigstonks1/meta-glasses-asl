"""Comparison tables: each comparison retrain (asl_ml.retrain) against transformer-hpl-vidaug-v1.

    python -m asl_ml.retrain_compare --exclude openhands-slgcn-scratch-vidaug-v1 \
        --exclude openhands-slgcn-wlasl-ft-vidaug-v1    # the two 30-epoch SL-GCN runs

For clean and glasses_like test clips: top-1/top-5 with 95% bootstrap CIs for the run and for ours
on the clips both were evaluated on, and the paired 95% bootstrap CI of ext - ours
(asl_ml.evaluate).
Plus tau with its val precision and coverage (from the run's results.md), init source, epochs, and
batching (from its train_config.yaml). Per-clip correctness comes from inference on the saved
models (no training) and is cached in <out>/per_clip/<model_id>.csv; --recompute redoes it.
Each run's recomputed top-1 is checked against its eval/<id>/results.csv.
Writes <artifacts>/eval/retrain-comparison/summary.md and <run>.md.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from asl_ml import baselines as bl
from asl_ml import evaluate as ev
from asl_ml import retrain as rt
from asl_ml.data import (
    artifacts_root,
    build_items,
    data_root,
    gloss_to_label,
    load_vocab,
    read_split,
)
from asl_ml.retrain_progress import label
from asl_ml.train import pick_device

REFERENCE = "transformer-hpl-vidaug-v1"
CONDITIONS = ("clean", "glasses_like")
TEST_CSV = "asl_citizen/splits/test.csv"
NUM = r"(\d+(?:\.\d+)?|nan)"
TAU_RE = re.compile(rf"tau = {NUM} selected .*?val precision {NUM}, coverage {NUM}")


def init_source(run: dict, manifest: dict) -> str:
    init = run.get("init")
    if init is None:
        return "scratch"
    if manifest[init].get("wlasl_trained"):
        return "WLASL weights"
    return "Kaggle ISLR weights" if init.startswith("kaggle") else "ASL Citizen released weights"


def batching(train: dict) -> str:
    parts = [f"batch {train['batch_size']}"]
    if "max_frames_per_batch" in train:
        parts.append(f"max {train['max_frames_per_batch']} frames/batch, length-grouped")
    if "val_batch_size" in train:
        parts.append(f"eval batch {train['val_batch_size']}")
    return "; ".join(parts)


def read_tau(results_md: Path) -> tuple[float, float, float]:
    m = TAU_RE.search(results_md.read_text(encoding="utf-8"))
    return tuple(float(x) for x in m.groups()) if m else (float("nan"),) * 3


def save_per_clip(path: Path, per_clip: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "stem", "top1", "top5"])
        for cond, clips in per_clip.items():
            for stem, (c1, c5) in clips.items():
                w.writerow([cond, stem, int(c1), int(c5)])


def load_per_clip(path: Path) -> dict:
    out: dict = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["condition"], {})[r["stem"]] = (r["top1"] == "1", r["top5"] == "1")
    return out


def _correct(scores: np.ndarray, y: np.ndarray, stems: list[str]) -> dict:
    c1, c5 = ev.topk_correct(scores, y, 1), ev.topk_correct(scores, y, 5)
    return {s: (bool(a), bool(b)) for s, a, b in zip(stems, c1, c5, strict=True)}


def landmark_per_clip(model_dir: Path, root: Path, device) -> dict:
    """As asl_ml.evaluate scores the model's test clips."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    g2l = gloss_to_label(load_vocab(model_dir / "vocab.json"))
    model = torch.jit.load(str(model_dir / "model.pt"), map_location=device).eval()
    out = {}
    for cond in CONDITIONS:
        items, _ = build_items(
            read_split(root / TEST_CSV), root / "landmarks/asl_citizen" / cond, g2l
        )
        probs = ev.predict_probs(model, cfg, [it.path for it in items], device)
        y = np.array([it.label for it in items], np.int64)
        out[cond] = _correct(probs, y, [it.path.stem for it in items])
        print(f"  {model_dir.name} {cond}: n={len(y)}", flush=True)
    return out


def video_per_clip(model_dir: Path, rcfg: dict, root: Path, device) -> dict:
    """As asl_ml.retrain.eval_video scores the test clips."""
    from asl_ml.degrade import load_conditions

    g2l = gloss_to_label(load_vocab(model_dir / "vocab.json"))
    model = torch.jit.load(str(model_dir / "model.pt"), map_location=device).eval()
    items = rt.video_items(read_split(root / TEST_CSV), g2l, root, [])
    degradations = load_conditions()
    out = {}
    for cond in CONDITIONS:
        lm_dir = root / "landmarks/asl_citizen" / cond
        sub = [it for it in items if (lm_dir / f"{it[1]}.npz").is_file()]
        loader = rt._video_loader(sub, degradations, cond, rcfg["i3d_train"])
        logits, y = rt.predict_logits(model, loader, device)
        out[cond] = _correct(logits, y, [it[1] for it in sub])
        print(f"  {model_dir.name} {cond}: n={len(y)}", flush=True)
    return out


def compare(ext: dict, ours: dict) -> dict:
    """Both models on the clips both have; ext - ours with a paired bootstrap CI."""
    stems = sorted(set(ext) & set(ours))
    row = {"n": len(stems)}
    for k, i in (("1", 0), ("5", 1)):
        e = {s: ext[s][i] for s in stems}
        o = {s: ours[s][i] for s in stems}
        for name, d in (("ext", e), ("ours", o)):
            c = np.array(list(d.values()), float)
            row[f"{name}_top{k}"] = c.mean() if len(c) else float("nan")
            row[f"{name}_top{k}_ci"] = ev.bootstrap_ci(c)
        row[f"d_top{k}"] = ev.paired_delta(o, e)
    return row


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.2f}"


def _ci(v: float, ci) -> str:
    return f"{_pct(v)} ({_pct(ci[0])}-{_pct(ci[1])})"


def _delta(d) -> str:
    return "n/a" if d[0] != d[0] else f"{100 * d[0]:+.2f} ({100 * d[1]:+.2f} to {100 * d[2]:+.2f})"


def _f(x: float) -> str:
    return "n/a" if x != x else f"{x:.4f}"


def run_info(rid: str, rcfg: dict, manifest: dict, arts: Path) -> dict:
    tc = yaml.safe_load((arts / "models" / rid / "train_config.yaml").read_text("utf-8"))["train"]
    tau, prec, cov = read_tau(arts / "eval" / rid / "results.md")
    with open(arts / "eval" / rid / "results.csv", newline="", encoding="utf-8") as f:
        recorded = {r["condition"]: float(r["top1"]) for r in csv.DictReader(f)}
    return {
        "label": label(rid),
        "init": init_source(rcfg["runs"][rid], manifest),
        "epochs": tc["epochs"],
        "batching": batching(tc),
        "tau": tau,
        "val_precision": prec,
        "coverage": cov,
        "recorded_top1": recorded,
    }


SUMMARY_HEADER = (
    "| Run | Init | Epochs | Batching | Condition | n | Ext top-1 (95% CI) | Ours top-1 (95% CI) "
    "| Ext - ours top-1 (paired 95% CI) | Ext top-5 (95% CI) | Ours top-5 (95% CI) | tau "
    "| Val precision @tau | Coverage @tau |\n"
    "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def summary_rows(rid: str, info: dict, rows: dict) -> list[str]:
    out = []
    for cond, r in rows.items():
        out.append(
            f"| {info['label']} | {info['init']} | {info['epochs']} | {info['batching']} | {cond} "
            f"| {r['n']} | {_ci(r['ext_top1'], r['ext_top1_ci'])} "
            f"| {_ci(r['ours_top1'], r['ours_top1_ci'])} | {_delta(r['d_top1'])} "
            f"| {_ci(r['ext_top5'], r['ext_top5_ci'])} | {_ci(r['ours_top5'], r['ours_top5_ci'])} "
            f"| {_f(info['tau'])} | {_f(info['val_precision'])} | {_f(info['coverage'])} |"
        )
    return out


def run_markdown(rid: str, info: dict, rows: dict, checks: dict) -> str:
    lines = [
        f"# {info['label']} vs {REFERENCE}",
        "",
        f"Init: {info['init']}. Epochs: {info['epochs']}. Batching: {info['batching']}. "
        f"tau = {_f(info['tau'])} (val precision {_f(info['val_precision'])}, "
        f"coverage {_f(info['coverage'])}; selected on clean val for precision >= 0.95). "
        "Comparison-only model, never served.",
        "",
        "Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs "
        f"({ev.N_BOOT} clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.",
        "",
        "| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 "
        "| Ext - ours top-5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, r in rows.items():
        lines.append(
            f"| {cond} | {r['n']} | {_ci(r['ext_top1'], r['ext_top1_ci'])} "
            f"| {_ci(r['ours_top1'], r['ours_top1_ci'])} | {_delta(r['d_top1'])} "
            f"| {_ci(r['ext_top5'], r['ext_top5_ci'])} | {_ci(r['ours_top5'], r['ours_top5_ci'])} "
            f"| {_delta(r['d_top5'])} |"
        )
    lines += ["", "Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:", ""]
    lines += [f"- {c}: {v}" for c, v in checks.items()]
    return "\n".join(lines) + "\n"


def recompute_check(per_clip: dict, recorded: dict) -> dict:
    out = {}
    for cond, clips in per_clip.items():
        top1 = float(np.mean([c1 for c1, _ in clips.values()]))
        rec = recorded.get(cond, float("nan"))
        ok = abs(top1 - rec) < 1e-9
        out[cond] = (
            f"{_pct(top1)} recomputed, {_pct(rec)} recorded ({'match' if ok else 'MISMATCH'})"
        )
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--exclude", action="append", default=[], metavar="RUN_ID")
    p.add_argument("--recompute", action="store_true", help="redo the cached per-clip results")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    rcfg = rt.load_rcfg()
    manifest = yaml.safe_load(bl.MANIFEST.read_text(encoding="utf-8"))
    root, arts = data_root(), artifacts_root()
    out = a.out or arts / "eval" / "retrain-comparison"
    device = pick_device(a.device)

    def cached(model_id: str, fn) -> dict:
        path = out / "per_clip" / f"{model_id}.csv"
        if path.is_file() and not a.recompute:
            return load_per_clip(path)
        print(f"inference: {model_id}", flush=True)
        per_clip = fn()
        save_per_clip(path, per_clip)
        return per_clip

    ours = cached(REFERENCE, lambda: landmark_per_clip(arts / "models" / REFERENCE, root, device))
    summary = [
        f"# Comparison retrains vs {REFERENCE}",
        "",
        "Test split (ASL Citizen test signers), clips both models were evaluated on. Top-k "
        f"accuracy (%) with 95% bootstrap CIs ({ev.N_BOOT} clip-level resamples); ext - ours in "
        "percentage points with a 95% paired bootstrap CI. tau selected on clean val for "
        "precision >= 0.95. All runs are comparison-only and never served; [WLASL-initialized] "
        "runs started from WLASL-trained weights and were trained only on ASL Citizen.",
        "",
        SUMMARY_HEADER,
    ]
    for rid, run in rcfg["runs"].items():
        if rid in a.exclude:
            continue
        model_dir = arts / "models" / rid
        if run["arch"] == "i3d":
            ext = cached(rid, lambda d=model_dir: video_per_clip(d, rcfg, root, device))
        else:
            ext = cached(rid, lambda d=model_dir: landmark_per_clip(d, root, device))
        info = run_info(rid, rcfg, manifest, arts)
        rows = {c: compare(ext[c], ours[c]) for c in CONDITIONS}
        checks = recompute_check(ext, info["recorded_top1"])
        (out / f"{rid}.md").write_text(run_markdown(rid, info, rows, checks), encoding="utf-8")
        summary += summary_rows(rid, info, rows)
        print(f"{rid}: " + "; ".join(checks.values()), flush=True)
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
