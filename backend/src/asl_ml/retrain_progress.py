"""Progress and results of the comparison retrains (asl_ml.retrain): one row per run.

    python -m asl_ml.retrain_progress [--interval 15] [--once] [--save PNG]

Reads only the runs' train_log.jsonl, eval results.csv, and <artifacts>/retrain.log, so it cannot
disturb the run. Shows status (waiting / training epoch x of y / evaluating / done / failed) and
clean + glasses_like top-1 with 95% CIs, next to transformer-hpl-vidaug-v1. --once prints the
same table as markdown (results come from the eval CSVs, never hand-typed).
"""

import argparse
import csv
import json
import re
from pathlib import Path

import yaml

from asl_ml.data import artifacts_root
from asl_ml.preprocess import CONFIGS_DIR

REFERENCE = "transformer-hpl-vidaug-v1"
CONDITIONS = ("clean", "glasses_like")
START_RE = re.compile(r"^=== (\S+) \(", re.M)  # "=== skip <id> (" and "=== all done (" do not match


def label(run_id: str) -> str:
    return f"{run_id} [WLASL-initialized]" if "wlasl" in run_id else run_id


def run_ids() -> list[str]:
    cfg = yaml.safe_load((CONFIGS_DIR / "retrain_baselines.yaml").read_text(encoding="utf-8"))
    return list(cfg["runs"])


def read_results(csv_path: Path) -> dict[str, dict]:
    if not csv_path.is_file():
        return {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["condition"]: r for r in csv.DictReader(f)}


def status(run_id: str, arts: Path, log_text: str) -> str:
    """From the log's latest start of each run: an earlier FAILED line is history, and only the
    most recently started run can be active, whatever train_log.jsonl an earlier attempt left."""
    starts = {m[1]: m.start() for m in START_RE.finditer(log_text)}  # last start of each run
    if run_id in starts and log_text.rfind(f"FAILED {run_id}") > starts[run_id]:
        return "failed"
    if (arts / "eval" / run_id / "results.csv").is_file():
        return "done"
    if not starts or max(starts, key=starts.get) != run_id:
        return "waiting"
    model_dir = arts / "models" / run_id
    tlog = model_dir / "train_log.jsonl"
    if not tlog.is_file():
        return "waiting"
    epochs = [json.loads(line) for line in tlog.read_text("utf-8").splitlines() if line.strip()]
    total = yaml.safe_load((model_dir / "train_config.yaml").read_text("utf-8"))["train"]["epochs"]
    if (model_dir / "config.json").is_file():
        return "evaluating"
    return f"training epoch {len(epochs)} of {total}"


def _cell(results: dict, cond: str) -> str:
    r = results.get(cond)
    if not r:
        return "-"
    top1, lo, hi = (100 * float(r[k]) for k in ("top1", "top1_lo", "top1_hi"))
    return f"{top1:.2f} ({lo:.1f}-{hi:.1f})"


def rows(arts: Path) -> list[list[str]]:
    log_path = arts / "retrain.log"
    log_text = log_path.read_text("utf-8", errors="replace") if log_path.is_file() else ""
    out = [
        [
            f"{REFERENCE} (ours)",
            "done",
            *[
                _cell(read_results(arts / "eval" / REFERENCE / "results.csv"), c)
                for c in CONDITIONS
            ],
        ]
    ]
    for rid in run_ids():
        results = read_results(arts / "eval" / rid / "results.csv")
        out.append(
            [label(rid), status(rid, arts, log_text), *[_cell(results, c) for c in CONDITIONS]]
        )
    return out


HEADER = ["model", "status", "clean top-1 % (95% CI)", "glasses_like top-1 % (95% CI)"]


def markdown(data: list[list[str]]) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|---|---|---:|---:|"]
    lines += ["| " + " | ".join(r) + " |" for r in data]
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--interval", type=float, default=15.0)
    p.add_argument("--once", action="store_true", help="print the markdown table and exit")
    p.add_argument("--save", type=Path, help="write one PNG of the table and exit")
    a = p.parse_args(argv)
    arts = artifacts_root()
    if a.once:
        print(markdown(rows(arts)))
        return

    import matplotlib

    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5.5))
    fig.canvas.manager.set_window_title("GlassSign comparison retrains")

    def draw() -> None:
        ax.clear()
        ax.axis("off")
        table = ax.table(cellText=rows(arts), colLabels=HEADER, loc="center", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        table.auto_set_column_width(col=list(range(len(HEADER))))

    if a.save:
        draw()
        fig.savefig(a.save, dpi=110, bbox_inches="tight")
        return
    plt.ion()
    while plt.fignum_exists(fig.number):
        draw()
        fig.canvas.draw_idle()
        plt.pause(a.interval)


if __name__ == "__main__":
    main()
