"""Live training charts: follows every model's train_log.jsonl and redraws every few seconds.

    uv run python -m asl_ml.watch                     # all models under <artifacts>/models
    uv run python -m asl_ml.watch --models stgcn-openhands27-v1 transformer-hpl-v1 [--interval 5]

Panels: train loss, val top-1 (best epoch marked), learning rate, seconds per epoch. The title
shows the active run's epoch, best val top-1, and estimated time left. Close the window to quit.
Reads only aggregate metrics (no landmarks or frames).
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from asl_ml.data import artifacts_root


def _read_log(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # line still being written
                    pass
    except FileNotFoundError:
        pass
    return [r for r in rows if "epoch" in r]


def _planned_epochs(model_dir: Path) -> int | None:
    cfg = model_dir / "train_config.yaml"
    try:
        return int(yaml.safe_load(cfg.read_text(encoding="utf-8"))["train"]["epochs"])
    except Exception:
        return None


def _runs(models_dir: Path, names: list[str] | None) -> dict[str, Path]:
    dirs = [models_dir / n for n in names] if names else sorted(models_dir.glob("*"))
    return {d.name: d for d in dirs if (d / "train_log.jsonl").exists()}


def main(argv=None) -> None:
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models-dir", type=Path, default=artifacts_root() / "models")
    p.add_argument("--models", nargs="*", default=None, help="model ids (default: all)")
    p.add_argument("--interval", type=float, default=5.0, help="seconds between refreshes")
    a = p.parse_args(argv)

    plt.ion()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.canvas.manager.set_window_title("GlassSign training")
    (ax_loss, ax_acc), (ax_lr, ax_sec) = axes
    while plt.fignum_exists(fig.number):
        runs = _runs(a.models_dir, a.models)
        for ax in axes.flat:
            ax.cla()
            ax.grid(alpha=0.3)
        status = []
        newest_t, active = -1.0, None
        for name, d in runs.items():
            rows = _read_log(d / "train_log.jsonl")
            if not rows:
                continue
            ep = [r["epoch"] for r in rows]
            ax_loss.plot(ep, [r.get("train_loss") for r in rows], label=name)
            acc = [r.get("val_top1", float("nan")) for r in rows]
            (line,) = ax_acc.plot(ep, acc, label=name)
            best_i = max(range(len(acc)), key=lambda i: acc[i] if acc[i] == acc[i] else -1)
            ax_acc.plot(ep[best_i], acc[best_i], "o", color=line.get_color())
            ax_acc.annotate(
                f"{acc[best_i]:.1%}",
                (ep[best_i], acc[best_i]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
            ax_lr.plot(ep, [r.get("lr") for r in rows], label=name)
            ax_sec.plot(ep, [r.get("seconds") for r in rows], label=name)
            mtime = (d / "train_log.jsonl").stat().st_mtime
            if mtime > newest_t:
                newest_t, active = mtime, (name, d, rows, acc[best_i])
            status.append(f"{name}: ep {ep[-1]}, best val {acc[best_i]:.1%}")
        ax_loss.set_title("train loss")
        ax_acc.set_title("val top-1 (dot = best epoch)")
        ax_lr.set_title("learning rate")
        ax_sec.set_title("seconds per epoch")
        for ax in (ax_lr, ax_sec):
            ax.set_xlabel("epoch")
        if runs:
            ax_acc.legend(fontsize=8, loc="lower right")
        title = "waiting for train_log.jsonl files in " + str(a.models_dir)
        if active:
            name, d, rows, best = active
            planned = _planned_epochs(d)
            left = ""
            if planned and rows[-1]["epoch"] < planned and time.time() - newest_t < 120:
                secs = [r.get("seconds", 0) for r in rows[-10:]]
                eta = (planned - rows[-1]["epoch"]) * (sum(secs) / len(secs))
                left = f", ~{eta / 60:.0f} min left"
            done = planned and rows[-1]["epoch"] >= planned
            title = (
                f"{name}: epoch {rows[-1]['epoch']}/{planned or '?'}{left}"
                f"{' (done)' if done else ''}, best val top-1 {best:.1%}"
            )
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.canvas.draw_idle()
        plt.pause(a.interval)


if __name__ == "__main__":
    main()
