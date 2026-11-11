"""Live view of the external-baseline run: one grid, models by conditions.

    uv run python -m asl_ml.baselines_progress [--log PATH] [--interval 10] [--once] [--save PNG]

Reads only the log written by scripts/run_baselines.sh (default <artifacts>/baselines.log), so it
cannot disturb the run. A finished cell shows the external model's top-1 and its difference from
ours on the same clips and shared signs; the running cell shows clips done. --once prints text.
Local only: aggregate numbers, never frames or landmarks.
"""

import argparse
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from asl_ml.data import artifacts_root

CONDITIONS = (
    "clean",
    "res360",
    "crf23",
    "crf30",
    "crf36",
    "crf42",
    "fps15",
    "fps10",
    "view_mild",
    "view_strong",
    "motion_mild",
    "motion_strong",
    "glasses_like",
)
VIDEO_MODELS = ("asl-citizen-i3d", "wlasl-i3d")  # evaluated on these two conditions only
VIDEO_CONDITIONS = ("clean", "glasses_like")
MODELS = (
    "kaggle-islr-1st",
    "asl-citizen-stgcn",
    "openhands-wlasl-stgcn",
    "openhands-wlasl-slgcn",
    *VIDEO_MODELS,
)

HEADER = re.compile(r"^=== (\S+) \((.+)\) ===$")
RESULT = re.compile(r"^(\w+): n=(\d+) ext top-1 ([\d.]+) \| ours \([^)]*\) top-1 ([\d.]+)")
PROGRESS = re.compile(r"^\s+(\w+): (\d+)/(\d+)$")
COMPARISON = re.compile(r"^# \S+( \(WLASL-trained\))? vs ours$")
FAILED = re.compile(r"^FAILED baseline (\S+)")


@dataclass
class Run:
    started: datetime | None = None
    results: dict[str, tuple[int, float, float]] = field(default_factory=dict)  # n, ext, ours
    current: tuple[str, int, int] | None = None  # condition, clips done, clips total
    finished: bool = False
    failed: bool = False
    minutes: int | None = None


def _time(s: str) -> datetime | None:
    try:
        return datetime.strptime(" ".join(s.split()), "%a, %b %d, %Y %I:%M:%S %p")
    except ValueError:
        return None


def parse_log(text: str) -> dict[str, Run]:
    runs: dict[str, Run] = {}
    active: Run | None = None
    for line in text.splitlines():
        if m := HEADER.match(line):
            new = Run(started=_time(m[2]))
            if active and active.finished and active.started and new.started:
                active.minutes = round((new.started - active.started).total_seconds() / 60)
            runs[m[1]] = active = new
        elif m := FAILED.match(line):
            runs.setdefault(m[1], Run()).failed = True
            runs[m[1]].current = None
        elif active is None:
            continue
        elif m := RESULT.match(line):
            active.results[m[1]] = (int(m[2]), float(m[3]), float(m[4]))
            active.current = None
        elif m := PROGRESS.match(line):
            active.current = (m[1], int(m[2]), int(m[3]))
        elif COMPARISON.match(line):
            active.finished, active.current = True, None
    return runs


def conditions_for(model: str) -> tuple[str, ...]:
    return VIDEO_CONDITIONS if model in VIDEO_MODELS else CONDITIONS


def label(model: str) -> str:
    return f"{model} [WLASL-trained]" if "wlasl" in model else model


def status(run: Run | None) -> str:
    if run is None:
        return "waiting"
    if run.failed:
        return "FAILED"
    if run.finished:
        return f"done ({run.minutes} min)" if run.minutes is not None else "done"
    return "running"


def summary(runs: dict[str, Run]) -> str:
    done = sum(r.finished for r in runs.values())
    failed = sum(r.failed for r in runs.values())
    text = f"{done}/{len(MODELS)} models done" + (f", {failed} failed" if failed else "")
    for model, r in runs.items():
        if r.current and not (r.finished or r.failed):
            cond, n, total = r.current
            text += f"; now {label(model)}, {cond} {n}/{total}"
    return text


def text_table(runs: dict[str, Run]) -> str:
    lines = []
    for model in MODELS:
        run = runs.get(model)
        lines.append(f"{label(model)}: {status(run)}")
        for cond, (n, ext, ours) in (run.results if run else {}).items():
            lines.append(
                f"  {cond:<14} n={n:<5} ext {100 * ext:5.1f}  ours {100 * ours:5.1f}"
                f"  diff {100 * (ext - ours):+5.1f}"
            )
    return "\n".join(lines)


def draw(ax, runs: dict[str, Run]) -> None:
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    cmap = LinearSegmentedColormap.from_list("diff", ["#e8908a", "#f0efec", "#86b4ea"])
    norm = Normalize(-15, 15)
    ink, muted, empty, fill = "#1f1f1d", "#6f6e69", "#f6f5f2", "#c9c7c0"
    width, height = 0.95, 0.92
    ax.clear()
    for y, model in enumerate(MODELS):
        run = runs.get(model)
        expected = conditions_for(model)
        for x, cond in enumerate(CONDITIONS):
            result = run.results.get(cond) if run else None
            text, color = "", ink
            if result:
                _, ext, ours = result
                diff = 100 * (ext - ours)
                ax.add_patch(Rectangle((x, y), width, height, color=cmap(norm(diff)), lw=0))
                text = f"{100 * ext:.1f}\n{diff:+.1f}"
            elif run and run.current and run.current[0] == cond:
                _, n, total = run.current
                ax.add_patch(Rectangle((x, y), width, height, color=empty, lw=0))
                ax.add_patch(Rectangle((x, y), width * n / total, height, color=fill, lw=0))
                text = f"{n}/\n{total}"
            elif cond in expected:
                ax.add_patch(Rectangle((x, y), width, height, color=empty, lw=0))
            else:
                text, color = "not run", muted
            ax.text(
                x + width / 2,
                y + height / 2,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
        ax.text(
            len(CONDITIONS) + 0.1, y + height / 2, status(run), va="center", fontsize=9, color=ink
        )
    ax.set_xlim(0, len(CONDITIONS))
    ax.set_ylim(len(MODELS), 0)
    ax.set_xticks(
        [i + width / 2 for i in range(len(CONDITIONS))], CONDITIONS, fontsize=8, rotation=30
    )
    ax.set_yticks(
        [i + height / 2 for i in range(len(MODELS))], [label(m) for m in MODELS], fontsize=9
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(summary(runs), fontsize=11, loc="left")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--log", type=Path, default=artifacts_root() / "baselines.log")
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--once", action="store_true", help="print a text table and exit")
    p.add_argument("--save", type=Path, help="write one PNG of the grid and exit")
    a = p.parse_args(argv)

    def read() -> dict[str, Run]:
        return parse_log(a.log.read_text(encoding="utf-8", errors="replace"))

    if a.once:
        runs = read()
        print(summary(runs))
        print(text_table(runs))
        return

    import matplotlib

    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(15, 5.2))
    fig.canvas.manager.set_window_title("GlassSign external baselines")
    fig.subplots_adjust(left=0.2, right=0.92, top=0.9, bottom=0.2)
    fig.text(
        0.2,
        0.03,
        "Each cell: external model top-1 %, then external minus ours (transformer-hpl-v1) in "
        "points, same clips and shared signs.\nBlue: external ahead. Red: ours ahead. Differences "
        "within about 2 points are noise; CIs are in each comparison.md.",
        fontsize=9,
        color="#6f6e69",
    )
    if a.save:
        draw(ax, read())
        fig.savefig(a.save, dpi=110)
        return
    plt.ion()
    while plt.fignum_exists(fig.number):
        draw(ax, read())
        fig.canvas.draw_idle()
        plt.pause(a.interval)


if __name__ == "__main__":
    main()
