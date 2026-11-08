"""Live E2 progress: per-condition clips done / expected and hand-detection vs clean, with an ETA.

    uv run python -m asl_ml.progress                  # conditions of configs/degradations.yaml
    uv run python -m asl_ml.progress --conditions crf36 glasses_like --interval 10 [--once]

Expected clips = the test-split clips in the vocab that have a video (the same selection
asl_ml.degrade makes). For each condition: a progress bar, and the mean fraction of frames with
a detected hand over its finished clips next to clean's mean on the same clips. Each .npz is read
once and cached; partial *.tmp.npz files are skipped. --once prints a text table and exits.
Local only: shows aggregate numbers, never frames or landmarks.
"""

import argparse
import time
from pathlib import Path

import yaml

from asl_ml.data import data_root, gloss_to_label, load_vocab, read_split
from asl_ml.landmarks import load_npz
from asl_ml.preprocess import CONFIGS_DIR

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def expected_stems(
    vocab: Path, splits_dir: Path, splits: list[str], videos_dir: Path | None
) -> set[str]:
    g2l = gloss_to_label(load_vocab(vocab))
    stems = {c.stem for s in splits for c in read_split(splits_dir / f"{s}.csv") if c.gloss in g2l}
    if videos_dir is not None and videos_dir.is_dir():
        stems &= {p.stem for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS}
    return stems


class Progress:
    def __init__(self, lm_root: Path, conditions: list[str], expected: set[str]):
        self.lm_root, self.conditions, self.expected = lm_root, conditions, expected
        self._ratio: dict[Path, float] = {}  # per-file cache: hand-frame ratio
        self.history: list[tuple[float, int]] = []  # (time, total clips done)

    def _hand_ratio(self, path: Path) -> float | None:
        if path not in self._ratio:
            try:
                self._ratio[path] = float(load_npz(path)[0].hands_detected().mean())
            except Exception:  # being written / unreadable: try again next refresh
                return None
        return self._ratio[path]

    def _done(self, cond: str) -> list[Path]:
        d = self.lm_root / cond
        if not d.is_dir():
            return []
        return [
            p
            for p in d.glob("*.npz")
            if not p.name.endswith(".tmp.npz") and p.stem in self.expected
        ]

    def refresh(self, now: float | None = None) -> list[dict]:
        rows = []
        for cond in self.conditions:
            done = self._done(cond)
            pairs = []
            for p in done:
                r = self._hand_ratio(p)
                clean = self.lm_root / "clean" / p.name
                rc = self._hand_ratio(clean) if clean.is_file() else None
                if r is not None:
                    pairs.append((r, rc))
            with_clean = [(r, rc) for r, rc in pairs if rc is not None]
            rows.append(
                {
                    "condition": cond,
                    "done": len(done),
                    "expected": len(self.expected),
                    "hands": sum(r for r, _ in pairs) / len(pairs) if pairs else None,
                    "clean_hands": (
                        sum(rc for _, rc in with_clean) / len(with_clean) if with_clean else None
                    ),
                }
            )
        self.history.append((time.time() if now is None else now, sum(r["done"] for r in rows)))
        return rows

    def eta_s(self) -> float | None:
        """Seconds left at the rate observed since the viewer started."""
        if len(self.history) < 2:
            return None
        (t0, d0), (t1, d1) = self.history[0], self.history[-1]
        if d1 <= d0 or t1 <= t0:
            return None
        remaining = len(self.conditions) * len(self.expected) - d1
        return max(remaining, 0) / ((d1 - d0) / (t1 - t0))


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _fmt_eta(s: float | None) -> str:
    if s is None:
        return "ETA: measuring"
    h, m = divmod(int(s) // 60, 60)
    return f"ETA {h}h{m:02d}m"


def summary(prog: Progress, rows: list[dict]) -> str:
    total = sum(r["expected"] for r in rows)
    done = sum(r["done"] for r in rows)
    pct = 100 * done / total if total else 0
    return f"{done}/{total} clips ({pct:.1f}%), {_fmt_eta(prog.eta_s())}"


def text_table(rows: list[dict]) -> str:
    lines = [f"{'condition':<16}{'done':>14}  hands (clean)"]
    for r in rows:
        lines.append(
            f"{r['condition']:<16}{r['done']:>6}/{r['expected']:<7}  "
            f"{_fmt(r['hands'])} ({_fmt(r['clean_hands'])})"
        )
    return "\n".join(lines)


def main(argv=None) -> None:
    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIGS_DIR / "degradations.yaml")
    p.add_argument("--conditions", nargs="*", default=None, help="default: all in --config")
    p.add_argument("--vocab", type=Path, default=CONFIGS_DIR / "vocab_250.json")
    p.add_argument("--splits-dir", type=Path, default=root / "asl_citizen/splits")
    p.add_argument("--split", nargs="*", default=["test"])
    p.add_argument("--videos", type=Path, default=root / "asl_citizen/videos")
    p.add_argument("--lm-root", type=Path, default=root / "landmarks/asl_citizen")
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--once", action="store_true", help="print a text table and exit")
    a = p.parse_args(argv)

    conditions = a.conditions or list(
        yaml.safe_load(a.config.read_text(encoding="utf-8"))["conditions"]
    )
    prog = Progress(a.lm_root, conditions, expected_stems(a.vocab, a.splits_dir, a.split, a.videos))
    if a.once:
        rows = prog.refresh()
        print(summary(prog, rows))
        print(text_table(rows))
        return

    import matplotlib.pyplot as plt

    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(conditions) + 1.5))
    fig.canvas.manager.set_window_title("GlassSign E2 progress")
    while plt.fignum_exists(fig.number):
        rows = prog.refresh()
        ax.clear()
        y = list(range(len(rows)))[::-1]
        frac = [r["done"] / r["expected"] if r["expected"] else 0 for r in rows]
        ax.barh(y, [1] * len(rows), color="#e6e6e6")
        ax.barh(y, frac, color="#3b7dd8")
        for yi, r in zip(y, rows, strict=True):
            ax.text(
                1.01,
                yi,
                f"{r['done']}/{r['expected']}   hands {_fmt(r['hands'])} "
                f"(clean {_fmt(r['clean_hands'])})",
                va="center",
                fontsize=9,
            )
        ax.set_yticks(y, [r["condition"] for r in rows])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
        ax.set_title(summary(prog, rows))
        fig.subplots_adjust(left=0.15, right=0.62)
        fig.canvas.draw_idle()
        plt.pause(a.interval)


if __name__ == "__main__":
    main()
