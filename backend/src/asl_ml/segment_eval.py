"""Offline evaluation of FR12 segmentation (asl_ml.segment) + the isolated classifier.

    uv run python -m asl_ml.segment_eval --model-dir artifacts/models/<id> [--tune [--write-config]]

Continuous sequences are built by joining 2-4 ASL Citizen clips of the same signer (seeded),
from the clean landmark cache, with a continuous clock (the next clip starts one frame interval
after the previous one ends; no artificial gap). ASL Citizen clips start and end with the hands
out of view, so the joins keep each clip's own rest periods; the script reports how long they are.
correct_aspect (ref 4:3, as ASL_ASPECT_REF) is applied per clip using <artifacts>/eval/
frame_sizes.csv when it lists the clip (written by asl_ml.aspect_eval); unlisted clips are taken
as 640x480 (a no-op). As in the server, segments with hands in < MIN_HANDS_RATIO of frames are
not emitted.

Ground truth per clip: its hand span (first to last frame with a hand detected), since the clip's
rest frames with no hand in view are not part of the sign. A predicted segment matches a
ground-truth sign when their time IoU >= 0.5, one-to-one (greedy by IoU). Reported per split:
segment precision / recall / F1; boundary error (median |start delta| and |end delta| in ms over
matched pairs, padding included); sequence gloss error rate (SER = edit distance between the
predicted and true gloss sequences / number of true signs, top-1 gloss of every emitted segment,
low-confidence ones included) for the segmenter + classifier, against two oracle segmentations
with the same classifier: the full clip (what the model was trained and evaluated on) and the hand
span. 95% bootstrap CIs resample sequences.

--tune grid-searches the segmenter parameters on the VAL split only (objective: lowest val SER,
then highest F1) and prints the best; --write-config stores them in configs/segmenter.yaml;
--tune-only stops there, so tuning never computes test results.
Then val and test are evaluated with configs/segmenter.yaml. Writes
<artifacts>/eval/<model_id>/segment.md (+ segment_grid.csv with --tune).
"""

import argparse
import csv
import itertools
import json
import time
from dataclasses import asdict, dataclass, replace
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
from asl_ml.landmarks import Landmarks, load_npz
from asl_ml.preprocess import correct_aspect, model_input, parse_aspect
from asl_ml.segment import DEFAULT_CONFIG, SegmenterConfig, crop, segment
from asl_ml.train import pick_device
from asl_server.inference import MIN_HANDS_RATIO

N_BOOT = 1000
IOU_MATCH = 0.5

# Grid for --tune (val only). Unlisted parameters keep their SegmenterConfig defaults.
# A first, coarser grid (motion_threshold 0.15/0.3/0.6, end_still_ms 300/600/1000/1600,
# lost_tolerance_ms 200/400, min_segment_ms 200/400/600, pre_pad_ms 100/300/500) put the val
# optimum on its edges (0.15, 400, 200, 500), so it was widened there.
GRID = {
    "motion_threshold": [0.075, 0.15, 0.3],
    "end_still_ms": [600, 1000],
    "lost_tolerance_ms": [400, 600, 800],
    "min_segment_ms": [100, 200, 400],
    "pre_pad_ms": [300, 500, 700, 1000],
}


@dataclass
class Sign:
    label: int
    clip: tuple[int, int]  # frame range (inclusive) in the sequence
    clip_ms: tuple[int, int]
    hands_ms: tuple[int, int]  # ground truth: first..last frame with a hand
    hands: tuple[int, int]


@dataclass
class Sequence:
    signer: str
    lm: Landmarks
    signs: list[Sign]


def _concat(parts: list[Landmarks]) -> Landmarks:
    return Landmarks(
        xyz=np.concatenate([p.xyz for p in parts]),
        pose_visibility=np.concatenate([p.pose_visibility for p in parts]),
        t_ms=np.concatenate([p.t_ms for p in parts]),
    )


def load_sizes(path: Path) -> dict[str, tuple[int, int]]:
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {
            Path(r["video"]).stem: (int(r["width"]), int(r["height"])) for r in csv.DictReader(f)
        }


def build_sequences(items, sizes, aspect_ref: float, seed: int) -> list[Sequence]:
    """Group each signer's clips (shuffled, seeded) into sequences of 2-4 clips."""
    rng = np.random.default_rng(seed)
    by_signer: dict[str, list] = {}
    for it in items:
        by_signer.setdefault(it.signer, []).append(it)
    seqs = []
    for signer in sorted(by_signer):
        clips = by_signer[signer]
        order = rng.permutation(len(clips))
        i = 0
        while len(clips) - i >= 2:
            n = int(rng.integers(2, 5))
            if len(clips) - i - n == 1:  # don't strand a single clip
                n = n + 1 if n < 4 else n - 1
            group = [clips[j] for j in order[i : i + n]]
            i += n
            parts, signs, t_next, f_next = [], [], 0, 0
            for it in group:
                lm, fps = load_npz(it.path)
                w, h = sizes.get(it.path.stem, (640, 480))
                lm = correct_aspect(lm, w, h, aspect_ref)
                t = lm.t_ms - lm.t_ms[0] + t_next
                lm = Landmarks(lm.xyz, lm.pose_visibility, t.astype(np.int64))
                hd = np.nonzero(lm.hands_detected())[0]
                ha, hb = (int(hd[0]), int(hd[-1])) if len(hd) else (0, len(lm) - 1)
                signs.append(
                    Sign(
                        label=it.label,
                        clip=(f_next, f_next + len(lm) - 1),
                        clip_ms=(int(t[0]), int(t[-1])),
                        hands_ms=(int(t[ha]), int(t[hb])),
                        hands=(f_next + ha, f_next + hb),
                    )
                )
                parts.append(lm)
                t_next = int(t[-1]) + round(1000 / fps)
                f_next += len(lm)
            seqs.append(Sequence(signer, _concat(parts), signs))
    return seqs


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match(pred: list[tuple[int, int]], gt: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """One-to-one (pred index, gt index) pairs with IoU >= IOU_MATCH, greedy by IoU."""
    cands = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True
    )
    used_p, used_g, pairs = set(), set(), []
    for v, i, j in cands:
        if v < IOU_MATCH:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return pairs


def edit_distance(a: list[int], b: list[int]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


class Classifier:
    """TorchScript model with the server's preprocessing; caches results per (seq, a, b)."""

    def __init__(self, model_dir: Path, device):
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.tau = float(self.cfg["confidence_threshold"])
        self.device = device
        self.model = torch.jit.load(str(model_dir / "model.pt"), map_location=device).eval()
        self.cache: dict[tuple[int, int, int], tuple[int, float]] = {}

    def classify(self, seqs: list[Sequence], spans: list[tuple[int, int, int]], batch=128):
        todo = [s for s in dict.fromkeys(spans) if s not in self.cache]
        for k in range(0, len(todo), batch):
            chunk = todo[k : k + batch]
            x = np.stack([model_input(crop(seqs[q].lm, a, b), self.cfg) for q, a, b in chunk])
            with torch.no_grad():
                p = torch.softmax(self.model(torch.from_numpy(x).to(self.device)).float(), 1)
            top, idx = p.max(1)
            for s, i, v in zip(chunk, idx.tolist(), top.tolist(), strict=True):
                self.cache[s] = (i, v)
        return [self.cache[s] for s in spans]


def evaluate(seqs: list[Sequence], clf: Classifier, cfg: SegmenterConfig | None, oracle=None):
    """Per-sequence counts. cfg = segmenter config, or oracle = "clip" | "hands"."""
    per_seq = []
    all_spans = []
    for q, s in enumerate(seqs):
        if oracle is not None:
            frames = [sg.clip if oracle == "clip" else sg.hands for sg in s.signs]
        else:
            frames = []
            hands = s.lm.hands_detected()
            for sp in segment(s.lm, cfg):
                if hands[sp.start : sp.end + 1].mean() >= MIN_HANDS_RATIO:
                    frames.append((sp.start, sp.end))
        per_seq.append(frames)
        all_spans += [(q, a, b) for a, b in frames]
    results = clf.classify(seqs, all_spans)
    out, k = [], 0
    for q, s in enumerate(seqs):
        frames = per_seq[q]
        res = results[k : k + len(frames)]
        k += len(frames)
        t = s.lm.t_ms
        pred_ms = [(int(t[a]), int(t[b])) for a, b in frames]
        gt_ms = [sg.hands_ms for sg in s.signs]
        ref = [sg.label for sg in s.signs]
        # Oracle spans are the signs themselves (matched top-1 = plain top-1).
        pairs = match(pred_ms, gt_ms) if oracle is None else [(i, i) for i in range(len(ref))]
        hyp = [r[0] for r in res]
        out.append(
            {
                "n_pred": len(frames),
                "n_gt": len(ref),
                "tp": len(pairs),
                "edits": edit_distance(hyp, ref),
                "start_err": [abs(pred_ms[i][0] - gt_ms[j][0]) for i, j in pairs],
                "end_err": [abs(pred_ms[i][1] - gt_ms[j][1]) for i, j in pairs],
                "matched_correct": sum(hyp[i] == ref[j] for i, j in pairs),
                "low_conf": sum(r[1] < clf.tau for r in res),
            }
        )
    return out


def summarize(rows: list[dict], seed: int = 0) -> dict:
    a = {k: np.array([r[k] for r in rows], float) for k in ("n_pred", "n_gt", "tp", "edits")}

    def stats(idx):
        tp, npred, ngt = a["tp"][idx].sum(), a["n_pred"][idx].sum(), a["n_gt"][idx].sum()
        p = tp / npred if npred else float("nan")
        r = tp / ngt if ngt else float("nan")
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        return p, r, f1, a["edits"][idx].sum() / ngt

    n = len(rows)
    point = stats(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = np.array([stats(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    se = [e for r in rows for e in r["start_err"]]
    ee = [e for r in rows for e in r["end_err"]]
    tp = a["tp"].sum()
    return {
        "sequences": n,
        "signs": int(a["n_gt"].sum()),
        "segments": int(a["n_pred"].sum()),
        "precision": point[0],
        "recall": point[1],
        "f1": point[2],
        "f1_ci": (lo[2], hi[2]),
        "ser": point[3],
        "ser_ci": (lo[3], hi[3]),
        "start_err": float(np.median(se)) if se else float("nan"),
        "end_err": float(np.median(ee)) if ee else float("nan"),
        "matched_top1": sum(r["matched_correct"] for r in rows) / tp if tp else float("nan"),
        "low_conf": sum(r["low_conf"] for r in rows) / max(1, a["n_pred"].sum()),
    }


def rest_stats(seqs: list[Sequence]) -> dict:
    lead, tail, span, none_start, none_end = [], [], [], [], []
    for s in seqs:
        t, hands = s.lm.t_ms, s.lm.hands_detected()
        for sg in s.signs:
            lead.append(sg.hands_ms[0] - sg.clip_ms[0])
            tail.append(sg.clip_ms[1] - sg.hands_ms[1])
            span.append(sg.hands_ms[1] - sg.hands_ms[0])
            a, b = sg.clip
            first = (t[a : b + 1] - t[a]) < 200
            last = (t[b] - t[a : b + 1]) < 200
            none_start.append(not hands[a : b + 1][first].any())
            none_end.append(not hands[a : b + 1][last].any())
    q = lambda v: np.percentile(v, [25, 50, 75])  # noqa: E731
    return {
        "lead": q(lead),
        "tail": q(tail),
        "span": q(span),
        "none_start": float(np.mean(none_start)),
        "none_end": float(np.mean(none_end)),
        "n": len(lead),
    }


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}"


def _ms(x: float) -> str:
    return "n/a" if x != x else f"{x:.0f}"


def table(results: list[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Segmentation | Sequences | Signs | Segments | Precision | Recall | F1 (95% CI) "
        "| Start err ms | End err ms | SER % (95% CI) | Matched top-1 % | Low-conf. % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results:
        oracle = name.startswith("oracle")
        seg = "-" if oracle else None
        f1 = f"{_pct(r['f1'])} ({_pct(r['f1_ci'][0])}-{_pct(r['f1_ci'][1])})"
        lines.append(
            f"| {name} | {r['sequences']} | {r['signs']} | {r['segments']} | "
            f"{seg or _pct(r['precision'])} | {seg or _pct(r['recall'])} | {seg or f1} | "
            f"{seg or _ms(r['start_err'])} | {seg or _ms(r['end_err'])} | "
            f"{_pct(r['ser'])} ({_pct(r['ser_ci'][0])}-{_pct(r['ser_ci'][1])}) | "
            f"{_pct(r['matched_top1'])} | {_pct(r['low_conf'])} |"
        )
    return lines


def tune(seqs, clf, base: SegmenterConfig, grid_csv: Path) -> SegmenterConfig:
    keys = list(GRID)
    rows = []
    t0 = time.time()
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        params["post_pad_ms"] = params["pre_pad_ms"]
        cfg = replace(base, **params)
        s = summarize(evaluate(seqs, clf, cfg))
        rows.append((s["ser"], -s["f1"], asdict(cfg), s))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(grid_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        names = list(asdict(base))
        w.writerow([*names, "val_ser", "val_f1", "val_precision", "val_recall"])
        for _, _, c, s in rows:
            w.writerow([*(c[k] for k in names), s["ser"], s["f1"], s["precision"], s["recall"]])
    print(f"grid: {len(rows)} configs in {time.time() - t0:.0f} s -> {grid_csv}")
    best = rows[0]
    print(f"best on val: SER {best[3]['ser']:.4f}, F1 {best[3]['f1']:.4f}: {best[2]}")
    return SegmenterConfig(**best[2])


def write_config(cfg: SegmenterConfig, path: Path, note: str) -> None:
    lines = [
        "# Rule-based segmenter (asl_ml.segment) for FR12 stream sessions (durations in ms),",
        "# motion_threshold in shoulder widths per second (smoothed hand speed).",
        "# Values written by `python -m asl_ml.segment_eval --tune --write-config`:",
        f"# {note}",
        "# Starting points (Hand Wave, ~30 fps): stillness 18 frames (600 ms), hands-lost",
        "# tolerance 9 frames (300 ms), min segment 18 frames (600 ms), hold 1600 ms.",
    ]
    lines += [f"{k}: {v:g}" for k, v in asdict(cfg).items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="segmenter YAML")
    p.add_argument("--tune", action="store_true", help="grid-search on the val split")
    p.add_argument("--write-config", action="store_true", help="with --tune: write --config")
    p.add_argument("--tune-only", action="store_true", help="with --tune: stop before test")
    p.add_argument("--landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--aspect-ref", default="4:3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="use only N clips per split (smoke)")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    root, arts = data_root(a.data_root), artifacts_root(a.artifacts_root)
    clf = Classifier(a.model_dir, pick_device(a.device))
    model_id = clf.cfg["model_id"]
    g2l = gloss_to_label(load_vocab(a.model_dir / "vocab.json"))
    sizes = load_sizes(arts / "eval" / "frame_sizes.csv")
    aspect = parse_aspect(a.aspect_ref)
    out = arts / "eval" / model_id
    out.mkdir(parents=True, exist_ok=True)

    def sequences(split: str) -> tuple[list[Sequence], int]:
        items, missing = build_items(
            read_split(root / f"asl_citizen/splits/{split}.csv"), root / a.landmarks, g2l
        )
        return build_sequences(items[: a.limit], sizes, aspect, a.seed), missing

    val, val_missing = sequences("val")
    tune_note = None
    if a.tune:
        best = tune(val, clf, SegmenterConfig.load(a.config), out / "segment_grid.csv")
        n_grid = int(np.prod([len(v) for v in GRID.values()]))
        tune_note = (
            f"grid search ({n_grid} configs, post_pad_ms = pre_pad_ms) on the VAL split only "
            f"({len(val)} sequences, seed {a.seed}), model {model_id}: lowest val SER, then F1."
        )
        if a.write_config:
            write_config(best, a.config, tune_note)
            print(f"wrote {a.config}")
        if a.tune_only:
            return
    cfg = SegmenterConfig.load(a.config)
    test, test_missing = sequences("test")

    lines = [
        f"# Segmentation (FR12): {model_id}",
        "",
        f"Generated by `python -m asl_ml.segment_eval` (seed {a.seed}). Sequences join 2-4 clean "
        "ASL Citizen clips of one signer with a continuous clock and no inserted gap. Ground "
        "truth per sign = the clip's hand span (first to last frame with a hand); a segment "
        f"matches when time IoU >= {IOU_MATCH} (one-to-one, greedy). SER = edit distance of the "
        "top-1 gloss sequence / true signs. Errors = median |delta| over matched pairs. CIs: "
        f"{N_BOOT} sequence-level bootstrap resamples. tau = {clf.tau:.4f} (config.json) only "
        f"sets the low-confidence column. Aspect correction ref {a.aspect_ref}.",
        "",
        "Segmenter parameters (configs/segmenter.yaml): "
        + ", ".join(f"{k} {v:g}" for k, v in asdict(cfg).items())
        + ".",
    ]
    if tune_note:
        lines += ["", f"Tuned in this run: {tune_note}"]
    for split, seqs, missing in (("val", val, val_missing), ("test", test, test_missing)):
        rs = rest_stats(seqs)
        results = [
            ("segmenter", summarize(evaluate(seqs, clf, cfg))),
            ("oracle: full clip", summarize(evaluate(seqs, clf, None, "clip"))),
            ("oracle: hand span", summarize(evaluate(seqs, clf, None, "hands"))),
        ]
        lines += [
            "",
            f"## {split} split" + (" (unseen test signers)" if split == "test" else ""),
            "",
            *table(results),
            "",
            f"Clips at rest ({rs['n']} clips): no hand in the first 200 ms in "
            f"{_pct(rs['none_start'])}% and in the last 200 ms in {_pct(rs['none_end'])}%. "
            "Quartiles (ms): no-hand lead "
            + "/".join(_ms(v) for v in rs["lead"])
            + ", no-hand tail "
            + "/".join(_ms(v) for v in rs["tail"])
            + ", hand span "
            + "/".join(_ms(v) for v in rs["span"])
            + "."
            + (f" Clips without landmarks skipped: {missing}." if missing else ""),
        ]
    md = "\n".join(lines) + "\n"
    (out / "segment.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
