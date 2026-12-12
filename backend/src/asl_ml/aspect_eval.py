"""How much does frame shape cost the model, and does correct_aspect recover it?

    uv run python -m asl_ml.aspect_eval --model-dir artifacts/models/<id> [--ref 4:3]

On the ASL Citizen test split (unseen signers), clean landmarks:
  A. top-1/top-5 per source frame size, as served today (no correction);
  B. the same clips with correct_aspect(ref) applied per clip (ASL_ASPECT_REF);
  C. ref-shaped clips re-distorted as if filmed on a --portrait frame (default 360x640, the
     glasses' stream), i.e. the geometry error the glasses add, isolated from everything else;
  D. (optional, --portrait-window [DIR], default landmarks/asl_citizen/glasses_like) the narrow
     width of a portrait frame: a --window-aspect (9:16) window, full frame height, is cut from
     each clip, centred on the clip-mean shoulder midpoint +/- --window-offset of its width (seeded
     per clip by crc32 of the clip stem). A hand is dropped (NaN) in a frame when more than
     --hand-out of its points fall outside; pose and face are kept (MediaPipe pose extrapolates).
     Geometry is left as is, i.e. what the server sees after correct_aspect (ASL_ASPECT_REF=4:3).
     Landmark-level approximation, not real glasses footage.
Deltas are paired over the same clips, with 95% bootstrap CIs. Frame sizes come from the first
decoded frame of each video (as landmark extraction saw it) and are cached in
<artifacts>/eval/frame_sizes.csv. Writes <artifacts>/eval/<model_id>/aspect.md.
"""

import argparse
import csv
import json
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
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
from asl_ml.evaluate import bootstrap_ci, topk_correct
from asl_ml.landmarks import PARTS, Landmarks, load_npz
from asl_ml.preprocess import correct_aspect, model_input, parse_aspect
from asl_ml.train import pick_device


def frame_sizes(videos: list[Path], cache: Path) -> dict[str, tuple[int, int]]:
    sizes: dict[str, tuple[int, int]] = {}
    if cache.is_file():
        with open(cache, newline="", encoding="utf-8") as f:
            sizes = {r["video"]: (int(r["width"]), int(r["height"])) for r in csv.DictReader(f)}
    todo = [v for v in videos if v.name not in sizes and v.is_file()]

    def first_frame(v: Path):
        cap = cv2.VideoCapture(str(v))
        ok, frame = cap.read()
        cap.release()
        return v.name, (frame.shape[1], frame.shape[0]) if ok else None

    if todo:
        with ThreadPoolExecutor(12) as ex:
            for name, wh in ex.map(first_frame, todo):
                if wh:
                    sizes[name] = wh
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video", "width", "height"])
            w.writerows([k, *v] for k, v in sorted(sizes.items()))
    return sizes


def squash_y(lm: Landmarks, k: float) -> Landmarks:
    xyz = lm.xyz.copy()
    xyz[..., 1] *= k
    return Landmarks(xyz=xyz, pose_visibility=lm.pose_visibility, t_ms=lm.t_ms)


HANDS = ("left_hand", "right_hand")


def portrait_window(
    lm: Landmarks,
    src_aspect: float,
    out_aspect: float,
    hand_out: float,
    offset: float,
    rng: np.random.Generator,
) -> Landmarks:
    """Keep only what a full-height out_aspect window of a src_aspect frame would see (Part D).

    The window is centred on the clip-mean shoulder midpoint (0.5 without pose), shifted by up to
    +/- offset of its width. A present hand is set to NaN in a frame when more than hand_out of its
    points fall outside the window. Pose and face are kept; coordinates are not rescaled.
    """
    xyz = lm.xyz.copy()
    w = out_aspect / src_aspect  # window width as a fraction of the source frame width
    pose = PARTS["pose"][0]
    mid = (xyz[:, pose + 11, 0] + xyz[:, pose + 12, 0]) / 2
    cx = float(np.nanmean(mid)) if np.isfinite(mid).any() else 0.5
    cx += rng.uniform(-offset, offset) * w
    lo, hi = cx - w / 2, cx + w / 2
    for part in HANDS:
        s, n = PARTS[part]
        x = xyz[:, s : s + n, 0]
        present = np.isfinite(x).all(axis=1)
        with np.errstate(invalid="ignore"):
            outside = ((x < lo) | (x > hi)).mean(axis=1)
        xyz[present & (outside > hand_out), s : s + n] = np.nan
    return Landmarks(xyz=xyz, pose_visibility=lm.pose_visibility, t_ms=lm.t_ms)


def hand_frame_ratio(lms: list[Landmarks]) -> float:
    """Fraction of all frames (over all clips) with at least one hand detected."""
    have = total = 0
    for lm in lms:
        any_hand = np.zeros(len(lm.xyz), bool)
        for part in HANDS:
            any_hand |= np.isfinite(lm.xyz[:, PARTS[part][0], 0])
        have += int(any_hand.sum())
        total += len(any_hand)
    return have / max(total, 1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--ref", default="4:3", help="training frame shape (ASL_ASPECT_REF)")
    p.add_argument("--portrait", default="360x640", help="frame to simulate in C (WxH)")
    p.add_argument("--landmarks", default="landmarks/asl_citizen/clean")
    p.add_argument("--split", default="asl_citizen/splits/test.csv")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--portrait-window",
        nargs="?",
        const="landmarks/asl_citizen/glasses_like",
        default=None,
        metavar="LANDMARKS_DIR",
        help="also run Part D on these landmarks (default dir: landmarks/asl_citizen/glasses_like)",
    )
    p.add_argument("--window-aspect", default="9:16", help="portrait window shape in D (W:H)")
    p.add_argument(
        "--hand-out", type=float, default=0.5, help="D: drop a hand above this fraction outside"
    )
    p.add_argument(
        "--window-offset", type=float, default=0.05, help="D: max window shift, fraction of width"
    )
    a = p.parse_args(argv)

    root, arts = data_root(a.data_root), artifacts_root(a.artifacts_root)
    ref = parse_aspect(a.ref)
    pw, ph = (int(v) for v in a.portrait.split("x"))
    cfg = json.loads((a.model_dir / "config.json").read_text(encoding="utf-8"))
    g2l = gloss_to_label(load_vocab(a.model_dir / "vocab.json"))
    clips = read_split(root / a.split)
    items, missing = build_items(clips, root / a.landmarks, g2l)
    video_of = {c.stem: c.video for c in clips}
    sizes = frame_sizes(
        [root / "asl_citizen" / "videos" / video_of[it.path.stem] for it in items],
        arts / "eval" / "frame_sizes.csv",
    )
    device = pick_device(a.device)
    model = torch.jit.load(str(a.model_dir / "model.pt"), map_location=device).eval()

    def probs(lms: list[Landmarks]) -> np.ndarray:
        out = []
        for i in range(0, len(lms), 64):
            x = np.stack([model_input(lm, cfg) for lm in lms[i : i + 64]])
            with torch.no_grad():
                out.append(torch.softmax(model(torch.from_numpy(x).to(device)).float(), 1))
        return torch.cat(out).cpu().numpy()

    keep = [it for it in items if video_of[it.path.stem] in sizes]
    wh = [sizes[video_of[it.path.stem]] for it in keep]
    y = np.array([it.label for it in keep])
    raw = [load_npz(it.path)[0] for it in keep]
    is_ref = np.array([abs(w / h - ref) < 1e-6 for w, h in wh])
    k_portrait = ph / pw / (1 / ref)  # y scale a ref-geometry clip gets when filmed pw x ph
    variants = {
        "raw": raw,
        "corrected": [correct_aspect(lm, w, h, ref) for lm, (w, h) in zip(raw, wh, strict=True)],
        "portrait": [squash_y(lm, 1 / k_portrait) for lm in raw],
    }
    c = {}
    for name, lms in variants.items():
        pr = probs(lms)
        c[name] = {k: topk_correct(pr, y, k) for k in (1, 5)}

    def pct(v):
        return f"{100 * v:.1f}"

    def acc(mask, var):
        cells = []
        for k in (1, 5):
            v = c[var][k][mask]
            lo, hi = bootstrap_ci(v)
            cells.append(f"{pct(v.mean())} [{pct(lo)}, {pct(hi)}]")
        return cells

    def delta(mask, a_, b_):
        cells = []
        for k in (1, 5):
            d = c[b_][k][mask].astype(float) - c[a_][k][mask].astype(float)
            lo, hi = bootstrap_ci(d)
            cells.append(f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        return cells

    signers = np.array([it.signer for it in keep])
    lines = [
        f"# Frame-shape check: {cfg['model_id']}",
        "",
        f"ASL Citizen {a.split} ({a.landmarks}), n = {len(y)} clips, {missing} without landmarks. "
        f"Reference shape {a.ref}. Top-k accuracy (%) with 95% bootstrap CIs; deltas in "
        "percentage points, paired over the same clips. "
        "Generated by `python -m asl_ml.aspect_eval`.",
        "",
        "## A/B. By source frame size, as served (raw) and with correct_aspect",
        "",
        "| Frame | Clips | Signers | y scale | Raw top-1 | Raw top-5 | Corrected top-1 | "
        "Corrected top-5 | Δ top-1 | Δ top-5 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (w, h), n in sorted(Counter(wh).items(), key=lambda t: -t[1]):
        m = np.array([s == (w, h) for s in wh])
        k = ref * h / w
        lines.append(
            f"| {w}x{h} | {n} | {len(set(signers[m]))} | {k:.3f} | "
            + " | ".join(acc(m, "raw") + acc(m, "corrected") + delta(m, "raw", "corrected"))
            + " |"
        )
    by_signer: dict[str, set] = {}
    for s, size in zip(signers, wh, strict=True):
        by_signer.setdefault(s, set()).add(size)
    mixed = sum(len(v) > 1 for v in by_signer.values())
    m = is_ref
    lines += [
        "",
        f"## C. {a.ref} clips re-distorted to {a.portrait} geometry (y × {1 / k_portrait:.3f})",
        "",
        "| Clips | Raw top-1 | Raw top-5 | Portrait top-1 | Portrait top-5 | Δ top-1 | Δ top-5 |",
        "|---|---|---|---|---|---|---|",
        f"| {int(m.sum())} | "
        + " | ".join(acc(m, "raw") + acc(m, "portrait") + delta(m, "raw", "portrait"))
        + " |",
        "",
        f"{mixed} of {len(by_signer)} signers have clips of more than one frame size"
        + (", so the rows of A compare different people" if mixed == 0 else "")
        + "; B and C are paired on the same clips.",
    ]
    if a.portrait_window:
        lines += portrait_part(a, root, clips, video_of, sizes, g2l, probs, acc, delta, c)
    out = arts / "eval" / cfg["model_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "aspect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def portrait_part(a, root, clips, video_of, sizes, g2l, probs, acc, delta, c) -> list[str]:
    """Part D: run the model on a landmarks dir before and after the portrait window."""
    out_aspect = parse_aspect(a.window_aspect)
    items, missing = build_items(clips, root / a.portrait_window, g2l)
    items = [it for it in items if video_of[it.path.stem] in sizes]
    y = np.array([it.label for it in items])
    base = [load_npz(it.path)[0] for it in items]
    cut = []
    for it, lm in zip(items, base, strict=True):
        w, h = sizes[video_of[it.path.stem]]
        rng = np.random.default_rng(zlib.crc32(it.path.stem.encode()))
        cut.append(portrait_window(lm, w / h, out_aspect, a.hand_out, a.window_offset, rng))
    for name, lms in (("window_base", base), ("window", cut)):
        pr = probs(lms)
        c[name] = {k: topk_correct(pr, y, k) for k in (1, 5)}
    m = np.ones(len(y), bool)
    return [
        "",
        f"## D. {a.window_aspect} portrait window on {a.portrait_window} "
        f"(hand dropped if > {a.hand_out:.0%} of its points are outside, "
        f"offset ±{a.window_offset:.0%} of the window width)",
        "",
        "| Clips | Frames with a hand (before → after) | Base top-1 | Base top-5 | "
        "Window top-1 | Window top-5 | Δ top-1 | Δ top-5 |",
        "|---|---|---|---|---|---|---|---|",
        f"| {len(y)} | {100 * hand_frame_ratio(base):.1f}% → {100 * hand_frame_ratio(cut):.1f}% | "
        + " | ".join(acc(m, "window_base") + acc(m, "window") + delta(m, "window_base", "window"))
        + " |",
        "",
        f"{missing} clips without landmarks. A landmark-level approximation of a portrait frame's "
        "narrower field of view, not real glasses footage. The window is applied without "
        f"correct_aspect: coordinates keep the source geometry, which for the {a.ref} clips is "
        f"what the server gives the model for a portrait frame with ASL_ASPECT_REF={a.ref} (other "
        "source shapes keep their raw geometry, as in A).",
    ]


if __name__ == "__main__":
    main()
