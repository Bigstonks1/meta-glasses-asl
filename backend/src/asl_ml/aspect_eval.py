"""How much does frame shape cost the model, and does correct_aspect recover it?

    uv run python -m asl_ml.aspect_eval --model-dir artifacts/models/<id> [--ref 4:3]

On the ASL Citizen test split (unseen signers), clean landmarks:
  A. top-1/top-5 per source frame size, as served today (no correction);
  B. the same clips with correct_aspect(ref) applied per clip (ASL_ASPECT_REF);
  C. ref-shaped clips re-distorted as if filmed on a --portrait frame (default 360x640, the
     glasses' stream), i.e. the geometry error the glasses add, isolated from everything else.
Deltas are paired over the same clips, with 95% bootstrap CIs. Frame sizes come from the first
decoded frame of each video (as landmark extraction saw it) and are cached in
<artifacts>/eval/frame_sizes.csv. Writes <artifacts>/eval/<model_id>/aspect.md.
"""

import argparse
import csv
import json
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
from asl_ml.landmarks import Landmarks, load_npz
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
    out = arts / "eval" / cfg["model_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "aspect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
