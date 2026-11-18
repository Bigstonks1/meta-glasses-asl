"""External pre-trained baselines on ASL Citizen test clips, beside our model on the same clips.

    uv run --group baselines python -m asl_ml.baselines --model kaggle-islr-1st \\
        --degradations
    uv run --group baselines python -m asl_ml.baselines --model asl-citizen-i3d \\
        --condition clean --condition glasses_like [--limit 50] [--device cpu]

Models and their weights (URL, license, sha256) are listed in configs/external_baselines.yaml;
missing weights are downloaded to <artifacts>/external/<name>/ and checked. Evaluation only:
these models never train, initialize, or tune ours. WLASL-trained models are labeled as such.

Each external model is scored only on the signs it shares with our vocabulary. Its labels are
matched to vocab_250.json (configs/baselines/<name>.csv, written on the first run and reviewable;
edit it to fix a match), its scores are restricted to the shared signs, and it is evaluated on
the test clips of those signs. Our model (--ours, default transformer-hpl-v1) is run through
asl_ml.evaluate's prediction path on the same clips, restricted to the same signs.

A condition is NAME[=LANDMARKS_DIR] (default landmarks/asl_citizen/NAME, relative to the data
root). Landmark models read that directory, and so does our model. Video models decode
asl_citizen/videos/<clip> and, unless NAME is "clean", apply the degradation NAME from
configs/degradations.yaml in memory (same seed per clip as asl_ml.degrade; nothing is written).
Writes <artifacts>/eval/baselines/<name>/{external,ours}/results.{md,csv} and comparison.md.
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
import re
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml

from asl_ml.data import Clip, artifacts_root, data_root, gloss_to_label, load_vocab, read_split
from asl_ml.evaluate import (
    DEGRADATIONS_CONFIG,
    bootstrap_ci,
    paired_delta,
    predict_probs,
    resolve,
    topk_correct,
    write_tables,
)
from asl_ml.kaggle_islr import kaggle_input
from asl_ml.landmarks import Landmarks, load_npz, part_slice
from asl_ml.preprocess import CONFIGS_DIR, load_keypoint_set
from asl_ml.train import pick_device

MANIFEST = CONFIGS_DIR / "external_baselines.yaml"
MAPPINGS_DIR = CONFIGS_DIR / "baselines"
VOCAB = CONFIGS_DIR / "vocab_250.json"

# --- label mapping ------------------------------------------------------------------------------


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _vocab_keys(e: dict, field: str) -> list[str]:
    if field == "asl_citizen_gloss":
        return list(e.get("asl_citizen_glosses") or [e["gloss"]])
    if field == "gloss":  # our gloss without its variant number: SHOES, GRANDFATHER, FALL2 -> FALL
        return [re.sub(r"\d+$", "", e["gloss"])]
    return [e[field]] if e.get(field) else []


def map_labels(ext_labels: list[str], vocab: list[dict], match_by: list[str]) -> dict[int, int]:
    """{our vocab id: external class index}. For each field in match_by (vocab_250.json fields
    kaggle_sign, english, asl_citizen_gloss, or gloss without its variant number), labels are
    compared case- and punctuation-insensitively; earlier fields win, and each side is used at
    most once."""
    ext = {}
    for i, lab in enumerate(ext_labels):
        ext.setdefault(_key(lab), i)
    out, used = {}, set()
    for field in match_by:
        for e in vocab:
            if e["id"] in out:
                continue
            for k in _vocab_keys(e, field):
                i = ext.get(_key(k))
                if i is not None and i not in used:
                    out[e["id"]] = i
                    used.add(i)
                    break
    return out


def carry_over(
    reviewed: dict[int, int], reviewed_vocab: list[dict], vocab: list[dict], auto: dict[int, int]
) -> dict[int, int]:
    """Mapping for another vocabulary: the reviewed vocab_250 matches, carried over to the entry
    of `vocab` holding the same ASL Citizen gloss, win; `auto` (map_labels on `vocab`) fills in
    the rest, each external class still used at most once. Needed where match_by uses fields only
    vocab_250 has (kaggle_sign) and to keep the hand-reviewed fixes."""
    by_gloss = {g: e["id"] for e in vocab for g in e.get("asl_citizen_glosses") or [e["gloss"]]}
    out = {}
    for e in reviewed_vocab:
        if e["id"] not in reviewed:
            continue
        ids = {by_gloss[g] for g in e.get("asl_citizen_glosses") or [e["gloss"]] if g in by_gloss}
        if len(ids) == 1:
            out[ids.pop()] = reviewed[e["id"]]
    used = set(out.values())
    for vid, i in auto.items():
        if vid not in out and i not in used:
            out[vid] = i
            used.add(i)
    return out


def write_mapping(path: Path, vocab: list[dict], ext_labels: list[str], mapping: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "gloss", "english", "external_index", "external_label"])
        for e in vocab:
            i = mapping.get(e["id"])
            w.writerow(
                [
                    e["id"],
                    e["gloss"],
                    e["english"],
                    "" if i is None else i,
                    "" if i is None else ext_labels[i],
                ]
            )


def read_mapping(path: Path, ext_labels: list[str]) -> dict[int, int]:
    """Reviewed mapping file: rows with an external_label are matched (the label decides; the
    index column is informational)."""
    index = {lab: i for i, lab in enumerate(ext_labels)}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lab = r["external_label"]
            if lab:
                if lab not in index:
                    raise SystemExit(f"{path}: unknown external label {lab!r}")
                out[int(r["id"])] = index[lab]
    return out


def restrict(scores: np.ndarray, mapping: dict[int, int]) -> tuple[np.ndarray, list[int]]:
    """External logits (N, E) -> probabilities over the shared signs (N, S), with the shared
    vocab ids in column order (ascending id)."""
    ids = sorted(mapping)
    x = scores[:, [mapping[i] for i in ids]].astype(np.float64)
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True), ids


# --- weights ------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_files(name: str, spec: dict, root: Path) -> Path:
    """Download (and unzip) missing files of one manifest entry; verify every sha256."""
    d = root / "external" / name
    d.mkdir(parents=True, exist_ok=True)
    for fname, f in spec["files"].items():
        dst = d / fname
        if not dst.is_file():
            print(f"downloading {f['url']}")
            tmp = d / (Path(f["url"]).name + ".part")
            urllib.request.urlretrieve(f["url"], tmp)
            if f.get("member"):
                with zipfile.ZipFile(tmp) as z:
                    dst.write_bytes(z.read(f["member"]))
                tmp.unlink()
            else:
                tmp.replace(dst)
        if _sha256(dst) != f["sha256"]:
            raise SystemExit(f"sha256 mismatch for {dst} (expected {f['sha256']})")
    return d


def _restricted_torch_load(path: Path):
    """Load a PyTorch Lightning checkpoint without Lightning: torch/OrderedDict globals are
    resolved, anything else (hyper-parameter objects) is replaced by an inert stub."""

    class Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            pass

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.split(".")[0] == "torch" or (module, name) == ("collections", "OrderedDict"):
                return super().find_class(module, name)
            return Stub

    pm = types.ModuleType("restricted_pickle")
    pm.Unpickler = Unpickler
    pm.load = lambda f, **k: Unpickler(f, **k).load()
    return torch.load(path, map_location="cpu", pickle_module=pm, weights_only=False)


# --- label sets ---------------------------------------------------------------------------------


def external_labels(spec: dict, model_dir: Path, root: Path) -> list[str]:
    src = spec["labels"]
    if src == "kaggle_map":
        m = json.loads((model_dir / "sign_to_prediction_index_map.json").read_text("utf-8"))
        return [s for s, _ in sorted(m.items(), key=lambda kv: kv[1])]
    if src == "asl_citizen_train":
        # As in ASL-citizen-code: sorted unique glosses of the training CSV.
        return sorted({c.gloss for c in read_split(root / "asl_citizen/splits/train.csv")})
    if src == "wlasl2000":
        # As in OpenHands' WLASLDataset: sorted glosses of asl2000.json (list committed here).
        text = (MAPPINGS_DIR / "wlasl2000_glosses.txt").read_text("utf-8")
        return [g for g in text.splitlines() if g]
    if src == "wlasl_i3d":
        # WLASL code/I3D/preprocess/wlasl_class_list.txt: "<index>\t<gloss>" (committed here).
        rows = (MAPPINGS_DIR / "wlasl_i3d_class_list.txt").read_text("utf-8").splitlines()
        pairs = [r.split("\t") for r in rows if r]
        assert [int(i) for i, _ in pairs] == list(range(len(pairs)))
        return [g for _, g in pairs]
    raise ValueError(f"unknown labels source {src!r}")


# --- models -------------------------------------------------------------------------------------


class KaggleISLR:
    """Kaggle ISLR TFLite: raw Holistic landmarks (T, 543, 3) float32, NaN = missing, in the
    competition's point order (the order of our cache) -> 250 scores."""

    def __init__(self, d: Path, device, zero_z: bool = False):
        from ai_edge_litert.interpreter import Interpreter

        self.run = Interpreter(model_path=str(d / "model.tflite")).get_signature_runner()
        self.zero_z = zero_z

    def __call__(self, lm: Landmarks) -> np.ndarray:
        xyz = lm.xyz.astype(np.float32, copy=True)
        if self.zero_z:
            xyz[..., 2] = np.where(np.isnan(xyz[..., 2]), np.nan, 0.0)
        return self.run(inputs=xyz)["outputs"]


def _pose_lh_rh_xy(lm: Landmarks) -> np.ndarray:
    """(T, 75, 2): pose 0..32, left hand 33..53, right hand 54..74; missing points are 0, as in
    the ASL Citizen and OpenHands pose files."""
    xy = lm.xyz[..., :2]
    x = np.concatenate([xy[:, part_slice(p)] for p in ("pose", "left_hand", "right_hand")], 1)
    return np.nan_to_num(x, nan=0.0).astype(np.float64)


# OpenHands mediapipe_holistic_minimal_27 indices into the 75-point layout above.
MINIMAL_27 = [
    0,
    2,
    5,
    11,
    12,
    13,
    14,
    33,
    37,
    38,
    41,
    42,
    45,
    46,
    49,
    50,
    53,
    54,
    58,
    59,
    62,
    63,
    66,
    67,
    70,
    71,
    74,
]


def asl_citizen_pose_input(lm: Landmarks, max_frames: int = 128) -> np.ndarray:
    """Port of ASL-citizen-code ST-GCN/asl_citizen_dataset_pose.py __getitem__ -> (T', 27, 2):
    downsample to <= 128 frames or zero-pad to 128, then center/scale on the shoulders averaged
    over all frames (padding included, as in the original), then select the 27 points."""
    d = _pose_lh_rh_xy(lm)
    n = len(d)
    if n > max_frames:
        inc, acc, cur, keep = max_frames / n, 0.0, 0, []
        for i in range(n):
            acc += inc
            if acc > cur:
                cur += 1
                keep.append(i)
        d = d[keep[:max_frames]]
    if n < max_frames:
        d = np.pad(d, ((0, max_frames - n), (0, 0), (0, 0)))
    sl, sr = d[:, 11], d[:, 12]
    center = ((sl + sr) / 2).mean(0)
    dist = np.mean(np.sqrt(((sl - sr) ** 2).sum(-1)))
    if dist != 0:
        d = (d - center) / dist
    return d[:, MINIMAL_27].astype(np.float32)


def openhands_pose_input(lm: Landmarks) -> np.ndarray:
    """OpenHands test transforms PoseSelect(minimal_27) + CenterAndScaleNormalize(shoulders,
    clip level) on the full-length clip -> (T, 27, 2)."""
    d = _pose_lh_rh_xy(lm)[:, MINIMAL_27]
    p1, p2 = d[:, 3], d[:, 4]
    dist = np.mean(np.sqrt(((p1 - p2) ** 2).sum(-1)))
    if dist != 0:
        d = (d - ((p1 + p2) / 2).mean(0)) / dist
    return d.astype(np.float32)


INPUTS = {
    "asl_citizen_pose": asl_citizen_pose_input,
    "openhands_pose": openhands_pose_input,
    "kaggle_islr": kaggle_input,
}


class PoseGCN:
    """ST-GCN (our asl_ml.models.STGCN, which is a port of the same architecture; the released
    state dicts load into it after renaming keys) or OpenHands SL-GCN (vendored)."""

    def __init__(self, net: torch.nn.Module, make_input, device):
        self.net, self.make_input, self.device = net.to(device).eval(), make_input, device

    @torch.no_grad()
    def __call__(self, lm: Landmarks) -> np.ndarray:
        x = torch.from_numpy(self.make_input(lm))[None].to(self.device)
        return self.net(x)[0].float().cpu().numpy()


def _stgcn_from_state_dict(sd: dict, prefix: str) -> torch.nn.Module:
    from asl_ml.models import STGCN

    def rename(k: str) -> str:
        k = k.removeprefix(prefix)
        k = k.replace("encoder.st_gcn_networks.", "blocks.").replace("decoder.classifier.", "fc.")
        return k.removeprefix("encoder.")

    sd = {rename(k): v.float() for k, v in sd.items() if k.startswith(prefix)}
    net = STGCN(load_keypoint_set("openhands27"), num_classes=sd["fc.weight"].shape[0])
    net.load_state_dict(sd)
    return net


class _NCTV(torch.nn.Module):
    """(B, T, V, C) -> (B, C, T, V) for the vendored OpenHands models."""

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def forward(self, x):
        return self.decoder(self.encoder(x.permute(0, 3, 1, 2).contiguous()))


def _slgcn(num_classes: int) -> torch.nn.Module:
    from asl_ml.external.openhands_decoupled_gcn import FC, DecoupledGCN

    edges = load_keypoint_set("openhands27").inward_edges
    return _NCTV(
        DecoupledGCN(in_channels=2, graph_args={"num_nodes": 27, "inward_edges": edges}),
        FC(n_features=256, num_class=num_classes, dropout_ratio=0),
    )


def _slgcn_from_state_dict(sd: dict) -> torch.nn.Module:
    sd = {k.removeprefix("model."): v for k, v in sd.items()}
    net = _slgcn(sd["decoder.classifier.weight"].shape[0])
    net.load_state_dict(sd)
    return net


def i3d_input(
    frames_rgb: list[np.ndarray], all_frames: bool = False, rng: np.random.Generator | None = None
) -> np.ndarray:
    """I3D input (3, T, 224, 224) float32 in [-1, 1] from decoded frames.

    Default: port of ASL-citizen-code I3D/aslcitizen_dataset.py (load_rgb_frames_from_video,
    pad, test CenterCrop(224)): 64 frames from the middle of the clip, every 1st/2nd/3rd frame
    by clip length. Short clips are padded with their last frame (the original picks first or
    last at random). all_frames=True: every frame, unpadded, as WLASL's test loader
    (code/I3D/datasets/nslt_dataset_all.py). In both, frames are resized as in the training
    loaders (to 256x256 when larger, up to a 226 short side when smaller; the WLASL test loader
    skips the downscale because its videos were pre-resized) and, like the originals (cv2 frames
    without conversion), channels are BGR. With rng (training): the ASL Citizen train transforms
    RandomCrop(224) + RandomHorizontalFlip instead of the center crop."""
    import cv2

    n = len(frames_rgb)
    if all_frames:
        start, skip, count = 0, 1, n
    else:
        skip = 1 if n < 96 else 2 if n < 160 else 3
        start = int(np.clip(int((n - 64 * skip) // 2), 0, {1: 64, 2: 96, 3: 160}[skip]))
        count = min(64 * skip, n - start)
    frames = []
    for offset in range(0, count, skip):
        img = np.ascontiguousarray(frames_rgb[start + offset][..., ::-1])
        w, h, _ = img.shape  # (sic) as in the original: w is the height
        if w < 226 or h < 226:
            sc = 1 + (226.0 - min(w, h)) / min(w, h)
            img = cv2.resize(img, dsize=(0, 0), fx=sc, fy=sc)
        if w > 256 or h > 256:
            img = cv2.resize(img, (math.ceil(w * (256 / w)), math.ceil(h * (256 / h))))
        frames.append((img / 255.0) * 2 - 1)
    x = np.asarray(frames, np.float32)
    # all_frames: 9 is the fewest frames I3D's pooling accepts (it crashes on shorter clips).
    min_frames = 9 if all_frames else 64
    if len(x) < min_frames:
        x = np.concatenate([x, np.repeat(x[-1:], min_frames - len(x), 0)])
    _, hh, ww, _ = x.shape
    if rng is None:
        i, j = int(round((hh - 224) / 2.0)), int(round((ww - 224) / 2.0))
    else:
        i, j = int(rng.integers(0, hh - 224 + 1)), int(rng.integers(0, ww - 224 + 1))
    x = x[:, i : i + 224, j : j + 224]
    if rng is not None and rng.random() < 0.5:
        x = x[:, :, ::-1]
    return x.transpose(3, 0, 1, 2).copy()


class I3D:
    def __init__(self, weights: Path, device, all_frames: bool = False):
        from asl_ml.external.pytorch_i3d import InceptionI3d

        sd = torch.load(weights, map_location="cpu", weights_only=True)
        self.net = InceptionI3d(400, in_channels=3)
        self.net.replace_logits(sd["logits.conv3d.weight"].shape[0])
        self.net.load_state_dict(sd)
        self.net.to(device).eval()
        self.device, self.all_frames = device, all_frames

    @torch.no_grad()
    def __call__(self, frames_rgb: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(i3d_input(frames_rgb, self.all_frames))[None].to(self.device)
        # Max over time of the per-frame logits, as both originals (ASL Citizen first upsamples
        # them linearly to the input length, which does not change the max).
        return self.net(x).max(dim=2)[0][0].float().cpu().numpy()


def load_model(name: str, d: Path, device, zero_z: bool = False):
    if name == "kaggle-islr-1st":
        return KaggleISLR(d, device, zero_z)
    if name == "asl-citizen-stgcn":
        sd = torch.load(d / "ASL_citizen_stgcn_weights.pt", map_location="cpu", weights_only=True)
        return PoseGCN(_stgcn_from_state_dict(sd, ""), asl_citizen_pose_input, device)
    if name == "openhands-wlasl-stgcn":
        sd = _restricted_torch_load(d / "model.ckpt")["state_dict"]
        return PoseGCN(_stgcn_from_state_dict(sd, "model."), openhands_pose_input, device)
    if name == "openhands-wlasl-slgcn":
        sd = _restricted_torch_load(d / "model.ckpt")["state_dict"]
        return PoseGCN(_slgcn_from_state_dict(sd), openhands_pose_input, device)
    if name == "asl-citizen-i3d":
        return I3D(d / "ASL_citizen_I3D_weights.pt", device)
    if name == "wlasl-i3d":
        return I3D(d / "nslt_2000.pt", device, all_frames=True)
    raise SystemExit(f"no loader for {name!r}")


# --- evaluation ---------------------------------------------------------------------------------


def make_row(name: str, probs: np.ndarray, y: np.ndarray, stems: list[str], missing: int) -> dict:
    """One results row in asl_ml.evaluate's format (no tau: coverage columns are n/a)."""
    c1, c5 = topk_correct(probs, y, 1), topk_correct(probs, y, 5)
    nan = float("nan")
    return {
        "condition": name,
        "n": len(y),
        "missing": missing,
        "top1": c1.mean() if len(y) else nan,
        "top1_ci": bootstrap_ci(c1),
        "top5": c5.mean() if len(y) else nan,
        "top5_ci": bootstrap_ci(c5),
        "coverage": nan,
        "selective_acc": nan,
        "per_clip": {k: dict(zip(stems, c, strict=True)) for k, c in (("1", c1), ("5", c5))},
    }


def add_deltas(rows: list[dict], reference: str) -> None:
    ref = next((r for r in rows if r["condition"] == reference), None)
    for r in rows:
        for k in ("1", "5"):
            r[f"d_top{k}"] = (
                paired_delta(ref["per_clip"][k], r["per_clip"][k])
                if ref is not None
                else (float("nan"),) * 3
            )


def write_comparison(path: Path, title: str, ext: list[dict], ours: list[dict], note: str):
    def pct(x):
        return "n/a" if x != x else f"{100 * x:.2f}"

    lines = [
        f"# {title} vs ours",
        "",
        note,
        "",
        "Top-k accuracy (%) on the same clips, both restricted to the shared signs. "
        "Ext - ours: percentage points, 95% paired bootstrap CI.",
        "",
        "| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 "
        "| Ext top-5 | Ours top-5 | Ext - ours top-5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e, o in zip(ext, ours, strict=True):
        d = {k: paired_delta(o["per_clip"][k], e["per_clip"][k]) for k in ("1", "5")}
        dd = {
            k: "n/a"
            if v[0] != v[0]
            else f"{100 * v[0]:+.2f} ({100 * v[1]:+.2f} to {100 * v[2]:+.2f})"
            for k, v in d.items()
        }
        lines.append(
            f"| {e['condition']} | {e['n']} | {pct(e['top1'])} | {pct(e['top1_ci'][0])}-"
            f"{pct(e['top1_ci'][1])} | {pct(o['top1'])} | {pct(o['top1_ci'][0])}-"
            f"{pct(o['top1_ci'][1])} | {dd['1']} | {pct(e['top5'])} | {pct(o['top5'])} "
            f"| {dd['5']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_frames(video: Path, condition: str, conditions: dict):
    from asl_ml.extract import read_video_rgb

    frames, fps = read_video_rgb(video)
    if not frames:
        raise ValueError(f"no frames decoded from {video}")
    if condition != "clean":
        frames, fps = conditions[condition](frames, fps, video.stem)
    return frames


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    p.add_argument("--model", required=True, choices=sorted(manifest))
    p.add_argument("--condition", action="append", default=[], metavar="NAME[=DIR]")
    p.add_argument(
        "--degradations",
        nargs="?",
        const=DEGRADATIONS_CONFIG,
        type=Path,
        default=None,
        metavar="YAML",
        help="clean plus every condition in this config whose landmarks exist",
    )
    p.add_argument(
        "--vocab",
        type=Path,
        default=VOCAB,
        help="our vocabulary (default configs/vocab_250.json); another one gets its own mapping "
        "file, configs/baselines/<model>_<vocab stem>.csv",
    )
    p.add_argument(
        "--ours",
        type=Path,
        default=None,
        help="default <artifacts>/models/transformer-hpl-v1; must use --vocab",
    )
    p.add_argument("--split-csv", default="asl_citizen/splits/test.csv")
    p.add_argument("--limit", type=int, default=None, help="random subset of N clips (smoke test)")
    p.add_argument("--zero-z", action="store_true", help="kaggle-islr-1st: feed z = 0")
    p.add_argument("--reference", default="clean")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    spec = manifest[a.model]
    root, arts = data_root(a.data_root), artifacts_root(a.artifacts_root)
    if a.degradations:
        conds = yaml.safe_load(a.degradations.read_text(encoding="utf-8"))["conditions"]
        a.condition = ["clean", *a.condition] + [
            n for n in conds if (root / "landmarks/asl_citizen" / n).is_dir()
        ]
    if not a.condition:
        p.error("give at least one --condition (or --degradations)")
    video = spec["kind"] == "video"
    degr = {}
    if video:
        from asl_ml.degrade import load_conditions

        degr = load_conditions()
        bad = [c.split("=")[0] for c in a.condition if c.split("=")[0] not in {"clean", *degr}]
        if bad:
            p.error(f"video models need clean or a degradations.yaml condition, not {bad}")

    device = pick_device(a.device)
    model_dir = ensure_files(a.model, spec, arts)
    ext_labels = external_labels(spec, model_dir, root)
    vocab = load_vocab(a.vocab)
    custom_vocab = a.vocab.resolve() != VOCAB.resolve()
    map_name = f"{a.model}_{a.vocab.stem}" if custom_vocab else a.model
    map_path = MAPPINGS_DIR / f"{map_name}.csv"
    if map_path.is_file():
        mapping = read_mapping(map_path, ext_labels)
    else:
        mapping = map_labels(ext_labels, vocab, spec["match_by"])
        reviewed = MAPPINGS_DIR / f"{a.model}.csv"
        if custom_vocab and reviewed.is_file():
            mapping = carry_over(
                read_mapping(reviewed, ext_labels), load_vocab(VOCAB), vocab, mapping
            )
        write_mapping(map_path, vocab, ext_labels, mapping)
        print(f"wrote {map_path} (review it)")
    shared = sorted(mapping)
    col = {vid: j for j, vid in enumerate(shared)}

    ours_dir = a.ours or arts / "models" / "transformer-hpl-v1"
    ours_cfg = json.loads((ours_dir / "config.json").read_text(encoding="utf-8"))
    if [e["gloss"] for e in load_vocab(ours_dir / "vocab.json")] != [e["gloss"] for e in vocab]:
        raise SystemExit(f"{ours_dir}/vocab.json differs from {a.vocab}")
    ours = torch.jit.load(str(ours_dir / "model.pt"), map_location=device).eval()
    ext_model = load_model(a.model, model_dir, device, a.zero_z)

    g2l = gloss_to_label(vocab)
    clips = [c for c in read_split(resolve(a.split_csv, root)) if g2l.get(c.gloss) in col]
    if a.limit:
        rng = np.random.default_rng(0)
        clips = [clips[i] for i in sorted(rng.choice(len(clips), a.limit, replace=False))]

    tag = " (WLASL-trained)" if spec.get("wlasl_trained") else ""
    title = f"{a.model}{tag}"
    note = (
        f"{spec['title']}. Trained on {spec['trained_on']}. License {spec['license']}. "
        f"Shared signs: {len(shared)}/{len(vocab)} (configs/baselines/{map_name}.csv). "
        f"Test clips of shared signs: {len(clips)}"
        + (f" (random subset, --limit {a.limit})" if a.limit else "")
        + (". z set to 0" if a.zero_z else "")
        + "."
    )
    print(note)
    ext_rows, our_rows = [], []
    for c_spec in a.condition:
        name, _, lm_dir = c_spec.partition("=")
        lm_dir = resolve(lm_dir or f"landmarks/asl_citizen/{name}", root)
        kept: list[Clip] = []
        ext_scores = []
        for c in clips:
            lm_path = lm_dir / f"{c.stem}.npz"
            if not lm_path.is_file():
                continue
            if video:
                v = root / "asl_citizen/videos" / c.video
                if not v.is_file():
                    continue
                ext_scores.append(ext_model(read_frames(v, name, degr)))
            else:
                ext_scores.append(ext_model(load_npz(lm_path)[0]))
            kept.append(c)
            if len(kept) % 200 == 0:
                print(f"  {name}: {len(kept)}/{len(clips)}", flush=True)
        stems = [c.stem for c in kept]
        y = np.array([col[g2l[c.gloss]] for c in kept], np.int64)
        missing = len(clips) - len(kept)
        if kept:
            ext_p, _ = restrict(np.stack(ext_scores), mapping)
            our_p = predict_probs(ours, ours_cfg, [lm_dir / f"{s}.npz" for s in stems], device)
            our_p = our_p[:, shared]
            our_p = our_p / our_p.sum(axis=1, keepdims=True)
        else:
            ext_p = our_p = np.zeros((0, len(shared)))
        ext_rows.append(make_row(name, ext_p, y, stems, missing))
        our_rows.append(make_row(name, our_p, y, stems, missing))
        print(
            f"{name}: n={len(y)} ext top-1 {ext_rows[-1]['top1']:.4f} | "
            f"ours ({ours_cfg['model_id']}) top-1 {our_rows[-1]['top1']:.4f}",
            flush=True,
        )
    add_deltas(ext_rows, a.reference)
    add_deltas(our_rows, a.reference)

    suffix = (f"-{a.vocab.stem}" if custom_vocab else "") + ("-zeroz" if a.zero_z else "")
    suffix += f"-limit{a.limit}" if a.limit else ""
    out = a.out or arts / "eval" / "baselines" / f"{a.model}{suffix}"
    tau_note = f"{note} Restricted to the shared signs; no tau (ranking metrics only)"
    for sub, rows, mid in (
        ("external", ext_rows, title),
        ("ours", our_rows, f"{ours_cfg['model_id']} on the {a.model} subset"),
    ):
        (out / sub).mkdir(parents=True, exist_ok=True)
        write_tables(out / sub, mid, rows, tau_note, a.reference)
    write_comparison(out / "comparison.md", title, ext_rows, our_rows, note)
    print((out / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
