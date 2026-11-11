"""Comparison retrains: the external baseline architectures trained on our data.

    uv run --group baselines python -m asl_ml.retrain --run i3d-scratch-vidaug-v1
    uv run --group baselines python -m asl_ml.retrain --run <id> --epochs 2 --limit 64 \\
        --model-id smoke-x

Answers how much of the baseline results is architecture and how much training data. Each run of
configs/retrain_baselines.yaml trains one architecture, from scratch or fine-tuned from released
weights (head replaced, 250 classes), on the 250-sign vocabulary, the ASL Citizen train split, and
the same landmark + video augmentation as transformer-hpl-vidaug-v1 (read from that config). Best
epoch by val top-1. Then temperature scaling and tau (95% precision) on clean val, and evaluation
on the test split: landmark models on clean + the 12 degradations, I3D on clean + glasses_like.
Each model keeps its published input preprocessing (asl_ml.baselines), so a retrain differs from
its baseline only in training data and initialization, not in how a clip reaches the model.

Comparison-only: never served; a run id containing "wlasl" marks a WLASL-initialized model.
Writes <artifacts>/models/<id>/ (train_log.jsonl as asl_ml.train, so asl_ml.watch works) and
<artifacts>/eval/<id>/results.{md,csv}. I3D trains on the degraded videos saved by
asl_ml.degrade_videos (run it first); val and test video are degraded on the fly. No per-epoch
checkpoints.
"""

import argparse
import copy
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from asl_ml import baselines as bl
from asl_ml import evaluate as ev
from asl_ml.augment import Augment
from asl_ml.calibrate import bake_temperature, calibrate, fit_temperature, nll
from asl_ml.data import (
    artifacts_root,
    build_items,
    data_root,
    gloss_to_label,
    labels_json,
    load_vocab,
    read_split,
)
from asl_ml.degrade import load_conditions
from asl_ml.degrade_videos import saved_video
from asl_ml.extract import read_video_rgb
from asl_ml.kaggle_islr import PAD, POINTS, KaggleNet, load_tflite_member
from asl_ml.landmarks import N_POINTS, PARTS, Landmarks, load_npz
from asl_ml.models import STGCN, count_params
from asl_ml.preprocess import CONFIGS_DIR, KeypointSet, load_keypoint_set, shoulder_frame
from asl_ml.train import pick_device, seed_everything

RETRAIN_CONFIG = CONFIGS_DIR / "retrain_baselines.yaml"
VIDEO_CONDITIONS = ("clean", "glasses_like")
TARGET_PRECISION = 0.95
SHOULDERS = (PARTS["pose"][0] + 11, PARTS["pose"][0] + 12)


@dataclass(frozen=True)
class Arch:
    input: str  # asl_ml.baselines.INPUTS key
    head: str  # attribute holding the classification head
    keypoint_set: str  # recorded in config.json
    indices: tuple[int, ...]  # points of the 543 that the input function needs
    num_frames: int | None  # None: variable length, padded in batches with `pad`
    pad: float = 0.0
    amp: bool = True  # float16 overflows in SL-GCN's DropGraph and the Kaggle conv blocks


def landmark_arch(name: str) -> Arch:
    pts27 = tuple(int(i) for i in load_keypoint_set("openhands27").indices)
    if name == "asl-citizen-stgcn":
        return Arch("asl_citizen_pose", "fc", "openhands27", pts27, 128)
    if name == "openhands-stgcn":
        return Arch("openhands_pose", "fc", "openhands27", pts27, None)
    if name == "openhands-slgcn":
        return Arch("openhands_pose", "decoder", "openhands27", pts27, None, amp=False)
    if name == "kaggle-islr-1st":
        pts = tuple(POINTS) + SHOULDERS
        return Arch("kaggle_islr", "classifier", "kaggle-islr-1st", pts, None, PAD, amp=False)
    raise ValueError(f"unknown landmark architecture {name!r}")


def _stgcn(num_classes: int) -> STGCN:
    return STGCN(load_keypoint_set("openhands27"), num_classes)


def _new_stgcn_head(net: STGCN, num_classes: int) -> STGCN:
    net.fc = _stgcn(num_classes).fc
    return net


class I3DClassifier(nn.Module):
    """Clip logits = per-frame logits maxed over time, as both released I3D models are scored."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).max(dim=2)[0]


def _build_i3d(weights: Path | None, n: int) -> I3DClassifier:
    from asl_ml.external.pytorch_i3d import InceptionI3d

    net = InceptionI3d(400, in_channels=3)
    if weights is not None:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        net.replace_logits(sd["logits.conv3d.weight"].shape[0])
        net.load_state_dict(sd)
    net.replace_logits(n)
    return I3DClassifier(net)


def build_model(arch: str, init: str | None, weights: Path | None, n: int) -> nn.Module:
    """Fresh model of this architecture, or released weights with a new n-class head."""
    if arch == "i3d":
        return _build_i3d(weights, n)
    if init is None:
        if arch in ("asl-citizen-stgcn", "openhands-stgcn"):
            return _stgcn(n)
        return bl._slgcn(n) if arch == "openhands-slgcn" else KaggleNet(n)
    if arch == "asl-citizen-stgcn":
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        return _new_stgcn_head(bl._stgcn_from_state_dict(sd, ""), n)
    if arch == "openhands-stgcn":
        sd = bl._restricted_torch_load(weights)["state_dict"]
        return _new_stgcn_head(bl._stgcn_from_state_dict(sd, "model."), n)
    if arch == "openhands-slgcn":
        sd = bl._restricted_torch_load(weights)["state_dict"]
        net = bl._slgcn_from_state_dict(sd)
        net.decoder = bl._slgcn(n).decoder
        return net
    net = KaggleNet(250)
    load_tflite_member(net, weights, member=0)
    net.classifier = nn.Linear(net.classifier.in_features, n)
    return net


# --- landmark data ------------------------------------------------------------------------------


class RetrainDataset:
    """(input tensor, label) for a landmark architecture. Clips stay in memory as the raw xy of
    the points the input needs (T, P, 2); each sample is rebuilt into a Landmarks and passed
    through the architecture's own input function. Video-level augmentation as LandmarkDataset:
    with probability p, one of the clip's degraded landmark caches that exist replaces it.
    Landmark augmentation (asl_ml.augment) runs in our shoulder-normalized space, the space
    transformer-hpl-vidaug-v1 was augmented in, and is mapped back to raw coordinates."""

    def __init__(self, items, arch: Arch, augment=None, alt_dirs=(), p_alt=0.0, seed=None):
        self.items, self.arch, self.augment, self.p_alt = items, arch, augment, p_alt
        self.idx = np.array(arch.indices)
        self.rng = np.random.default_rng(seed)
        self.make_input = bl.INPUTS[arch.input]
        self.clips = [load_npz(it.path)[0].xyz[:, self.idx, :2].astype(np.float32) for it in items]
        self.alternates = [
            [
                load_npz(p)[0].xyz[:, self.idx, :2].astype(np.float16)
                for d in alt_dirs
                if (p := Path(d) / it.path.name).is_file()
            ]
            for it in items
        ]
        self.labels = np.array([it.label for it in items], np.int64)
        pos = {int(p): i for i, p in enumerate(self.idx)}
        self.shoulders = [pos[i] for i in SHOULDERS]
        groups = {}
        for part in ("left_hand", "right_hand"):
            start, n = PARTS[part]
            found = [pos[i] for i in range(start, start + n) if i in pos]
            if found:
                groups[part] = np.array(found)
        self.kps = KeypointSet("retrain", self.idx, groups)

    def __len__(self) -> int:
        return len(self.items)

    def max_lengths(self) -> np.ndarray:
        """Upper bound of each sample's frame count: its longest version, sped up the most."""
        speed = self.augment.speed if self.augment is not None else None
        hi = speed[1] if speed else 1.0
        return np.array(
            [
                round(max(len(v) for v in (c, *a)) * hi)
                for c, a in zip(self.clips, self.alternates, strict=True)
            ],
            np.int64,
        )

    def _augmented(self, x: np.ndarray) -> np.ndarray:
        center, width = shoulder_frame(x[:, self.shoulders[0]], x[:, self.shoulders[1]])
        return self.augment((x - center) / width, self.kps) * width + center

    def __getitem__(self, i: int):
        x, alts = self.clips[i], self.alternates[i]
        if alts and self.p_alt and self.rng.random() < self.p_alt:
            x = alts[self.rng.integers(len(alts))].astype(np.float32)
        if self.augment is not None:
            x = self._augmented(x)
        xyz = np.full((len(x), N_POINTS, 3), np.nan, np.float32)
        xyz[:, self.idx, :2] = x
        out = self.make_input(Landmarks(xyz, None, None))
        return torch.from_numpy(out.astype(np.float32)), self.labels[i]


def pad_collate(pad: float) -> Callable:
    """Zero-pad (or PAD) variable-length clips at the end of time, as OpenHands' collate_fn."""

    def collate(batch):
        xs, ys = zip(*batch, strict=True)
        t = max(len(x) for x in xs)
        padded = [torch.cat([x, torch.full((t - len(x), *x.shape[1:]), pad)]) for x in xs]
        return torch.stack(padded), torch.from_numpy(np.array(ys, np.int64))

    return collate


class LengthGroupedBatches:
    """Batch sampler for variable-length clips, which a batch pads to its longest: clips of similar
    length together, and batch size x longest clip (from `lengths`, upper bounds) at most
    `max_frames`, so memory stays bounded and no clip is cut. A clip over the limit gets a batch of
    its own. Each epoch: shuffle, cut into pools of 8 batches, sort each pool by length, cut it
    into batches, and shuffle the batches. Every clip is used; batch sizes vary."""

    def __init__(self, lengths: np.ndarray, batch_size: int, max_frames: int, seed: int):
        self.lengths, self.batch_size, self.max_frames = lengths, batch_size, max_frames
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        order = self.rng.permutation(len(self.lengths))
        pool_size = self.batch_size * 8
        batches = []
        for start in range(0, len(order), pool_size):
            pool = order[start : start + pool_size]
            batch: list[int] = []
            for i in pool[np.argsort(-self.lengths[pool], kind="stable")].tolist():
                longest = self.lengths[batch[0]] if batch else 0
                if batch and (
                    len(batch) == self.batch_size or (len(batch) + 1) * longest > self.max_frames
                ):
                    batches.append(batch)
                    batch = []
                batch.append(i)
            batches.append(batch)
        for j in self.rng.permutation(len(batches)).tolist():
            yield batches[j]


# --- video data ---------------------------------------------------------------------------------


class VideoDataset:
    """(I3D input, label). Train: with probability p, the saved video (asl_ml.degrade_videos)
    of one of the clip's conditions, else the clean video; then random crop and flip.
    Eval: `condition`, degraded on the fly, center crop."""

    def __init__(
        self, items, degradations, train: bool, p=0.0, condition="clean", seed=0, saved_root=None
    ):
        self.items, self.degradations, self.train, self.p = items, degradations, train, p
        self.condition, self.saved_root = condition, saved_root
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        video, stem, label, conds = self.items[i]
        if self.train:
            if conds and self.rng.random() < self.p:
                cond = conds[self.rng.integers(len(conds))]
                video = saved_video(self.saved_root, cond, stem)
            frames, _ = read_video_rgb(video)
            return torch.from_numpy(bl.i3d_input(frames, rng=self.rng)), label
        frames, fps = read_video_rgb(video)
        if self.condition != "clean":
            frames, fps = self.degradations[self.condition](frames, fps, stem)
        return torch.from_numpy(bl.i3d_input(frames)), label


def _video_worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def video_items(clips, g2l, root: Path, cond_dirs: list[tuple[str, Path]]) -> list[tuple]:
    """(video path, stem, label, degraded conditions with landmarks for this clip), for clips
    with clean landmarks: the same clips the landmark models train on."""
    clean = root / "landmarks/asl_citizen/clean"
    out = []
    for c in clips:
        if c.gloss in g2l and (clean / f"{c.stem}.npz").is_file():
            conds = [n for n, d in cond_dirs if (d / f"{c.stem}.npz").is_file()]
            out.append((root / "asl_citizen/videos" / c.video, c.stem, g2l[c.gloss], conds))
    return out


# --- training -----------------------------------------------------------------------------------


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(logits), np.concatenate(ys)


def _head_module(model: nn.Module, head: str) -> nn.Module:
    for part in head.split("."):
        model = getattr(model, part)
    return model


def fit(model, train_dl, val_fn, tc: dict, head: str, is_ft: bool, mult: float, device, log_path):
    """asl_ml.train's loop (AdamW, cosine, AMP, best state by val top-1); fine-tuning uses a lower
    lr on everything but the new head. Returns the best val top-1."""
    head_ids = {id(p) for p in _head_module(model, head).parameters()}
    rest = [p for p in model.parameters() if id(p) not in head_ids]
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": tc["lr"] * (mult if is_ft else 1.0)}, {"params": head_params}],
        lr=tc["lr"],
        weight_decay=tc["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state = -1.0, None
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, tc["epochs"] + 1):
            model.train()
            t0, total, n = time.time(), 0.0, 0
            for x, y in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    loss = loss_fn(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item() * len(y)
                n += len(y)
            sched.step()
            val = val_fn()
            rec = {
                "epoch": epoch,
                "train_loss": total / max(n, 1),
                "val_top1": val,
                "lr": sched.get_last_lr()[-1],
                "seconds": round(time.time() - t0, 2),
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if val > best:
                best, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best


def export(model: nn.Module, example: torch.Tensor, path: Path) -> None:
    model = model.to("cpu").eval()
    with torch.no_grad():
        torch.jit.trace(model, example.cpu(), check_trace=False).save(str(path))


def _limit(items: list, n: int | None) -> list:
    return items[:: max(1, len(items) // n)][:n] if n else items


def _init_weights(run: dict, arts: Path) -> Path | None:
    if "init" not in run:
        return None
    manifest = yaml.safe_load(bl.MANIFEST.read_text(encoding="utf-8"))
    spec = manifest[run["init"]]
    d = bl.ensure_files(run["init"], spec, arts)  # checks sha256
    return d / next(n for n in spec["files"] if n.endswith((".pt", ".ckpt", ".tflite")))


def _prepare_out(arts: Path, args) -> Path:
    out = arts / "models" / (args.model_id or args.run)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_header(out: Path, rcfg: dict, run_id: str, tc: dict, entries, vocab_path: Path) -> None:
    base = rcfg["base"]
    cfg = {
        "model_id": run_id,
        "run": rcfg["runs"][run_id],
        "base_config": rcfg["base_config"],
        "data": base["data"],
        "seed": base.get("seed", 0),
        "augment": base.get("augment"),
        "augment_video": base.get("augment_video"),
        "train": tc,
    }
    (out / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels_json(entries), indent=1) + "\n", "utf-8")
    shutil.copyfile(vocab_path, out / "vocab.json")


def _write_config(out: Path, model_id: str, arch_name: str, arch: Arch | None) -> None:
    """config.json as asl_ml.train, plus `input` (see preprocess.model_input) and comparison_only.
    num_frames None means variable length."""
    config = {
        "model_id": model_id,
        "architecture": arch_name,
        "num_frames": arch.num_frames if arch else 64,
        "keypoint_set": arch.keypoint_set if arch else "video",
        "normalization": "as-published",
        "confidence_threshold": 0.5,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "comparison_only": True,
    }
    if arch:
        config["input"] = arch.input
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def landmark_train_config(rcfg: dict, run: dict, arch: Arch) -> dict:
    """The base config's train block, then arch_train for the architecture, then the run's own
    `train` overrides."""
    return {
        **rcfg["base"]["train"],
        "amp": rcfg["base"]["train"]["amp"] and arch.amp,
        **(rcfg.get("arch_train") or {}).get(run["arch"], {}),
        **run.get("train", {}),
    }


def train_landmarks(rcfg: dict, args, device, data_dir: Path, arts: Path) -> Path:
    run, base = rcfg["runs"][args.run], rcfg["base"]
    arch = landmark_arch(run["arch"])
    seed = int(base.get("seed", 0))
    seed_everything(seed)
    tc = landmark_train_config(rcfg, run, arch)
    if args.epochs is not None:
        tc["epochs"] = args.epochs
    vocab_path = CONFIGS_DIR / base["data"]["vocab"]
    entries = load_vocab(vocab_path)
    g2l = gloss_to_label(entries)
    splits = data_dir / base["data"]["splits_dir"]
    lm_dir = data_dir / base["data"]["landmarks_dir"]
    train_items = _limit(build_items(read_split(splits / "train.csv"), lm_dir, g2l)[0], args.limit)
    val_items = _limit(build_items(read_split(splits / "val.csv"), lm_dir, g2l)[0], args.limit)
    vid = base.get("augment_video") or {}
    train_ds = RetrainDataset(
        train_items,
        arch,
        Augment.from_config(base.get("augment"), seed=seed),
        [data_dir / d for d in vid.get("landmarks_dirs") or []],
        float(vid.get("p", 0.0)),
        seed + 1,
    )
    n_alt = sum(len(a) for a in train_ds.alternates)
    print(
        f"train {len(train_ds)} clips ({n_alt} degraded versions); val {len(val_items)}", flush=True
    )
    collate = None if arch.num_frames else pad_collate(arch.pad)
    if "max_frames_per_batch" in tc:
        batching = {
            "batch_sampler": LengthGroupedBatches(
                train_ds.max_lengths(), tc["batch_size"], tc["max_frames_per_batch"], seed
            )
        }
    else:
        batching = {
            "batch_size": tc["batch_size"],
            "shuffle": True,
            "generator": torch.Generator().manual_seed(seed),
            "drop_last": len(train_ds) > tc["batch_size"],
        }
    train_dl = DataLoader(
        train_ds,
        collate_fn=collate,
        **batching,
        pin_memory=device.type == "cuda",
    )
    # Validate exactly as the test split is evaluated: variable-length clips one at a time.
    val_bs = tc["batch_size"] * 2 if arch.num_frames else 1
    val_dl = DataLoader(RetrainDataset(val_items, arch), val_bs, collate_fn=collate)

    model = build_model(run["arch"], run.get("init"), _init_weights(run, arts), len(entries))
    model.to(device)
    if isinstance(model, KaggleNet):  # the notebook's dropout_start_epoch = 15
        model.dropout_start_step = 15 * len(train_dl)
    print(f"{args.run}: {count_params(model) / 1e6:.2f}M params on {device}", flush=True)
    out = _prepare_out(arts, args)
    _write_header(out, rcfg, args.run, tc, entries, vocab_path)

    def val_fn() -> float:
        logits, y = predict_logits(model, val_dl, device)
        return float((logits.argmax(1) == y).mean())

    best = fit(
        model,
        train_dl,
        val_fn,
        tc,
        arch.head,
        "init" in run,
        rcfg["ft_backbone_lr_mult"],
        device,
        out / "train_log.jsonl",
    )
    export(model, next(iter(val_dl))[0], out / "model.pt")
    _write_config(out, args.model_id or args.run, run["arch"], arch)
    print(f"best val top-1 {best:.4f}; wrote {out}", flush=True)
    return out


def eval_landmarks(out: Path, args, data_dir: Path) -> None:
    print("calibrating on clean val", flush=True)
    calibrate(out, data_dir, device=args.device)
    ev_args = ["--model-dir", str(out), "--condition", "clean=landmarks/asl_citizen/clean"]
    if not args.limit:  # a smoke test only evaluates clean
        ev_args.append("--degradations")
    ev_args += [
        "--select-threshold",
        str(TARGET_PRECISION),
        "--write-threshold",
        "--device",
        args.device,
    ]
    ev.main(ev_args)


def train_video(rcfg: dict, args, device, data_dir: Path, arts: Path) -> Path:
    run, base = rcfg["runs"][args.run], rcfg["base"]
    seed = int(base.get("seed", 0))
    seed_everything(seed)
    tc = {**rcfg["i3d_train"]}
    if args.epochs is not None:
        tc["epochs"] = args.epochs
    vocab_path = CONFIGS_DIR / base["data"]["vocab"]
    entries = load_vocab(vocab_path)
    g2l = gloss_to_label(entries)
    splits = data_dir / base["data"]["splits_dir"]
    vid = base["augment_video"]
    cond_dirs = [(Path(d).name, data_dir / d) for d in vid["landmarks_dirs"]]
    train_items = _limit(
        video_items(read_split(splits / "train.csv"), g2l, data_dir, cond_dirs), args.limit
    )
    val_items = _limit(video_items(read_split(splits / "val.csv"), g2l, data_dir, []), args.limit)
    missing = [
        f"{c}/{it[1]}"
        for it in train_items
        for c in it[3]
        if not saved_video(data_dir, c, it[1]).is_file()
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} saved videos missing, e.g. {missing[0]}; run degrade_videos"
        )
    degradations = load_conditions()
    loader_kw = dict(
        num_workers=tc["num_workers"],
        persistent_workers=tc["num_workers"] > 0,
        worker_init_fn=_video_worker_init if tc["num_workers"] else None,
        prefetch_factor=tc["prefetch_factor"] if tc["num_workers"] else None,
    )
    train_ds = VideoDataset(
        train_items, {}, True, float(vid["p"]), seed=seed + 1, saved_root=data_dir
    )
    train_dl = DataLoader(
        train_ds,
        tc["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
        **loader_kw,
    )
    val_dl = DataLoader(
        VideoDataset(val_items, degradations, False), tc["val_batch_size"], **loader_kw
    )
    print(f"train {len(train_ds)} clips; val {len(val_items)}", flush=True)

    model = build_model("i3d", run.get("init"), _init_weights(run, arts), len(entries)).to(device)
    print(f"{args.run}: {count_params(model) / 1e6:.2f}M params on {device}", flush=True)
    out = _prepare_out(arts, args)
    _write_header(out, rcfg, args.run, tc, entries, vocab_path)

    def val_fn() -> float:
        logits, y = predict_logits(model, val_dl, device)
        return float((logits.argmax(1) == y).mean())

    best = fit(
        model,
        train_dl,
        val_fn,
        tc,
        "net.logits",
        "init" in run,
        rcfg["ft_backbone_lr_mult"],
        device,
        out / "train_log.jsonl",
    )
    export(model, torch.zeros(1, 3, 64, 224, 224), out / "model.pt")
    _write_config(out, args.model_id or args.run, "i3d", None)
    print(f"best val top-1 {best:.4f}; wrote {out}", flush=True)
    return out


def _video_loader(items, degradations, cond: str, tc: dict) -> DataLoader:
    return DataLoader(
        VideoDataset(items, degradations, False, condition=cond),
        tc["val_batch_size"],
        num_workers=tc["num_workers"],
        worker_init_fn=_video_worker_init if tc["num_workers"] else None,
        prefetch_factor=tc["prefetch_factor"] if tc["num_workers"] else None,
    )


def eval_video(out: Path, rcfg: dict, args, data_dir: Path, arts: Path) -> None:
    device = pick_device(args.device)
    model_id = args.model_id or args.run
    entries = load_vocab(out / "vocab.json")
    g2l = gloss_to_label(entries)
    splits = data_dir / rcfg["base"]["data"]["splits_dir"]
    degradations = load_conditions()
    tc = rcfg["i3d_train"]
    model = torch.jit.load(str(out / "model.pt"), map_location=device).eval()

    val_items = _limit(video_items(read_split(splits / "val.csv"), g2l, data_dir, []), args.limit)
    logits, y = predict_logits(model, _video_loader(val_items, degradations, "clean", tc), device)
    t = fit_temperature(logits, y)
    report = {
        "temperature": t,
        "fitted_on": "asl_citizen/splits/val.csv (clean video)",
        "val_clips": len(y),
        "before": {"nll": nll(logits, y)},
        "after": {"nll": nll(logits, y, t)},
        "fitted_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    bake_temperature(out, out / "model.pt", t, report)
    probs = torch.softmax(torch.from_numpy(logits) / t, 1).numpy()
    tau, prec, cov = ev.select_threshold(
        probs.max(1), ev.topk_correct(probs, y, 1), TARGET_PRECISION
    )
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    cfg["confidence_threshold"] = tau
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", "utf-8")
    tau_note = (
        f"tau = {tau:.4f} selected on val (n={len(y)}) for precision >= {TARGET_PRECISION}: "
        f"val precision {prec:.4f}, coverage {cov:.4f}"
    )

    model = torch.jit.load(str(out / "model.pt"), map_location=device).eval()
    items = _limit(video_items(read_split(splits / "test.csv"), g2l, data_dir, []), args.limit)
    rows = []
    for cond in VIDEO_CONDITIONS:
        lm_dir = data_dir / "landmarks/asl_citizen" / cond
        sub = [it for it in items if (lm_dir / f"{it[1]}.npz").is_file()]
        scored, y = predict_logits(model, _video_loader(sub, degradations, cond, tc), device)
        probs = torch.softmax(torch.from_numpy(scored), 1).numpy()
        row = bl.make_row(cond, probs, y, [it[1] for it in sub], len(items) - len(sub))
        accepted = probs.max(1) >= tau
        correct = ev.topk_correct(probs, y, 1)
        row["coverage"] = float(accepted.mean())
        row["selective_acc"] = float(correct[accepted].mean()) if accepted.any() else float("nan")
        rows.append(row)
        print(f"{cond}: n={len(y)} top-1 {row['top1']:.4f}", flush=True)
    bl.add_deltas(rows, "clean")
    ev_out = arts / "eval" / model_id
    ev_out.mkdir(parents=True, exist_ok=True)
    ev.write_tables(ev_out, model_id, rows, tau_note, "clean")
    print((ev_out / "results.md").read_text(encoding="utf-8"), flush=True)


def load_rcfg(path: Path = RETRAIN_CONFIG) -> dict:
    rcfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    rcfg["base"] = yaml.safe_load((path.parent / rcfg["base_config"]).read_text(encoding="utf-8"))
    return rcfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="train/val/test subset (smoke test)")
    p.add_argument("--model-id", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--skip-train", action="store_true", help="only evaluate an existing model")
    a = p.parse_args(argv)

    rcfg = load_rcfg()
    data_dir, arts = data_root(), artifacts_root()
    device = pick_device(a.device)
    video = rcfg["runs"][a.run]["arch"] == "i3d"
    train_fn = train_video if video else train_landmarks
    out = (
        arts / "models" / (a.model_id or a.run)
        if a.skip_train
        else train_fn(rcfg, a, device, data_dir, arts)
    )
    if video:
        eval_video(out, rcfg, a, data_dir, arts)
    else:
        eval_landmarks(out, a, data_dir)


if __name__ == "__main__":
    main()
