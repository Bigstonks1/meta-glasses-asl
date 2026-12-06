"""Train a pose classifier from a YAML config; write a model artifact (AGENTS.md "Model artifact").

    uv run python -m asl_ml.train --config configs/train_stgcn.yaml
    uv run python -m asl_ml.train --config ... --data-root /scratch/asl \\
        --artifacts-root ./artifacts --device cuda --epochs 5 --model-id my-run

Data paths in the config are relative to the data root (ASL_DATA_ROOT or --data-root); the vocab
path is relative to the config file. Uses the official signer-disjoint ASL Citizen splits: trains
on train.csv, keeps the checkpoint with the best val top-1. Never touches test.csv.
Writes <artifacts>/models/<model_id>/{model.pt, labels.json, config.json} plus train_config.yaml,
vocab.json and train_log.jsonl. Optional config keys: fill (preprocess.finalize, copied to
config.json) and aspect_ref ("4:3": degraded caches that record frame_size get that frame shape,
as the server's ASL_ASPECT_REF does; copied to config.json).
"""

import argparse
import copy
import json
import random
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from asl_ml.augment import Augment
from asl_ml.data import (
    LandmarkDataset,
    artifacts_root,
    build_items,
    data_root,
    gloss_to_label,
    labels_json,
    load_vocab,
    read_split,
)
from asl_ml.models import build_model, count_params, export_torchscript
from asl_ml.preprocess import load_keypoint_set, parse_aspect

TRAIN_DEFAULTS = dict(
    epochs=100,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-4,
    label_smoothing=0.0,
    amp=True,
    num_workers=0,
)


def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _worker_init(_):
    # Give each DataLoader worker its own augmentation stream (torch seeds workers per epoch).
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32 + 1)
    if info.dataset.augment is not None:
        info.dataset.augment.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def check_signer_disjoint(splits: dict[str, list]) -> None:
    signers = {name: {c.signer for c in clips} for name, clips in splits.items()}
    names = list(signers)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if overlap := signers[a] & signers[b]:
                raise ValueError(f"signers in both {a} and {b}: {sorted(overlap)[:5]}")


@torch.no_grad()
def evaluate_top1(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += int((pred == y).sum())
        total += len(y)
    return correct / max(total, 1)


def train(
    cfg: dict,
    config_dir: Path,
    data_dir: Path,
    out_root: Path,
    device: torch.device,
    overwrite: bool = False,
) -> Path:
    seed = int(cfg.get("seed", 0))
    seed_everything(seed)
    tc = {**TRAIN_DEFAULTS, **(cfg.get("train") or {})}
    kps = load_keypoint_set(cfg["keypoint_set"])
    num_frames, norm = int(cfg["num_frames"]), cfg["normalization"]
    fill = cfg.get("fill", "zero")
    aspect_ref = parse_aspect(cfg["aspect_ref"]) if cfg.get("aspect_ref") else None

    vocab_path = config_dir / cfg["data"]["vocab"]
    entries = load_vocab(vocab_path)
    g2l = gloss_to_label(entries)
    splits_dir = data_dir / cfg["data"]["splits_dir"]
    landmarks_dir = data_dir / cfg["data"]["landmarks_dir"]
    splits = {
        s: read_split(splits_dir / f"{s}.csv")
        for s in ("train", "val", "test")
        if (splits_dir / f"{s}.csv").is_file()
    }
    check_signer_disjoint(splits)
    datasets = {}
    for s in ("train", "val"):
        items, missing = build_items(splits[s], landmarks_dir, g2l)
        print(f"{s}: {len(items)} clips ({missing} in vocab but without landmarks)", flush=True)
        if not items:
            raise SystemExit(f"no {s} clips with landmarks under {landmarks_dir}")
        aug = Augment.from_config(cfg.get("augment"), seed=seed) if s == "train" else None
        # E3 video-level augmentation: degraded landmark caches of the TRAIN clips only.
        vid = (cfg.get("augment_video") or {}) if s == "train" else {}
        alt_dirs = [data_dir / d for d in vid.get("landmarks_dirs") or []]
        datasets[s] = LandmarkDataset(
            items,
            kps,
            norm,
            num_frames,
            augment=aug,
            alternate_dirs=alt_dirs,
            p_alternate=float(vid.get("p", 0.0)),
            seed=seed + 1,
            aspect_ref=aspect_ref,
            fill=fill,
        )
        if alt_dirs:
            n_alt = sum(len(a) for a in datasets[s].alternates)
            print(f"{s}: {n_alt} degraded versions from {len(alt_dirs)} dirs", flush=True)

    g = torch.Generator().manual_seed(seed)
    # Workers (spawned on Windows) each get a copy of the in-memory dataset (~2.5 GB for the full
    # ASL Citizen train split) and stay alive across epochs. Data loading in the main process was
    # the bottleneck on the full vocabulary: ~216 s/epoch with 0 workers vs ~12 s with 2.
    loader_kw = dict(
        num_workers=tc["num_workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init if tc["num_workers"] else None,
        persistent_workers=bool(tc["num_workers"]),
    )
    train_dl = DataLoader(
        datasets["train"],
        tc["batch_size"],
        shuffle=True,
        generator=g,
        drop_last=len(datasets["train"]) > tc["batch_size"],
        **loader_kw,
    )
    # Val loads in the main process: worker copies of it cost ~1.1 GB each on the full vocabulary
    # for little speed (no augmentation, one pass per epoch).
    val_dl = DataLoader(datasets["val"], tc["batch_size"] * 2, pin_memory=device.type == "cuda")

    model = build_model(cfg["architecture"], kps, len(entries), num_frames, cfg.get("model"))
    model.to(device)
    print(f"{cfg['architecture']}: {count_params(model) / 1e6:.2f}M params on {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = out_root / "models" / cfg["model_id"]
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"{out} exists; pick another model_id or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out / "labels.json").write_text(
        json.dumps(labels_json(entries), indent=1) + "\n", encoding="utf-8"
    )
    # The full vocab (with merged ASL Citizen variants) travels with the model, for evaluation.
    shutil.copyfile(vocab_path, out / "vocab.json")
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")

    best, best_state = -1.0, None
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, total_loss, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * len(y)
            n += len(y)
        sched.step()
        val_top1 = evaluate_top1(model, val_dl, device)
        rec = {
            "epoch": epoch,
            "train_loss": total_loss / max(n, 1),
            "val_top1": val_top1,
            "lr": sched.get_last_lr()[0],
            "seconds": round(time.time() - t0, 2),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if val_top1 > best:
            best, best_state = val_top1, copy.deepcopy(model.state_dict())
    log.close()

    model.load_state_dict(best_state)
    export_torchscript(model, num_frames, kps.size, out / "model.pt")
    config = {
        "model_id": cfg["model_id"],
        "architecture": cfg["architecture"],
        "num_frames": num_frames,
        "keypoint_set": cfg["keypoint_set"],
        "normalization": norm,
        "confidence_threshold": float(cfg.get("confidence_threshold", 0.5)),
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **({"fill": fill} if fill != "zero" else {}),
        **({"aspect_ref": cfg["aspect_ref"]} if aspect_ref else {}),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"best val top-1 {best:.4f}; wrote {out}", flush=True)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None, help="default: ASL_DATA_ROOT or data/")
    p.add_argument(
        "--artifacts-root",
        type=Path,
        default=None,
        help="default: ASL_ARTIFACTS_ROOT or artifacts/",
    )
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    p.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    p.add_argument("--model-id", default=None, help="override model_id")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = a.epochs
    if a.model_id:
        cfg["model_id"] = a.model_id
    train(
        cfg,
        a.config.resolve().parent,
        data_root(a.data_root),
        artifacts_root(a.artifacts_root),
        pick_device(a.device),
        a.overwrite,
    )


if __name__ == "__main__":
    main()
