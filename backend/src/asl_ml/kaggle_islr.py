"""PyTorch rebuild of the Kaggle ISLR 1st-place model (hoyso48, MIT License; 1D-CNN + Transformer),
from github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution.

Used only for the from-scratch / fine-tuned comparison retrains (asl_ml.retrain). The released
model is a TFLite average of three dim-192 networks; fine-tuning starts from member 0's weights.
Verify the conversion against the TFLite model (clean val clips, no training data needed):

    uv run --group baselines python -m asl_ml.kaggle_islr --clips 30

Input (T, 708) from kaggle_input: 118 points x (x, y) x (position, dx, dx2), padded with PAD.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from asl_ml.landmarks import Landmarks

MAX_LEN = 384
PAD = -100.0
CENTER = 17  # the face point the notebook centers on
NUM_POINTS_CHANNELS = 708

NOSE = [1, 2, 98, 327]
# fmt: off
LIP = [0, 61, 185, 40, 39, 37, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
       78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
REYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
LEYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
# fmt: on
POINTS = LIP + list(range(468, 489)) + list(range(522, 543)) + NOSE + REYE + LEYE


def _nanmean(x: np.ndarray, axis) -> np.ndarray:
    valid = ~np.isnan(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(x).sum(axis=axis) / valid.sum(axis=axis)


def kaggle_input(lm: Landmarks) -> np.ndarray:
    """Port of the notebook's Preprocess layer -> (T, 708) float32. Each coordinate channel is
    normalized on its own, so z (which the model drops) cannot affect x and y."""
    xy = lm.xyz[:, :, :2].astype(np.float32)
    mean = _nanmean(xy[:, [CENTER]], axis=(0, 1))
    mean = np.where(np.isnan(mean), 0.5, mean)
    x = xy[:, POINTS]
    with np.errstate(invalid="ignore", divide="ignore"):
        std = np.sqrt(_nanmean((x - mean) ** 2, axis=(0, 1)))
        x = ((x - mean) / std)[:MAX_LEN]
    t = len(x)
    dx = np.zeros_like(x)
    dx2 = np.zeros_like(x)
    if t > 1:
        dx[:-1] = x[1:] - x[:-1]
    if t > 2:
        dx2[:-2] = x[2:] - x[:-2]
    out = np.concatenate([a.reshape(t, -1) for a in (x, dx, dx2)], axis=-1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _drop_sample(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Keras Dropout(p, noise_shape=(None, 1, 1)) on (B, T, C)."""
    return x * F.dropout(torch.ones_like(x[:, :1, :1]), p, training)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class _BN(nn.Module):
    """Keras BatchNormalization(momentum=0.95) on (B, T, C), over unmasked frames only."""

    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(channels, momentum=0.05, eps=1e-3)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[mask] = self.bn(x[mask])
        return out


class _ECA(nn.Module):
    def __init__(self, kernel_size: int = 5):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.conv(_masked_mean(x, mask).unsqueeze(1)))
        return x * w


class _ConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 17, drop: float = 0.2):
        super().__init__()
        expand = dim * 2
        self.expand = nn.Linear(dim, expand)
        self.pad = kernel_size - 1
        self.dw = nn.Conv1d(expand, expand, kernel_size, groups=expand, bias=False)
        self.bn = _BN(expand)
        self.eca = _ECA()
        self.project = nn.Linear(expand, dim)
        self.drop = drop

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = _swish(self.expand(x)).transpose(1, 2)
        y = self.dw(F.pad(y, (self.pad, 0))).transpose(1, 2)
        y = self.project(self.eca(self.bn(y, mask), mask))
        return x + _drop_sample(y, self.drop, self.training)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, drop: float = 0.2):
        super().__init__()
        self.dim, self.heads, self.scale = dim, heads, dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = drop

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        qkv = self.qkv(x).reshape(b, t, self.heads, 3 * self.dim // self.heads).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.masked_fill(~mask[:, None, None, :], -1e4)
        attn = F.dropout(attn.softmax(-1), self.drop, self.training)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, t, self.dim))


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, expand: int = 2, drop: float = 0.2):
        super().__init__()
        self.bn1 = _BN(dim)
        self.attn = _Attention(dim)
        self.bn2 = _BN(dim)
        self.mlp1 = nn.Linear(dim, dim * expand, bias=False)
        self.mlp2 = nn.Linear(dim * expand, dim, bias=False)
        self.drop = drop

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + _drop_sample(self.attn(self.bn1(x, mask), mask), self.drop, self.training)
        y = self.mlp2(_swish(self.mlp1(self.bn2(x, mask))))
        return x + _drop_sample(y, self.drop, self.training)


class KaggleNet(nn.Module):
    """One member of the ensemble: get_model(dim=192) in the notebook. Input (B, T, 708)."""

    def __init__(self, num_classes: int, dim: int = 192):
        super().__init__()
        self.stem = nn.Linear(NUM_POINTS_CHANNELS, dim, bias=False)
        self.stem_bn = _BN(dim)
        self.blocks = nn.ModuleList(
            [
                layer
                for _ in range(2)
                for layer in (
                    _ConvBlock(dim),
                    _ConvBlock(dim),
                    _ConvBlock(dim),
                    _TransformerBlock(dim),
                )
            ]
        )
        self.top = nn.Linear(dim, dim * 2)
        self.classifier = nn.Linear(dim * 2, num_classes)
        # The notebook's LateDropout: no dropout at the head until this many training steps.
        self.dropout_start_step = 0
        self.steps = 0
        for m in self.modules():
            if isinstance(m, nn.Linear | nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != PAD).any(-1)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        x = self.stem_bn(self.stem(x), mask)
        for block in self.blocks:
            x = block(x, mask)
        x = _masked_mean(self.top(x), mask)
        if self.training:
            self.steps += 1
            if self.steps > self.dropout_start_step:
                x = F.dropout(x, 0.8, True)
        return self.classifier(x)


# --- TFLite weights -----------------------------------------------------------------------------


def _set(param: torch.Tensor, value: np.ndarray) -> None:
    value = torch.from_numpy(np.array(value, np.float32))
    if param.shape != value.shape:
        raise ValueError(f"shape mismatch: {tuple(param.shape)} vs {tuple(value.shape)}")
    param.data.copy_(value)


def _set_bn(bn: nn.BatchNorm1d, scale: np.ndarray, offset: np.ndarray) -> None:
    """TFLite folds BN to x * scale + offset. Recover running mean/var assuming |gamma|=1, beta=0
    (gamma can be negative), which reproduces the same eval-mode output exactly; in train mode
    the layer starts as plain BN. A scale of exactly 0 becomes gamma=0, beta=offset."""
    zero = scale == 0
    safe = np.where(zero, 1.0, scale)
    _set(bn.weight, np.where(zero, 0.0, np.sign(scale)))
    _set(bn.bias, np.where(zero, offset, 0.0))
    _set(bn.running_var, 1.0 / safe**2 - bn.eps)
    _set(bn.running_mean, np.where(zero, 0.0, -offset / safe))


def load_tflite_member(net: KaggleNet, path: Path, member: int) -> None:
    """Copy member 0/1/2 of the released TFLite ensemble into net (a 250-class KaggleNet)."""
    from ai_edge_litert.interpreter import Interpreter

    prefix = ("model", "model_1", "model_2")[member]
    interp = Interpreter(model_path=str(path), experimental_preserve_all_tensors=True)
    interp.get_signature_runner()(inputs=np.ones((3, 543, 3), np.float32))
    names = {d["index"]: d["name"] for d in interp.get_tensor_details()}

    ops = interp._get_ops_details()
    # Weights are float16 constants behind DEQUANTIZE ops (the delegate leaves those outputs empty).
    source = {op["outputs"][0]: op["inputs"][0] for op in ops if op["op_name"] == "DEQUANTIZE"}

    def arg(op, i):
        return interp.get_tensor(source.get(op["inputs"][i], op["inputs"][i])).astype(np.float32)

    fc, bias, bn_mul, bn_sub, depthwise, eca = [], [], [], [], [], []
    for op in ops:
        name = op["op_name"]
        inputs = [names.get(i, "") for i in op["inputs"]]
        # inputs[1] is the op's weight / constant; the all-zero conv bias is shared across members.
        if len(inputs) < 2 or not inputs[1].startswith(prefix + "/"):
            continue
        if name == "FULLY_CONNECTED":
            fc.append(op)
        elif name == "DEPTHWISE_CONV_2D":
            depthwise.append(op)
        elif name == "CONV_2D":
            eca.append(op)
        elif name == "ADD" and "BiasAdd/ReadVariableOp" in inputs[1]:
            bias.append(arg(op, 1))
        elif name == "MUL" and inputs[1].endswith("batchnorm/mul1"):
            bn_mul.append(arg(op, 1))
        elif name == "ADD" and inputs[1].endswith("batchnorm/sub1"):
            bn_sub.append(arg(op, 1))
    fc, bias, depthwise, eca = iter(fc), iter(bias), iter(depthwise), iter(eca)
    bn_mul, bn_sub = iter(bn_mul), iter(bn_sub)

    def next_bn(bn):
        _set_bn(bn.bn, next(bn_mul), next(bn_sub))

    _set(net.stem.weight, arg(next(fc), 1))
    next_bn(net.stem_bn)
    for block in net.blocks:
        if isinstance(block, _ConvBlock):
            _set(block.expand.weight, arg(next(fc), 1))
            _set(block.expand.bias, next(bias))
            dw = arg(next(depthwise), 1)  # (1, 1, 17, 384) -> (384, 1, 17)
            _set(block.dw.weight, np.moveaxis(dw[0], -1, 0))
            next_bn(block.bn)
            _set(block.eca.conv.weight, arg(next(eca), 1).squeeze(-1))  # (1, 1, 5)
            _set(block.project.weight, arg(next(fc), 1))
            _set(block.project.bias, next(bias))
        else:
            next_bn(block.bn1)
            _set(block.attn.qkv.weight, arg(next(fc), 1))
            _set(block.attn.proj.weight, arg(next(fc), 1))
            next_bn(block.bn2)
            _set(block.mlp1.weight, arg(next(fc), 1))
            _set(block.mlp2.weight, arg(next(fc), 1))
    _set(net.top.weight, arg(next(fc), 1))
    _set(net.top.bias, next(bias))
    op = next(fc)
    _set(net.classifier.weight, arg(op, 1))
    _set(net.classifier.bias, arg(op, 2))


def main(argv=None) -> None:
    from asl_ml.baselines import VOCAB, KaggleISLR
    from asl_ml.data import (
        artifacts_root,
        build_items,
        data_root,
        gloss_to_label,
        load_vocab,
        read_split,
    )
    from asl_ml.landmarks import load_npz

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--clips", type=int, default=30)
    a = p.parse_args(argv)
    tflite = artifacts_root() / "external" / "kaggle-islr-1st"
    root = data_root()
    items, _ = build_items(
        read_split(root / "asl_citizen/splits/val.csv"),
        root / "landmarks/asl_citizen/clean",
        gloss_to_label(load_vocab(VOCAB)),
    )
    release = KaggleISLR(tflite, "cpu")
    nets = []
    for m in range(3):
        net = KaggleNet(250).eval()
        load_tflite_member(net, tflite / "model.tflite", m)
        nets.append(net)

    max_diff, agree = 0.0, 0
    n = min(a.clips, len(items))
    for it in items[:: max(1, len(items) // n)][:n]:
        lm = load_npz(it.path)[0]
        ref = release(lm)
        x = torch.from_numpy(kaggle_input(lm))[None]
        with torch.no_grad():
            ours = torch.stack([net(x)[0] for net in nets]).mean(0).numpy()
        max_diff = max(max_diff, float(np.abs(ours - ref).max()))
        agree += int(ours.argmax() == ref.argmax())
    print(f"{n} val clips: max |rebuilt - TFLite| logit {max_diff:.5f}; same top-1 {agree}/{n}")


if __name__ == "__main__":
    main()
