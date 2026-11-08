"""Pose classifiers. Input (B, T, K, 2) float32, output logits (B, num_classes).

ST-GCN is adapted from microsoft/ASL-citizen-code (ST-GCN/architecture/{st_gcn,graph_utils,fc}.py),
itself from OpenHands / the original ST-GCN (Yan et al., 2018).
    MIT License, Copyright (c) Microsoft Corporation.
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software
    and associated documentation files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions: The above copyright
    notice and this permission notice shall be included in all copies or substantial portions of
    the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
Changes: input layout (B, T, K, 2), float32, graph built from configs/keypoint_sets.yaml, block
widths configurable, TorchScript-friendly residuals, FC head inlined.
"""

import math

import numpy as np
import torch
from torch import nn

from asl_ml.preprocess import KeypointSet

# --- ST-GCN -------------------------------------------------------------------------------


def _normalize_digraph(a: np.ndarray) -> np.ndarray:
    deg = a.sum(0)
    dn = np.diag(np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0))
    return a @ dn


def spatial_partition_adjacency(num_nodes: int, center: int, inward_edges) -> np.ndarray:
    """ST-GCN 'spatial' partitioning with max_hop=1, as GraphWithPartition in ASL Citizen's code.
    Returns (3, V, V):
        A[0]: self-loops; A[1]: edges (j, i) where node j is at the same or a greater hop
        distance from the center than i; A[2]: edges where j is closer to the center."""
    neighbor = np.zeros((num_nodes, num_nodes), bool)
    for i, j in inward_edges:
        neighbor[i, j] = neighbor[j, i] = True
    # Distance to the center as the original computes it: with max_hop=1 its hop matrix is
    # inf beyond one hop, so every node not adjacent to the center counts as "equally far".
    # Kept as-is so the graph matches the published baseline.
    dist = np.where(neighbor[center], 1.0, np.inf)
    dist[center] = 0
    norm = _normalize_digraph((neighbor | np.eye(num_nodes, dtype=bool)).astype(float))
    a = np.zeros((3, num_nodes, num_nodes))
    a[0] = np.diag(np.diag(norm))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if neighbor[j, i]:
                a[1 if dist[j] >= dist[i] else 2, j, i] = norm[j, i]
    return a


class _GraphConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(cin, cout * k, kernel_size=1)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        n, kc, t, v = x.shape
        x = x.view(n, self.k, kc // self.k, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, a).contiguous()


class _STGCNBlock(nn.Module):
    def __init__(self, cin, cout, k, t_kernel=9, stride=1, dropout=0.0, residual=True):
        super().__init__()
        pad = (t_kernel - 1) // 2
        self.gcn = _GraphConv(cin, cout, k)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (t_kernel, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(cout),
            nn.Dropout(dropout),
        )
        self.use_residual = residual
        if residual and (cin != cout or stride != 1):
            self.residual = nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, stride=(stride, 1)), nn.BatchNorm2d(cout)
            )
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        y = self.tcn(self.gcn(x, a))
        if self.use_residual:
            y = y + self.residual(x)
        return self.relu(y)


# (out_channels, temporal stride) per block, as in ASL Citizen's ST-GCN.
STGCN_BLOCKS = [
    (64, 1),
    (64, 1),
    (64, 1),
    (64, 1),
    (128, 2),
    (128, 1),
    (128, 1),
    (256, 2),
    (256, 1),
    (256, 1),
]


class STGCN(nn.Module):
    def __init__(
        self,
        kps: KeypointSet,
        num_classes: int,
        dropout: float = 0.0,
        head_dropout: float = 0.05,
        width_mult: float = 1.0,
    ):
        super().__init__()
        if kps.inward_edges is None or kps.center is None:
            raise ValueError(f"keypoint_set {kps.name!r} has no graph (center/inward_edges)")
        a = spatial_partition_adjacency(kps.size, kps.center, kps.inward_edges)
        self.register_buffer("A", torch.tensor(a, dtype=torch.float32))
        v = kps.size
        self.data_bn = nn.BatchNorm1d(2 * v)
        blocks, cin = [], 2
        for i, (c, stride) in enumerate(STGCN_BLOCKS):
            cout = max(8, int(c * width_mult))
            blocks.append(
                _STGCNBlock(
                    cin,
                    cout,
                    a.shape[0],
                    stride=stride,
                    dropout=0.0 if i == 0 else dropout,
                    residual=i > 0,
                )
            )
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.edge_importance = nn.ParameterList(
            [nn.Parameter(torch.ones_like(self.A)) for _ in blocks]
        )
        self.dropout = nn.Dropout(head_dropout)
        self.fc = nn.Linear(cin, num_classes)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2.0 / num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, v, c = x.shape
        x = x.permute(0, 2, 3, 1).reshape(n, v * c, t)  # (N, V*C, T)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()  # (N, C, T, V)
        for block, importance in zip(self.blocks, self.edge_importance, strict=True):
            x = block(x, self.A * importance)
        x = x.mean(dim=(2, 3))
        return self.fc(self.dropout(x))


# --- Pose transformer ---------------------------------------------------------------------


class PoseTransformer(nn.Module):
    """Per-frame keypoint embedding -> Transformer encoder over time -> mean pool -> linear.
    Defaults (d_model 256, 4 layers, ff 1024) are ~3.3M parameters for 89 keypoints."""

    def __init__(
        self,
        kps: KeypointSet,
        num_classes: int,
        num_frames: int,
        d_model: int = 256,
        layers: int = 4,
        heads: int = 4,
        ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(kps.size * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos = nn.Parameter(torch.zeros(1, num_frames, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, v, c = x.shape
        h = self.embed(x.reshape(n, t, v * c)) + self.pos[:, :t]
        h = self.norm(self.encoder(h))
        return self.head(h.mean(dim=1))


def build_model(
    architecture: str,
    kps: KeypointSet,
    num_classes: int,
    num_frames: int,
    params: dict | None = None,
) -> nn.Module:
    params = params or {}
    if architecture == "stgcn":
        return STGCN(kps, num_classes, **params)
    if architecture == "transformer":
        return PoseTransformer(kps, num_classes, num_frames, **params)
    raise ValueError(f"unknown architecture {architecture!r} (stgcn | transformer)")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def export_torchscript(model: nn.Module, num_frames: int, num_keypoints: int, path) -> None:
    """Trace on CPU in eval mode and save. Batch size stays dynamic."""
    model = model.to("cpu").eval()
    example = torch.zeros(2, num_frames, num_keypoints, 2)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    traced.save(str(path))
