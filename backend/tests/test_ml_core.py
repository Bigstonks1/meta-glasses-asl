"""asl_ml unit tests on synthetic arrays and CSVs (never dataset files)."""

import numpy as np
import pytest
import torch

from asl_ml import landmarks
from asl_ml.augment import Augment
from asl_ml.data import build_items, gloss_to_label, read_split
from asl_ml.landmarks import part_slice
from asl_ml.models import build_model, export_torchscript, spatial_partition_adjacency
from asl_ml.preprocess import load_keypoint_set, normalize, preprocess, resample
from asl_ml.synthetic import synth_clip
from asl_ml.train import check_signer_disjoint


def test_keypoint_sets():
    oh = load_keypoint_set("openhands27")
    assert oh.size == 27 and oh.center == 0 and len(oh.inward_edges) == 26
    assert max(max(e) for e in oh.inward_edges) == 26
    hpl = load_keypoint_set("hands_pose_lips")
    assert hpl.size == 89
    assert list(hpl.groups["left_hand"]) == list(range(21))
    with pytest.raises(KeyError):
        load_keypoint_set("nope")


def test_landmarks_roundtrip_and_from_frames(tmp_path):
    lm = synth_clip(1, np.random.default_rng(0), t=10)
    landmarks.save_npz(tmp_path / "c.npz", lm, 30.0)
    back, fps = landmarks.load_npz(tmp_path / "c.npz")
    assert fps == 30.0 and np.array_equal(back.xyz, lm.xyz, equal_nan=True)
    frames = [{"t_ms": 0, "pose": [[0.1, 0.2, 0.0, 0.9]] * 33, "right_hand": [[0.5, 0.5, 0]] * 21}]
    got = landmarks.from_frames(frames)
    assert got.xyz.shape == (1, 543, 3) and got.pose_visibility[0, 0] == pytest.approx(0.9)
    assert np.isnan(got.xyz[0, part_slice("left_hand")]).all()
    assert got.hands_detected().tolist() == [True]


def test_shoulder_normalization_centers_and_scales():
    lm = synth_clip(0, np.random.default_rng(0), t=8)
    xy = normalize(lm.xyz[:, :, :2], "shoulder")
    pose = part_slice("pose").start
    mid = (xy[:, pose + 11] + xy[:, pose + 12]) / 2
    width = np.linalg.norm(xy[:, pose + 11] - xy[:, pose + 12], axis=-1)
    assert np.abs(mid.mean(0)).max() < 1e-5
    assert width.mean() == pytest.approx(1.0, abs=1e-4)
    # No pose at all: falls back to centering, no NaN explosion
    empty = landmarks.empty(4)
    assert np.isnan(normalize(empty.xyz[:, :, :2], "shoulder")).all()


def test_preprocess_shape_and_missing_to_zero():
    kps = load_keypoint_set("hands_pose_lips")
    lm = synth_clip(0, np.random.default_rng(0), t=40)  # left hand missing for even labels
    x = preprocess(lm, kps, "shoulder", 16)
    assert x.shape == (16, 89, 2) and x.dtype == np.float32
    assert not np.isnan(x).any()
    assert (x[:, kps.groups["left_hand"]] == 0).all()


def test_resample_up_and_down():
    x = np.arange(10)[:, None]
    assert resample(x, 5).ravel().tolist() == [0, 2, 4, 7, 9]
    assert len(resample(x[:3], 8)) == 8


def test_augment_disabled_and_enabled():
    assert Augment.from_config(None) is None
    assert Augment.from_config({"rotation_deg": 0, "speed": None}) is None
    kps = load_keypoint_set("hands_pose_lips")
    lm = synth_clip(1, np.random.default_rng(0), t=30)
    from asl_ml.preprocess import select

    x = select(lm, kps, "shoulder")
    aug = Augment.from_config(
        {
            "rotation_deg": 10,
            "scale": 0.1,
            "shear": 0.1,
            "jitter": 0.01,
            "speed": [0.8, 1.2],
            "frame_drop": 0.1,
            "hand_dropout": 1.0,
        },
        seed=0,
    )
    y = aug(x, kps)
    assert y.shape[1:] == x.shape[1:] and 2 <= len(y) <= 40
    assert np.isnan(y[:, kps.groups["right_hand"]]).all()  # hand_dropout=1 removes both hands
    assert not np.isnan(y[:, kps.groups["pose"]]).any()


def test_stgcn_graph_partition():
    oh = load_keypoint_set("openhands27")
    a = spatial_partition_adjacency(oh.size, oh.center, oh.inward_edges)
    assert a.shape == (3, 27, 27)
    # columns of the normalized adjacency sum to 1 across the 3 partitions
    assert np.allclose(a.sum(axis=(0, 1)), 1.0)


@pytest.mark.parametrize(
    ("arch", "kset"), [("stgcn", "openhands27"), ("transformer", "hands_pose_lips")]
)
def test_models_forward_and_torchscript(tmp_path, arch, kset):
    kps = load_keypoint_set(kset)
    params = {"width_mult": 0.25} if arch == "stgcn" else {"d_model": 32, "layers": 1, "ff": 64}
    model = build_model(arch, kps, 7, 16, params).eval()
    x = torch.randn(3, 16, kps.size, 2)
    assert model(x).shape == (3, 7)
    export_torchscript(model, 16, kps.size, tmp_path / "m.pt")
    ts = torch.jit.load(str(tmp_path / "m.pt"))
    assert torch.allclose(ts(x), model(x), atol=1e-5)
    assert ts(x[:1]).shape == (1, 7)


def test_read_split_robust_columns(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text(
        "﻿ASL-LEX Code, Gloss ,participant_id,VIDEO FILE\n"
        "A_01,SAIL1,P5,1512781787144335-SAIL.mp4\n\n"
        "B_02, APPLE ,P1,videos/15890366051589533-APPLE.mp4\n",
        encoding="utf-8",
    )
    clips = read_split(p)
    assert [(c.signer, c.gloss, c.stem) for c in clips] == [
        ("P5", "SAIL1", "1512781787144335-SAIL"),
        ("P1", "APPLE", "15890366051589533-APPLE"),
    ]
    (tmp_path / "lm").mkdir()
    landmarks.save_npz(tmp_path / "lm/1512781787144335-SAIL.npz", landmarks.empty(2), 30)
    items, missing = build_items(clips, tmp_path / "lm", {"SAIL1": 0, "APPLE": 1})
    assert [i.label for i in items] == [0] and missing == 1


def test_gloss_to_label_merges_variants_and_rejects_duplicates():
    g2l = gloss_to_label([{"id": 0, "gloss": "SAIL1", "asl_citizen_glosses": ["SAIL1", "SAIL2"]}])
    assert g2l == {"SAIL1": 0, "SAIL2": 0}
    with pytest.raises(ValueError):
        gloss_to_label(
            [{"id": 0, "gloss": "A"}, {"id": 1, "gloss": "B", "asl_citizen_glosses": ["A"]}]
        )


def test_signer_overlap_is_rejected():
    from asl_ml.data import Clip

    ok = {"train": [Clip("P1", "a.mp4", "A")], "val": [Clip("P2", "b.mp4", "A")]}
    check_signer_disjoint(ok)
    with pytest.raises(ValueError, match="P1"):
        check_signer_disjoint({**ok, "test": [Clip("P1", "c.mp4", "A")]})


@pytest.mark.parametrize(
    "name",
    [
        "train_stgcn",
        "train_transformer",
        "train_transformer_aug",
        "train_transformer_vidaug",
    ],
)
def test_shipped_train_configs_build(name):
    import yaml

    from asl_ml.models import count_params
    from asl_ml.preprocess import CONFIGS_DIR

    cfg = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    kps = load_keypoint_set(cfg["keypoint_set"])
    model = build_model(cfg["architecture"], kps, 250, cfg["num_frames"], cfg.get("model"))
    assert 2e6 <= count_params(model) <= 6e6
    assert cfg["normalization"] in ("none", "shoulder")
    Augment.from_config(cfg.get("augment"))  # all keys valid


def test_dataset_video_level_alternates(tmp_path):
    from asl_ml.data import Item, LandmarkDataset
    from asl_ml.landmarks import save_npz

    rng = np.random.default_rng(0)
    clean, deg = tmp_path / "clean", tmp_path / "deg"
    for name in ("a", "b"):
        lm = synth_clip(0, rng, t=10)
        save_npz(clean / f"{name}.npz", lm, 30.0)
        if name == "a":  # "b" has no degraded version
            lm.xyz[:, :, 0] += 0.25
            save_npz(deg / f"{name}.npz", lm, 30.0)
    items = [Item(clean / "a.npz", 0, "P1"), Item(clean / "b.npz", 0, "P1")]
    kps = load_keypoint_set("hands_pose_lips")
    plain = LandmarkDataset(items, kps, "none", 10)
    always = LandmarkDataset(items, kps, "none", 10, alternate_dirs=[deg], p_alternate=1.0)
    assert [len(a) for a in always.alternates] == [1, 0]
    shift = always[0][0][..., 0] - plain[0][0][..., 0]
    assert np.allclose(shift[shift != 0], 0.25, atol=1e-3)  # float16 storage
    assert np.array_equal(always[1][0], plain[1][0])  # no alternate -> clean
    never = LandmarkDataset(items, kps, "none", 10, alternate_dirs=[deg], p_alternate=0.0)
    assert np.array_equal(never[0][0], plain[0][0])
