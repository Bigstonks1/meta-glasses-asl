"""asl_ml.baselines on synthetic inputs (never dataset files or external weights)."""

import numpy as np
import pytest
import torch
import yaml

from asl_ml import baselines as bl
from asl_ml.landmarks import empty, part_slice
from asl_ml.models import STGCN
from asl_ml.preprocess import load_keypoint_set

VOCAB = [
    {
        "id": 0,
        "gloss": "THANKYOU",
        "english": "thank you",
        "kaggle_sign": "thankyou",
        "asl_citizen_glosses": ["THANKYOU"],
    },
    {
        "id": 1,
        "gloss": "GRANDFATHER",
        "english": "grandpa",
        "kaggle_sign": "grandpa",
        "asl_citizen_glosses": ["GRANDFATHER"],
    },
    {
        "id": 2,
        "gloss": "FALL2",
        "english": "fall",
        "kaggle_sign": None,
        "asl_citizen_glosses": ["FALL2"],
    },
    {
        "id": 3,
        "gloss": "AXE1",
        "english": "axe",
        "kaggle_sign": None,
        "asl_citizen_glosses": ["AXE1"],
    },
]


def test_map_labels_fields_and_priority():
    ext = ["fall", "Thank You", "grandfather", "zebra"]
    assert bl.map_labels(ext, VOCAB, ["english"]) == {0: 1, 2: 0}
    assert bl.map_labels(ext, VOCAB, ["english", "gloss"]) == {0: 1, 1: 2, 2: 0}
    assert bl.map_labels(["FALL2", "AXE1", "FALL1"], VOCAB, ["asl_citizen_gloss"]) == {2: 0, 3: 1}
    # Each external class is used at most once.
    assert bl.map_labels(["fall"], [*VOCAB, {**VOCAB[2], "id": 4}], ["english"]) == {2: 0}


def test_mapping_file_roundtrip(tmp_path):
    ext = ["zebra", "fall", "thank you"]
    m = bl.map_labels(ext, VOCAB, ["english"])
    p = tmp_path / "m.csv"
    bl.write_mapping(p, VOCAB, ext, m)
    assert bl.read_mapping(p, ext) == m
    assert len(p.read_text(encoding="utf-8").splitlines()) == 1 + len(VOCAB)
    with pytest.raises(SystemExit):
        bl.read_mapping(p, ["zebra"])


def test_restrict_columns_and_softmax():
    scores = np.array([[0.0, 5.0, 1.0, 2.0], [3.0, 0.0, 4.0, 9.0]])
    p, ids = bl.restrict(scores, {7: 2, 1: 1})
    assert ids == [1, 7]
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert p.argmax(1).tolist() == [0, 1]  # column 0 = vocab id 1 = external class 1


def test_rows_and_tables(tmp_path):
    probs = np.eye(3)[[0, 1, 2, 0]]
    y = np.array([0, 1, 2, 1])
    clean = bl.make_row("clean", probs, y, list("abcd"), 0)
    worse = bl.make_row("x", np.eye(3)[[1, 1, 2, 0]], y, list("abcd"), 1)
    assert clean["top1"] == 0.75 and worse["top1"] == 0.5 and clean["top5"] == 1.0
    rows = [clean, worse]
    bl.add_deltas(rows, "clean")
    assert worse["d_top1"][0] == pytest.approx(-0.25)
    bl.write_tables(tmp_path, "m", rows, "note")
    bl.write_comparison(tmp_path / "c.md", "ext", rows, rows, "note")
    md = (tmp_path / "c.md").read_text(encoding="utf-8")
    assert "| clean | 4 | 75.00 |" in md and "+0.00" in md


def _clip(t=40):
    lm = empty(t)
    rng = np.random.default_rng(0)
    for part in ("pose", "left_hand"):
        n = lm.xyz[:, part_slice(part)].shape[1]
        lm.xyz[:, part_slice(part)] = rng.uniform(0.2, 0.8, (t, n, 3))
    return lm


def test_pose_inputs_match_openhands27_selection():
    lm = _clip()
    oh = bl.openhands_pose_input(lm)
    ac = bl.asl_citizen_pose_input(lm)
    assert oh.shape == (40, 27, 2) and ac.shape == (128, 27, 2)  # ASL Citizen pads to 128
    assert np.isfinite(oh).all() and np.isfinite(ac).all()
    # Right hand missing -> zeros before normalization, i.e. all equal after it.
    assert np.ptp(oh[:, 17:], axis=(0, 1)).max() == pytest.approx(0)
    # Points 3, 4 (shoulders) are centered: their mean midpoint is 0 and mean distance is 1.
    assert np.allclose(((oh[:, 3] + oh[:, 4]) / 2).mean(0), 0, atol=1e-5)
    assert np.mean(np.linalg.norm(oh[:, 3] - oh[:, 4], axis=-1)) == pytest.approx(1, rel=1e-5)
    long = bl.asl_citizen_pose_input(_clip(300))
    assert len(long) == 128


def test_released_stgcn_keys_load_into_our_stgcn():
    ours = STGCN(load_keypoint_set("openhands27"), 5).state_dict()

    def theirs(k):
        k = k.replace("blocks.", "encoder.st_gcn_networks.").replace("fc.", "decoder.classifier.")
        return k if k.startswith(("encoder.", "decoder.")) else "encoder." + k

    sd = {"model." + theirs(k): v.double() for k, v in ours.items()}
    net = bl._stgcn_from_state_dict(sd, "model.").eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 32, 27, 2)).shape == (1, 5)


def test_slgcn_builds_and_runs():
    from asl_ml.external.openhands_decoupled_gcn import FC, DecoupledGCN

    edges = load_keypoint_set("openhands27").inward_edges
    net = bl._NCTV(
        DecoupledGCN(in_channels=2, graph_args={"num_nodes": 27, "inward_edges": edges}),
        FC(n_features=256, num_class=7, dropout_ratio=0),
    )
    sd = {"model." + k: v for k, v in net.state_dict().items()}
    out = bl._slgcn_from_state_dict(sd).eval()(torch.zeros(1, 32, 27, 2))
    assert out.shape == (1, 7)


def test_i3d_input_shape_and_range():
    frames = [np.full((360, 640, 3), (10, 20, 30), np.uint8) for _ in range(100)]
    x = bl.i3d_input(frames)
    assert x.shape == (3, 64, 224, 224) and x.dtype == np.float32
    assert x.min() >= -1 and x.max() <= 1
    assert x[0, 0, 0, 0] == pytest.approx(30 / 255 * 2 - 1)  # BGR like cv2
    assert bl.i3d_input(frames[:10]).shape == (3, 64, 224, 224)  # padded
    assert bl.i3d_input(frames, all_frames=True).shape == (3, 100, 224, 224)
    assert bl.i3d_input(frames[:3], all_frames=True).shape == (3, 9, 224, 224)  # I3D minimum


def test_manifest_entries_are_complete():
    manifest = yaml.safe_load(bl.MANIFEST.read_text(encoding="utf-8"))
    for name, spec in manifest.items():
        assert spec["kind"] in {"landmarks", "video"}, name
        assert spec["license"] and spec["match_by"] and spec["labels"], name
        for f in spec["files"].values():
            assert f["url"].startswith("https://") and len(f["sha256"]) == 64, name
        if "wlasl" in name:
            assert spec.get("wlasl_trained") is True, name
    assert len(bl.external_labels(manifest["openhands-wlasl-stgcn"], None, None)) == 2000
    wlasl_i3d = bl.external_labels(manifest["wlasl-i3d"], None, None)
    assert len(wlasl_i3d) == 2000 and wlasl_i3d[:2] == ["book", "drink"]


def test_carry_over_reviewed_mapping_to_another_vocab():
    small = [
        {"id": 0, "gloss": "SAIL1", "asl_citizen_glosses": ["SAIL1"]},
        {"id": 1, "gloss": "TV", "asl_citizen_glosses": ["TV"]},
    ]
    full = [
        {"id": 0, "gloss": "APPLE", "asl_citizen_glosses": ["APPLE"]},
        {"id": 1, "gloss": "SAIL", "asl_citizen_glosses": ["SAIL1", "SAIL2"]},
        {"id": 2, "gloss": "TV", "asl_citizen_glosses": ["TV"]},
    ]
    reviewed = {0: 5, 1: 7}  # small id -> external index
    auto = {0: 3, 2: 9, 1: 5}  # TV's auto match loses to the reviewed one; 5 is not reused
    assert bl.carry_over(reviewed, small, full, auto) == {1: 5, 2: 7, 0: 3}
