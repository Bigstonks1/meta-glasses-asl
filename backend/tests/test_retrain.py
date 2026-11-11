from pathlib import Path

import numpy as np
import pytest
import torch

from asl_ml import degrade_videos as dv
from asl_ml import retrain as rt
from asl_ml.augment import Augment
from asl_ml.data import Item
from asl_ml.degrade_videos import saved_video
from asl_ml.kaggle_islr import PAD, POINTS, KaggleNet, kaggle_input
from asl_ml.landmarks import N_POINTS, PARTS, Landmarks, save_npz
from asl_ml.retrain_progress import label, run_ids, status
from asl_server.artifact import load_artifact


def fake_landmarks(t: int = 20) -> Landmarks:
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0.2, 0.8, (t, N_POINTS, 3)).astype(np.float32)
    xyz[:, PARTS["left_hand"][0]] = np.nan  # a part that was not detected
    return Landmarks(xyz, np.ones((t, 33), np.float32), np.arange(t, dtype=np.int64))


def test_kaggle_input_shape_nan_and_z_independence():
    lm = fake_landmarks(10)
    x = kaggle_input(lm)
    assert x.shape == (10, 6 * len(POINTS)) and np.isfinite(x).all()
    other = Landmarks(lm.xyz.copy(), lm.pose_visibility, lm.t_ms)
    other.xyz[..., 2] = 0.0
    assert np.array_equal(kaggle_input(other), x)  # the model only uses x and y


def test_kaggle_input_truncates_to_max_len():
    assert kaggle_input(fake_landmarks(400)).shape[0] == 384


@pytest.mark.parametrize("t", [12, 30])
def test_kaggle_net_padded_batch_matches_unpadded(t):
    net = KaggleNet(250).eval()
    a = torch.from_numpy(kaggle_input(fake_landmarks(t)))[None]
    b = torch.from_numpy(kaggle_input(fake_landmarks(8)))
    padded = torch.full((1, t, a.shape[2]), PAD)
    padded[0, : len(b)] = b
    with torch.no_grad():
        alone = net(b[None])
        batched = net(padded)
    assert torch.allclose(alone, batched, atol=1e-4)
    assert net(a).shape == (1, 250)


def test_every_run_is_consistently_named_and_labeled():
    rcfg = rt.load_rcfg()
    runs = rcfg["runs"]
    assert len(runs) == 12
    for rid, r in runs.items():
        wlasl = r.get("init", "").startswith(("openhands-wlasl", "wlasl"))
        assert ("wlasl" in rid) == wlasl, rid
        if "scratch" in rid:
            assert "init" not in r
        if wlasl:
            assert label(rid).endswith("[WLASL-initialized]")
    assert list(runs) == run_ids()


def test_retrain_dataset_without_aug_matches_published_input(tmp_path):
    lm = fake_landmarks()
    path = tmp_path / "clip.npz"
    save_npz(path, lm, 30.0)
    arch = rt.landmark_arch("openhands-stgcn")
    ds = rt.RetrainDataset([Item(path, 3, "s")], arch)
    x, y = ds[0]
    from asl_ml import baselines as bl

    assert y == 3
    assert torch.allclose(x, torch.from_numpy(bl.openhands_pose_input(lm)), atol=1e-4)


def test_retrain_dataset_augmentation_and_alternates(tmp_path):
    lm, alt = fake_landmarks(), fake_landmarks(22)
    path = tmp_path / "clip.npz"
    save_npz(path, lm, 30.0)
    alt_dir = tmp_path / "alt"
    alt_dir.mkdir()
    save_npz(alt_dir / "clip.npz", alt, 30.0)
    arch = rt.landmark_arch("asl-citizen-stgcn")
    aug = Augment(rotation_deg=15, hand_dropout=1.0, seed=0)
    ds = rt.RetrainDataset([Item(path, 0, "s")], arch, aug, [alt_dir], p_alt=1.0, seed=1)
    x, _ = ds[0]
    assert x.shape == (128, 27, 2) and torch.isfinite(x).all()


def test_pad_collate_pads_end_with_value():
    a, b = torch.ones(3, 2), torch.ones(1, 2)
    x, y = rt.pad_collate(PAD)([(a, 1), (b, 2)])
    assert x.shape == (2, 3, 2) and (x[1, 1:] == PAD).all() and y.tolist() == [1, 2]


def test_max_lengths_cover_alternates_and_speed(tmp_path):
    path = tmp_path / "clip.npz"
    save_npz(path, fake_landmarks(20), 30.0)
    alt_dir = tmp_path / "alt"
    alt_dir.mkdir()
    save_npz(alt_dir / "clip.npz", fake_landmarks(30), 30.0)
    arch = rt.landmark_arch("openhands-stgcn")
    aug = Augment(speed=(0.75, 1.25), seed=0)
    ds = rt.RetrainDataset([Item(path, 0, "s")], arch, aug, [alt_dir], p_alt=1.0, seed=1)
    assert ds.max_lengths().tolist() == [38]  # round(30 * 1.25)
    assert all(len(ds[0][0]) <= 38 for _ in range(50))
    assert rt.RetrainDataset([Item(path, 0, "s")], arch).max_lengths().tolist() == [20]


def grouped_batches(lengths, batch_size=8, max_frames=400, seed=0, epochs=1):
    sampler = rt.LengthGroupedBatches(np.array(lengths), batch_size, max_frames, seed)
    return [list(sampler) for _ in range(epochs)]


def synthetic_lengths():
    return np.random.default_rng(1).integers(10, 120, 300).tolist() + [300, 700]


def test_length_grouped_batches_use_every_clip_within_the_limits():
    lengths = synthetic_lengths()
    [batches] = grouped_batches(lengths)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) <= 8
        assert len(b) * max(lengths[i] for i in b) <= 400 or len(b) == 1


def test_length_grouped_batches_keep_an_oversized_clip_alone():
    lengths = synthetic_lengths()
    [batches] = grouped_batches(lengths)
    assert [len(lengths) - 1] in batches  # 700 frames > the 400 limit, not dropped or cut


def test_length_grouped_batches_group_by_length():
    lengths = synthetic_lengths()[:300]
    [batches] = grouped_batches(lengths, max_frames=10_000)
    ragged = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches])
    assert ragged < 0.5 * (max(lengths) - min(lengths))


def test_length_grouped_batches_reshuffle_each_epoch_and_repeat_for_a_seed():
    lengths = synthetic_lengths()
    first, second = grouped_batches(lengths, epochs=2)
    assert first != second
    assert grouped_batches(lengths, epochs=2) == [first, second]
    assert grouped_batches(lengths, seed=1)[0] != first


def test_length_grouped_batches_drive_a_dataloader():
    data = [(torch.ones(t, 2), 0) for t in [5, 40, 6, 41, 7, 42]]
    sampler = rt.LengthGroupedBatches(np.array([len(x) for x, _ in data]), 3, 90, 0)
    dl = torch.utils.data.DataLoader(data, batch_sampler=sampler, collate_fn=rt.pad_collate(0.0))
    shapes = [x.shape[:2] for x, _ in dl]
    assert sum(n for n, _ in shapes) == 6
    assert all(n * t <= 90 or n == 1 for n, t in shapes)


def test_only_openhands_and_slgcn_retrains_set_a_frame_limit():
    arch_train = rt.load_rcfg()["arch_train"]
    limited = {a for a, tc in arch_train.items() if "max_frames_per_batch" in tc}
    assert limited == {"openhands-stgcn", "openhands-slgcn"}


def test_dropgraph_leaves_a_fully_dropped_batch_finite(monkeypatch):
    from asl_ml.external.openhands_decoupled_gcn import DropGraphSpatial, DropGraphTemporal

    monkeypatch.setattr(torch, "bernoulli", lambda p: torch.ones_like(p))
    x = torch.ones(1, 2, 5, 27)
    assert torch.equal(DropGraphTemporal(41).train()(x, 0.9), x)
    assert torch.equal(DropGraphSpatial(27, 1.92).train()(x, 0.9, torch.ones(27, 27)), x)


def fake_run(arts, run_id, epochs):
    d = arts / "models" / run_id
    d.mkdir(parents=True)
    (d / "train_config.yaml").write_text("train: {epochs: 30}\n", encoding="utf-8")
    (d / "train_log.jsonl").write_text('{"epoch": 1}\n' * epochs, encoding="utf-8")


def test_status_uses_each_runs_latest_start(tmp_path):
    fake_run(tmp_path, "a", 2)  # failed once, restarted, training now
    fake_run(tmp_path, "b", 5)  # leftover log from a stopped attempt, queued behind a
    (tmp_path / "eval" / "c").mkdir(parents=True)
    (tmp_path / "eval" / "c" / "results.csv").write_text("x", encoding="utf-8")
    log = (
        "=== a (Mon 11:02) ===\nFAILED a\n=== b (Mon 11:20) ===\n"
        "=== skip c (results exist)\n=== a (Mon 13:38) ===\n"
    )
    assert status("a", tmp_path, log) == "training epoch 2 of 30"
    assert status("b", tmp_path, log) == "waiting"
    assert status("c", tmp_path, log) == "done"
    assert status("d", tmp_path, log) == "waiting"
    assert status("a", tmp_path, log + "FAILED a\n") == "failed"


def test_i3d_eval_loader_uses_the_low_memory_settings():
    tc = rt.load_rcfg()["i3d_train"]
    assert (tc["num_workers"], tc["prefetch_factor"], tc["val_batch_size"]) == (4, 1, 6)
    dl = rt._video_loader([], {}, "clean", tc)
    assert (dl.batch_size, dl.num_workers, dl.prefetch_factor, dl.pin_memory) == (6, 4, 1, False)


def test_slgcn_e100_run_differs_from_the_30_epoch_run_only_in_epochs():
    rcfg = rt.load_rcfg()
    arch = rt.landmark_arch("openhands-slgcn")
    short = rt.landmark_train_config(rcfg, rcfg["runs"]["openhands-slgcn-scratch-vidaug-v1"], arch)
    long = rt.landmark_train_config(
        rcfg, rcfg["runs"]["openhands-slgcn-scratch-e100-vidaug-v1"], arch
    )
    assert (short["epochs"], long["epochs"]) == (30, 100)
    assert {**long, "epochs": 30} == short
    assert long["max_frames_per_batch"] == 4800 and long["batch_size"] == 32


def test_server_refuses_comparison_only_models(tmp_path):
    (tmp_path / "config.json").write_text('{"comparison_only": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="comparison-only"):
        load_artifact(tmp_path)


def test_video_dataset_trains_on_saved_videos_and_evals_on_the_fly(tmp_path, monkeypatch):
    read = []

    def fake_read(path):
        read.append(Path(path))
        return [np.zeros((256, 256, 3), np.uint8)] * 64, 30.0

    monkeypatch.setattr(rt, "read_video_rgb", fake_read)
    clean = tmp_path / "clip.mp4"
    item = (clean, "clip", 1, ["res360"])
    rt.VideoDataset([item], {}, True, p=1.0, saved_root=tmp_path)[0]
    assert read[-1] == saved_video(tmp_path, "res360", "clip")
    rt.VideoDataset([item], {}, True, p=0.0, saved_root=tmp_path)[0]
    assert read[-1] == clean
    seen = []

    def degrade(frames, fps, clip_id):
        seen.append(clip_id)
        return frames, fps

    x, y = rt.VideoDataset([item], {"res360": degrade}, False, condition="res360")[0]
    assert read[-1] == clean and seen == ["clip"] and x.shape == (3, 64, 224, 224) and y == 1


def test_save_one_writes_atomically(tmp_path, monkeypatch):
    calls = []

    def fake_write(path, frames, fps):
        calls.append(path)
        assert path.name.endswith(".tmp.mp4")
        path.write_bytes(b"x")

    monkeypatch.setattr(dv, "write_h264", fake_write)
    monkeypatch.setattr(dv, "read_video_rgb", lambda p: ([np.zeros((4, 4, 3), np.uint8)], 30.0))
    out = tmp_path / "clip.mp4"
    dv.save_one(tmp_path / "src.mp4", lambda f, fps, stem: (f, fps), out)
    assert out.read_bytes() == b"x" and not calls[0].exists()
