"""Gap filling, view and aspect augmentation, portrait padding (synthetic arrays only)."""

import numpy as np
import pytest

from asl_ml import landmarks
from asl_ml.augment import Augment, rotate_view
from asl_ml.data import Item, LandmarkDataset, load_landmarks
from asl_ml.degrade import pad_to_aspect
from asl_ml.landmarks import part_slice
from asl_ml.preprocess import finalize, load_keypoint_set, parse_aspect, select
from asl_ml.synthetic import synth_clip

NAN = np.nan


def test_interpolate_fills_a_gap_between_two_detections():
    x = np.array([NAN, 1.0, NAN, NAN, 4.0, NAN]).reshape(6, 1, 1)

    out = finalize(x, 6, "interpolate")

    assert out[:, 0, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]


def test_zero_fill_keeps_gaps_at_zero():
    x = np.array([1.0, NAN, 3.0]).reshape(3, 1, 1)

    assert finalize(x, 3, "zero")[:, 0, 0].tolist() == [1.0, 0.0, 3.0]


def test_unknown_fill_is_rejected():
    with pytest.raises(ValueError):
        finalize(np.zeros((2, 1, 2)), 2, "nearest")


def skeleton(points: dict[int, tuple[float, float, float]], kps) -> np.ndarray:
    """(1, K, 3) with the given keypoint positions (by index in kps) and NaN elsewhere."""
    x = np.full((1, kps.size, 3), NAN)
    for k, p in points.items():
        x[0, k] = p
    return x


def test_yaw_moves_a_hand_in_front_of_the_body_sideways():
    kps = load_keypoint_set("hands_pose_lips")
    ls, rs = (int(np.nonzero(kps.indices == 489 + i)[0][0]) for i in (11, 12))
    hand = int(kps.groups["left_hand"][0])
    # Shoulders 1 apart at depth 0; the hand is 0.5 nearer the camera, between the shoulders.
    x = skeleton({ls: (0.5, 0, 0), rs: (-0.5, 0, 0), hand: (0, 0, -0.5)}, kps)

    out = rotate_view(x, kps, yaw_deg=45, pitch_deg=0)

    # After renormalizing on the shoulders (width cos 45), the hand sits at -0.5 * tan 45.
    assert out[0, hand, 0] == pytest.approx(-0.5)
    assert out[0, ls, 0] == pytest.approx(0.5)


def test_no_rotation_keeps_the_skeleton():
    kps = load_keypoint_set("hands_pose_lips")
    ls, rs = (int(np.nonzero(kps.indices == 489 + i)[0][0]) for i in (11, 12))
    hand = int(kps.groups["right_hand"][3])
    x = skeleton({ls: (0.5, 0, 0.3), rs: (-0.5, 0, 0.2), hand: (0.2, 0.3, 0.1)}, kps)

    out = rotate_view(x, kps, 0, 0)

    assert out[0, [ls, rs, hand]] == pytest.approx(x[0, [ls, rs, hand], :2])


def test_portrait_padding_centers_the_frame_on_a_9_16_canvas():
    frame = np.full((480, 640, 3), 255, np.uint8)

    (out,) = pad_to_aspect([frame], parse_aspect("9:16"))

    assert out.shape == (1138, 640, 3)
    assert out[329:809].min() == 255 and out[:329].max() == 0 and out[809:].max() == 0


def test_a_portrait_cache_gets_the_reference_frame_shape(tmp_path):
    lm = landmarks.empty(1)
    lm.xyz[0, 0] = [0.5, 0.1, 0.0]
    landmarks.save_npz(tmp_path / "p.npz", lm, 15, frame_size=(360, 640))
    landmarks.save_npz(tmp_path / "c.npz", lm, 15)

    portrait = load_landmarks(tmp_path / "p.npz", 4 / 3)
    clean = load_landmarks(tmp_path / "c.npz", 4 / 3)

    assert portrait.xyz[0, 0, 1] == pytest.approx(0.1 * (4 / 3) * 640 / 360)
    assert clean.xyz[0, 0, 1] == pytest.approx(0.1)


def test_view_augmented_dataset_yields_two_coordinates(tmp_path):
    kps = load_keypoint_set("hands_pose_lips")
    landmarks.save_npz(tmp_path / "a.npz", synth_clip(0, np.random.default_rng(1), 30), 30)
    aug = Augment(view_deg=(30, 20), aspect=1.3, seed=0)

    ds = LandmarkDataset([Item(tmp_path / "a.npz", 0, "s")], kps, "shoulder", 16, augment=aug)
    x, _ = ds[0]

    assert x.shape == (16, kps.size, 2)
    assert np.isfinite(x).all()
    assert not np.allclose(x[..., :2], 0)


def test_pose_hand_depth_is_anchored_to_the_wrist():
    lm = landmarks.empty(1)
    lm.xyz[0, part_slice("pose")] = [0.5, 0.5, 0.0]
    lm.xyz[0, 489 + 11] = [0.6, 0.5, 0.0]
    lm.xyz[0, 489 + 12] = [0.4, 0.5, 0.0]
    lm.xyz[0, 489 + 15, 2] = -0.2
    lm.xyz[0, part_slice("left_hand")] = [0.5, 0.5, 0.05]
    kps = load_keypoint_set("hands_pose_lips")

    z = select(lm, kps, "shoulder", with_z=True)[0, kps.groups["left_hand"][0], 2]

    # (wrist -0.2 + hand 0.05 - shoulder depth 0) / shoulder width 0.2
    assert z == pytest.approx(-0.75)
