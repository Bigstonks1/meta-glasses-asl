"""Rule-based segmenter (asl_ml.segment) on synthetic landmark sequences, plus eval helpers."""

import numpy as np
import pytest

from asl_ml import landmarks
from asl_ml.landmarks import part_slice
from asl_ml.segment import DEFAULT_CONFIG, Segmenter, SegmenterConfig, crop, segment
from asl_ml.segment_eval import edit_distance, iou, match

CFG = SegmenterConfig(
    motion_threshold=0.4,
    smoothing_ms=60,
    start_ms=100,
    pre_pad_ms=100,
    post_pad_ms=100,
    end_still_ms=600,
    lost_tolerance_ms=300,
    min_segment_ms=600,
    max_segment_ms=4000,
)
POSE = part_slice("pose").start


def sequence(spec: list[tuple[str, int]], fps: float = 30.0) -> landmarks.Landmarks:
    """spec: (kind, duration_ms) with kind still | move | none. Shoulder width 0.2; a moving
    hand oscillates in x at 2 Hz with amplitude 0.05 (~2 shoulder widths per second)."""
    total = sum(d for _, d in spec)
    t = np.arange(0, total, 1000 / fps)
    lm = landmarks.empty(len(t))
    lm.t_ms[:] = np.round(t).astype(np.int64)
    lm.xyz[:, part_slice("pose")] = [0.5, 0.5, 0.0]
    lm.xyz[:, POSE + 11] = [0.6, 0.5, 0.0]
    lm.xyz[:, POSE + 12] = [0.4, 0.5, 0.0]
    lm.pose_visibility[:] = 1.0
    edges = np.cumsum([0] + [d for _, d in spec])
    for (kind, _), a, b in zip(spec, edges[:-1], edges[1:], strict=True):
        idx = np.nonzero((t >= a) & (t < b))[0]
        if kind == "none":
            continue
        x = 0.5 + (0.05 * np.sin(2 * np.pi * 2 * t[idx] / 1000) if kind == "move" else 0 * idx)
        hand = np.zeros((len(idx), 21, 3), np.float32)
        hand[:, :, 0] = np.asarray(x)[:, None] + np.linspace(0, 0.02, 21)
        hand[:, :, 1] = 0.6
        lm.xyz[idx, part_slice("right_hand")] = hand
    return lm


def test_config_file_loads():
    cfg = SegmenterConfig.load(DEFAULT_CONFIG)
    assert cfg.motion_threshold > 0 and cfg.max_segment_ms > cfg.min_segment_ms


def test_still_move_still_gives_one_segment_with_padding():
    lm = sequence([("still", 1000), ("move", 1500), ("still", 1500)])
    segs = segment(lm, CFG)
    assert len(segs) == 1
    s = segs[0]
    # Starts ~pre_pad before the motion (plus smoothing lag), ends ~post_pad after it.
    assert 800 <= s.start_ms <= 1050
    assert 2450 <= s.end_ms <= 2750
    assert lm.t_ms[s.start] == s.start_ms and lm.t_ms[s.end] == s.end_ms


def test_short_twitch_is_dropped():
    lm = sequence([("still", 1000), ("move", 250), ("still", 1500)])
    assert segment(lm, CFG) == []


def test_brief_hand_loss_is_tolerated_long_loss_splits():
    brief = sequence([("still", 500), ("move", 800), ("none", 150), ("move", 800), ("none", 1000)])
    assert len(segment(brief, CFG)) == 1
    long = sequence([("still", 500), ("move", 800), ("none", 1000), ("move", 800), ("none", 1000)])
    assert len(segment(long, CFG)) == 2


def test_short_pause_continues_long_stillness_ends():
    short = sequence(
        [("still", 500), ("move", 800), ("still", 300), ("move", 800), ("still", 1500)]
    )
    assert len(segment(short, CFG)) == 1
    long = sequence(
        [("still", 500), ("move", 800), ("still", 1200), ("move", 800), ("still", 1500)]
    )
    assert len(segment(long, CFG)) == 2


def test_max_length_cut():
    lm = sequence([("still", 500), ("move", 10_000), ("still", 1500)])
    segs = segment(lm, CFG)
    assert len(segs) >= 2
    for s in segs:
        assert s.end_ms - s.start_ms <= CFG.max_segment_ms + CFG.pre_pad_ms + CFG.post_pad_ms


@pytest.mark.parametrize("fps", [14.0, 30.0])
def test_timing_is_in_ms_whatever_the_fps(fps):
    lm = sequence([("still", 1000), ("move", 1500), ("none", 1500)], fps=fps)
    segs = segment(lm, CFG)
    assert len(segs) == 1
    frame = 1000 / fps
    assert abs(segs[0].start_ms - 900) <= 2 * frame + 60
    assert abs(segs[0].end_ms - 2600) <= 2 * frame + 60


def test_incremental_push_matches_one_shot_and_buffer_is_bounded():
    lm = sequence([("still", 1000), ("move", 1500), ("still", 1000), ("move", 1200), ("none", 800)])
    one_shot = segment(lm, CFG)
    s = Segmenter(CFG)
    got = []
    for a in range(0, len(lm), 13):
        got += s.push(crop(lm, a, min(a + 12, len(lm) - 1)))
        k = s.trim()
        assert s.n - k <= (CFG.max_segment_ms + CFG.pre_pad_ms) / 1000 * 30 + 2
    got += s.flush()
    assert got == one_shot and len(got) == 2


def test_flush_finalizes_a_sign_in_progress():
    lm = sequence([("still", 500), ("move", 1000)])
    s = Segmenter(CFG)
    assert s.push(lm) == [] and s.signing
    (seg,) = s.flush()
    assert seg.end_ms == lm.t_ms[-1]
    assert not s.signing and s.flush() == []


def test_no_hands_never_starts_a_segment():
    assert segment(sequence([("none", 3000)]), CFG) == []


def test_eval_helpers():
    assert edit_distance([1, 2, 3], [1, 3]) == 1
    assert edit_distance([], [4, 5]) == 2
    assert iou((0, 100), (50, 150)) == pytest.approx(1 / 3)
    # one-to-one: the second prediction can't reuse ground truth 0
    assert match([(0, 100), (10, 100)], [(0, 100)]) == [(0, 0)]
    assert match([(0, 100)], [(80, 300)]) == []
