"""Rule-based sign segmentation on hand presence and motion (FR12). Pure: no I/O.

Shared by the server's stream sessions (asl_server.stream) and the offline evaluation
(asl_ml.segment_eval). Feed landmark frames in time order with Segmenter.push(); it returns the
segments that finished. Segmenter.flush() ends a sign still in progress (end of stream).

Per frame:
- hands present = either hand detected;
- hand speed = mean displacement of the detected hands' 21 x,y landmarks since the previous
  frame, divided by the shoulder width (so distance to the camera doesn't matter) and by the time
  step (so the frame rate doesn't matter): shoulder widths per second. Hands seen in only one of
  the two frames don't count; a frame with no hand in common with its predecessor has speed 0;
- smoothed with an exponential moving average whose time constant is smoothing_ms (dt-aware).
A frame is "active" when hands are present and the smoothed speed exceeds motion_threshold.

States: rest -> signing -> ending -> rest (or back to signing).
- rest -> signing: active frames for at least start_ms in a row. The segment starts pre_pad_ms
  before the first active frame.
- signing -> ending: the first inactive frame (hands still, or out of view).
- ending -> signing: active again before the end condition (short pauses, brief hand loss).
- ending -> rest (segment ends): hands present but still for end_still_ms after the last active
  frame, or hands out of view for longer than lost_tolerance_ms. The segment ends post_pad_ms
  after the last active frame (never past the current frame).
- A segment whose active span (first to last active frame) is shorter than min_segment_ms is
  dropped; one that reaches max_segment_ms is cut there (signing may then start a new one).
All durations are in milliseconds of t_ms, so the same parameters work at 14 fps and 30 fps.
Callers apply asl_ml.preprocess.correct_aspect before pushing when the frame shape is known.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from asl_ml.landmarks import Landmarks, part_slice
from asl_ml.preprocess import CONFIGS_DIR

DEFAULT_CONFIG = CONFIGS_DIR / "segmenter.yaml"
_POSE = part_slice("pose").start
_HANDS = (part_slice("left_hand"), part_slice("right_hand"))
_DEFAULT_SHOULDER_WIDTH = 0.25  # image-width units, used until a pose has been seen


@dataclass(frozen=True)
class SegmenterConfig:
    motion_threshold: float = 0.4  # shoulder widths per second (smoothed)
    smoothing_ms: float = 60.0
    start_ms: float = 100.0
    pre_pad_ms: float = 100.0
    post_pad_ms: float = 100.0
    end_still_ms: float = 600.0
    lost_tolerance_ms: float = 300.0
    min_segment_ms: float = 600.0
    max_segment_ms: float = 4000.0

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG) -> "SegmenterConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown segmenter parameters {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in raw.items()})


@dataclass(frozen=True)
class SegmentSpan:
    start: int  # frame index (since the first pushed frame), inclusive
    end: int  # inclusive
    start_ms: int
    end_ms: int


class Segmenter:
    def __init__(self, config: SegmenterConfig | None = None, record: bool = False):
        self.cfg = config or SegmenterConfig()
        # record=True keeps (t_ms, hands present, smoothed speed, state) per frame for the dev
        # stream viewer until take_trace() collects it. Off by default: no cost.
        self.record = record
        self._trace: list[tuple[int, bool, float, str]] = []
        self.n = 0  # frames pushed so far
        self.t: list[int] = []  # t_ms of every frame (ints are cheap; trimmed with keep_from)
        self._t0 = 0  # frame index of self.t[0]
        self._prev_hands: np.ndarray | None = None  # (2, 21, 2) last frame's hand xy, NaN=none
        self._prev_t: int | None = None
        self._shoulder = _DEFAULT_SHOULDER_WIDTH
        self._shoulder_seen = False
        self._speed = 0.0  # smoothed
        self.state = "rest"
        self._run_start: int | None = None  # first frame of the current active run (rest)
        self._start: int | None = None  # first active frame of the open segment
        self._last_active: int | None = None
        self._last_present: int | None = None

    # -- per-frame features ----------------------------------------------------------------

    def _features(self, xyz: np.ndarray, t: int) -> tuple[bool, float]:
        hands = np.stack([xyz[s, :2] for s in _HANDS])  # (2, 21, 2)
        present_each = ~np.isnan(hands[:, :, 0]).all(axis=1)
        sh = xyz[_POSE + 11, :2] - xyz[_POSE + 12, :2]
        w = float(np.hypot(*sh))
        if np.isfinite(w) and w > 1e-3:
            self._shoulder = 0.9 * self._shoulder + 0.1 * w if self._shoulder_seen else w
            self._shoulder_seen = True
        raw = 0.0
        if self._prev_hands is not None and self._prev_t is not None and t > self._prev_t:
            dt = (t - self._prev_t) / 1000
            both = present_each & ~np.isnan(self._prev_hands[:, :, 0]).all(axis=1)
            if both.any():
                d = np.linalg.norm(hands[both] - self._prev_hands[both], axis=-1)
                raw = float(np.nanmean(d)) / self._shoulder / dt
            alpha = 1 - np.exp(-dt * 1000 / self.cfg.smoothing_ms)
            self._speed += alpha * (raw - self._speed)
        self._prev_hands, self._prev_t = hands, t
        return bool(present_each.any()), self._speed

    # -- state machine ---------------------------------------------------------------------

    def _ms(self, i: int) -> int:
        return self.t[i - self._t0]

    def _index_at_or_after(self, t_ms: float, lo: int) -> int:
        """First frame index >= lo whose t_ms >= t_ms (lo if none earlier qualifies)."""
        i = lo
        while i > self._t0 and self._ms(i - 1) >= t_ms:
            i -= 1
        return i

    def _close(self, i: int) -> SegmentSpan | None:
        """End the open segment; i = the current (last available) frame index."""
        start, last = self._start, self._last_active
        self.state, self._start, self._last_active, self._run_start = "rest", None, None, None
        assert start is not None and last is not None
        if self._ms(last) - self._ms(start) < self.cfg.min_segment_ms:
            return None
        a = self._index_at_or_after(self._ms(start) - self.cfg.pre_pad_ms, start)
        b = last
        while b < i and self._ms(b + 1) <= self._ms(last) + self.cfg.post_pad_ms:
            b += 1
        return SegmentSpan(a, b, self._ms(a), self._ms(b))

    def _step(self, i: int, present: bool, speed: float) -> SegmentSpan | None:
        cfg = self.cfg
        t = self._ms(i)
        active = present and speed > cfg.motion_threshold
        if present:
            self._last_present = i
        if self.state == "rest":
            if not active:
                self._run_start = None
                return None
            if self._run_start is None:
                self._run_start = i
            if t - self._ms(self._run_start) >= cfg.start_ms:
                self.state, self._start, self._last_active = "signing", self._run_start, i
            return None
        assert self._start is not None
        if active:
            self.state, self._last_active = "signing", i
        else:
            self.state = "ending"
            assert self._last_active is not None
            if present and t - self._ms(self._last_active) >= cfg.end_still_ms:
                return self._close(i)
            lost_since = self._ms(self._last_present) if self._last_present is not None else t
            if not present and t - lost_since > cfg.lost_tolerance_ms:
                return self._close(i)
        if t - self._ms(self._start) >= cfg.max_segment_ms:
            self._last_active = i  # cut here
            return self._close(i)
        return None

    # -- public API ------------------------------------------------------------------------

    def push(self, lm: Landmarks) -> list[SegmentSpan]:
        """Feed frames (t_ms strictly increasing across calls). Returns finished segments."""
        out = []
        for k in range(len(lm)):
            t = int(lm.t_ms[k])
            self.t.append(t)
            i = self.n
            present, speed = self._features(lm.xyz[k], t)
            self.n += 1
            seg = self._step(i, present, speed)
            if self.record:
                self._trace.append((t, present, speed, self.state))
            if seg is not None:
                out.append(seg)
        return out

    def take_trace(self) -> list[tuple[int, bool, float, str]]:
        """Per-frame (t_ms, present, speed, state) recorded since the last call (record=True)."""
        rows, self._trace = self._trace, []
        return rows

    def flush(self) -> list[SegmentSpan]:
        """End of stream: finish a sign in progress, if it qualifies."""
        if self.state == "rest" or self.n == 0:
            return []
        seg = self._close(self.n - 1)
        return [seg] if seg is not None else []

    @property
    def signing(self) -> bool:
        return self.state != "rest"

    def keep_from(self) -> int:
        """Oldest frame index a future segment can still include (for bounding buffers)."""
        if self.n == 0:
            return 0
        anchor = self._start if self._start is not None else self._run_start
        if anchor is None:
            anchor = self.n - 1
        return self._index_at_or_after(self._ms(anchor) - self.cfg.pre_pad_ms, anchor)

    def trim(self) -> int:
        """Forget timestamps older than keep_from(); returns that index."""
        k = self.keep_from()
        if k > self._t0:
            del self.t[: k - self._t0]
            self._t0 = k
        return k


def crop(lm: Landmarks, start: int, end: int) -> Landmarks:
    """Frames start..end (inclusive) of lm."""
    s = slice(start, end + 1)
    return Landmarks(lm.xyz[s], lm.pose_visibility[s], lm.t_ms[s])


def segment(lm: Landmarks, config: SegmenterConfig | None = None) -> list[SegmentSpan]:
    """Segment a whole sequence (offline): push everything, then flush."""
    s = Segmenter(config)
    return s.push(lm) + s.flush()
