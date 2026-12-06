"""Dev-only live debug window: what the model received for the latest push recognition
(/v1/recognize/frames, or a window session finished with /v1/sessions/{id}/recognize).

Enabled only by ASL_DEBUG_VIEW=1 (read once by create_app). Off: no thread, no window, no cost.

On: after each frames request, the route hands the viewer (in memory) the decoded frames, the
per-frame Holistic landmarks the request already computed, the exact model-input tensor, and the
result. The hand-off is a replace-latest slot guarded by a lock (never blocks the request). A
daemon thread owns the OpenCV window (all cv2 GUI calls happen there) and loops the latest
request until a newer one arrives:

    left    uploaded frames replayed at frame_timestamps_ms, with hands / pose / lips drawn
    right   the model input (resampled, normalized keypoints) as a skeleton, frame k of N
    bottom  status, top-k + probabilities, threshold, hands ratio, model, source, fps, counts

Always-on stream sessions (FR12) get a live view in the same window: the latest chunk's frames
with landmarks (left), and a rolling timeline of the segmenter (right): smoothed hand speed vs the
motion threshold, hands in view, the rest / signing / ending state, and each emitted segment with
its prediction. Chunks are queued (not replaced) so the timeline has no gaps.

Keys: q closes the window (it reopens on the next request; the server keeps running),
space pause, r replay.

Privacy: nothing is written to disk (no images, landmarks, or logs with frame data). Only the
latest request is held in memory, and it is dropped as soon as a newer one replaces it.
"""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from asl_ml.landmarks import N_POINTS, Landmarks, part_slice
from asl_server.inference import Trace
from asl_server.schemas import RecognitionResult, Segment, StageTimings

log = logging.getLogger("asl_server.debug_view")

WIN = "GlassSign debug: model input (q close, space pause, r replay)"
PANE = 480  # minimum pane height (px); frames are drawn at their native size, padded to this
FIT_W, FIT_H = 1880, 960  # largest window that fits the dev laptop screen; bigger images shrink
TEXT_H = 150
HOLD_MS = 600  # pause on the last frame before looping
STREAM_WINDOW_MS = 12_000  # timeline span
TIMELINE_W = 720


@dataclass
class DebugPayload:
    trace: Trace
    result: RecognitionResult
    timestamps_ms: list[int]
    source: str
    fps: float
    keypoint_indices: np.ndarray  # (K,) model keypoint -> 543-point layout
    confidence_threshold: float
    device_landmarks: Landmarks | None = None  # POST /v1/debug/compare: drawn in white


@dataclass
class StreamDebugPayload:
    """One stream chunk (or the session end) as the segmenter saw it. In memory only."""

    session_id: str
    seq: int | None
    images: list  # decoded new frames of this chunk (PIL), [] for a repeat or the end
    landmarks: Landmarks | None  # their raw Holistic landmarks (not aspect-corrected)
    timestamps_ms: list[int]
    trace: list[tuple[int, bool, float, str]]  # per frame: t_ms, hands present, speed, state
    segments: list[Segment]
    signing: bool
    timings: StageTimings
    motion_threshold: float
    source: str
    ended: bool = False


@dataclass
class Timeline:
    """Rolling view of one session, kept by the viewer thread."""

    session_id: str
    rows: list[tuple[int, bool, float, str]] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    last: StreamDebugPayload | None = None  # latest chunk with frames
    latest: StreamDebugPayload | None = None
    chunks: int = 0
    total_segments: int = 0
    ended: bool = False

    def add(self, p: StreamDebugPayload) -> None:
        self.rows += p.trace
        self.segments += p.segments
        self.total_segments += len(p.segments)
        self.latest = p
        if p.images or (p.landmarks is not None and len(p.landmarks)):
            self.last = p
        if not p.ended:
            self.chunks += 1
        self.ended = self.ended or p.ended
        if self.rows:
            cutoff = self.rows[-1][0] - STREAM_WINDOW_MS
            self.rows = [r for r in self.rows if r[0] >= cutoff]
            self.segments = [g for g in self.segments if g.end_ms >= cutoff]


class Display(Protocol):
    def show(self, img: np.ndarray) -> None: ...
    def wait_key(self, ms: int) -> int: ...
    def closed(self) -> bool: ...
    def close(self) -> None: ...


class OpenCvDisplay:
    """Real window. Only ever called from the viewer thread."""

    def __init__(self):
        self.open = False

    def show(self, img):
        import cv2

        if not self.open:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            self.open = True
            self.shape = None
        if img.shape[:2] != self.shape:  # new frame size: size the window to the image (fit screen)
            self.shape = img.shape[:2]
            h, w = self.shape
            k = min(1.0, FIT_W / w, FIT_H / h)
            cv2.resizeWindow(WIN, round(w * k), round(h * k))
        cv2.imshow(WIN, img)

    def wait_key(self, ms):
        import cv2

        return cv2.waitKey(ms) & 0xFF

    def closed(self):
        import cv2

        return self.open and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1

    def close(self):
        import cv2

        if self.open:
            cv2.destroyWindow(WIN)
            cv2.waitKey(1)
            self.open = False


class DebugViewer:
    def __init__(self, display: Display | None = None):
        self.display = display if display is not None else OpenCvDisplay()
        self._lock = threading.Lock()
        self._latest: DebugPayload | None = None
        self._streams: deque[StreamDebugPayload] = deque(maxlen=200)
        self._new = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "DebugViewer":
        self._thread = threading.Thread(target=self._run, name="glasssign-debug-view", daemon=True)
        self._thread.start()
        return self

    def submit(self, payload: DebugPayload) -> None:
        """Non-blocking: replaces any payload the viewer hasn't picked up yet."""
        with self._lock:
            self._latest = payload
        self._new.set()

    def submit_stream(self, payload: StreamDebugPayload) -> None:
        """Non-blocking: queues a stream chunk (kept in order so the timeline has no gaps)."""
        with self._lock:
            self._streams.append(payload)
        self._new.set()

    def take(self) -> DebugPayload | None:
        with self._lock:
            p, self._latest = self._latest, None
            self._new.clear()
        return p

    def drain(self) -> tuple[DebugPayload | None, list[StreamDebugPayload]]:
        with self._lock:
            p, self._latest = self._latest, None
            streams = list(self._streams)
            self._streams.clear()
            self._new.clear()
        return p, streams

    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            log.exception("debug viewer stopped")

    def _loop(self) -> None:
        from asl_ml.view import connections

        conns = connections()
        mode, payload, timeline = None, None, None  # mode: None (no window) | "push" | "stream"
        start, paused_at = 0.0, None
        while True:
            if mode is None:  # no window until a request arrives
                self._new.wait()
            if self._new.is_set():
                push, streams = self.drain()
                for sp in streams:
                    if timeline is None or timeline.session_id != sp.session_id:
                        timeline = Timeline(sp.session_id)
                    timeline.add(sp)
                    mode, start, paused_at = "stream", time.perf_counter(), None
                if push is not None:
                    mode, payload, start, paused_at = "push", push, time.perf_counter(), None
            if mode is None:
                continue
            now = paused_at if paused_at is not None else time.perf_counter()
            elapsed = (now - start) * 1000
            if mode == "push":
                if elapsed > loop_ms(payload):
                    start, elapsed = time.perf_counter(), 0.0
                img = compose(payload, elapsed, conns)
            else:
                last = timeline.last
                if last is not None and elapsed > loop_ms(last):
                    start, elapsed = time.perf_counter(), 0.0
                img = compose_stream(timeline, elapsed, conns)
            self.display.show(img)
            key = self.display.wait_key(15)
            if key == ord("q") or self.display.closed():
                self.display.close()
                mode = None
            elif key == ord(" "):
                if paused_at is None:
                    paused_at = time.perf_counter()
                else:
                    start += time.perf_counter() - paused_at
                    paused_at = None
            elif key == ord("r"):
                start, paused_at = time.perf_counter(), None


def loop_ms(p: DebugPayload) -> float:
    return p.timestamps_ms[-1] - p.timestamps_ms[0] + HOLD_MS


def frame_at(p: DebugPayload, elapsed_ms: float) -> int:
    """Index of the uploaded frame being shown elapsed_ms into the replay (capture timing)."""
    t = np.asarray(p.timestamps_ms) - p.timestamps_ms[0]
    return max(0, int(np.searchsorted(t, elapsed_ms, side="right")) - 1)


def model_frame_at(p: DebugPayload, elapsed_ms: float) -> int:
    """Model frame k in sync with the replay: same fraction of the clip's duration."""
    n = len(p.trace.model_input)
    span = max(p.timestamps_ms[-1] - p.timestamps_ms[0], 1)
    return min(n - 1, max(0, int(elapsed_ms / span * (n - 1) + 0.5)))


def frame_size(images) -> str:
    """'720x1280' for the uploaded frames (the first one's size), '-' if none."""
    if not images:
        return "-"
    w, h = images[0].size
    return f"{w}x{h}"


def _bgr(img) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])


def _text(img, lines, x, y, scale=0.5, step=20):
    import cv2

    for k, line in enumerate(lines):
        org = (x, y + step * k)
        cv2.putText(img, line, org, 0, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, org, 0, scale, (255, 255, 255), 1, cv2.LINE_AA)


def frames_pane(p: DebugPayload, i: int, conns) -> np.ndarray:
    import cv2

    from asl_ml.view import render

    if p.trace.images:
        frame = _bgr(p.trace.images[i])  # native size: what the server received
    else:  # device landmarks: no frames reached the server
        frame = np.full((PANE, round(PANE * 9 / 16), 3), 32, np.uint8)
    h, w = frame.shape[:2]
    render(frame, p.trace.landmarks.xyz[i], conns, w, h)
    device = getattr(p, "device_landmarks", None)
    if device is not None:
        render(frame, device.xyz[i], conns, w, h, color=(255, 255, 255))
    lm = p.trace.landmarks
    hands = [
        name
        for name, part in (("L", "left_hand"), ("R", "right_hand"))
        if not np.isnan(lm.xyz[i, part_slice(part), 0]).all()
    ]
    t = p.timestamps_ms[i] - p.timestamps_ms[0]
    _text(
        frame,
        [
            f"frame {i + 1}/{len(lm)}   {f'{w}x{h}' if p.trace.images else 'device landmarks'}",
            f"t={t} ms",
            f"hands: {' + '.join(hands) if hands else 'none'}",
        ],
        8,
        22,
    )
    if h < PANE:  # pad small uploads so the other panes keep a usable height
        frame = cv2.copyMakeBorder(frame, 0, PANE - h, 0, 0, cv2.BORDER_CONSTANT, value=(32,) * 3)
    return frame


def model_pane(p: DebugPayload, k: int | None, conns, size: int = PANE) -> np.ndarray:
    """The model input in its own normalized space, auto-fit over the whole clip (0 = missing)."""
    from asl_ml.view import render

    pane = np.full((size, size, 3), 32, np.uint8)
    x = p.trace.model_input
    if x is None or k is None:
        _text(pane, ["model not run", f"(status: {p.result.status})"], 10, 30)
        return pane
    present = np.any(x != 0, axis=-1)  # preprocess maps missing (NaN) to 0
    if not present.any():
        _text(pane, ["model input is all zeros"], 10, 30)
        return pane
    pts = x[present]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = float((hi - lo).max()) * 1.1 or 1.0
    mid = (lo + hi) / 2
    full = np.full((N_POINTS, 2), np.nan, np.float32)
    mapped = (x[k] - mid) / span + 0.5  # same scale on both axes, y down as in image coords
    mapped[~present[k]] = np.nan
    full[p.keypoint_indices] = mapped
    render(pane, full, conns, size, size)
    n = len(x)
    _text(
        pane, [f"model input frame {k + 1}/{n}", f"{x.shape[1]} keypoints, x/y normalized"], 8, 22
    )
    return pane


def text_panel(p: DebugPayload, width: int) -> np.ndarray:
    r = p.result
    panel = np.zeros((TEXT_H, width, 3), np.uint8)
    top = "   ".join(f"{q.gloss} {q.score:.2f}" for q in r.predictions[:5]) or "-"
    n_model = len(p.trace.model_input) if p.trace.model_input is not None else 0
    t = r.timings
    _text(
        panel,
        [
            f'status: {r.status}   speak: "{r.speak_text}"   tau={p.confidence_threshold:.2f}',
            f"top-k: {top}",
            f"hands_detected_ratio: {r.hands_detected_ratio:.2f}   model: {r.model_id}",
            f"source: {p.source}   fps: {p.fps:g}   frames received: {len(p.timestamps_ms)}"
            f" ({frame_size(p.trace.images)})   model frames: {n_model or '-'}",
            "server ms: "
            + "  ".join(
                f"{k} {'-' if v is None else round(v)}"
                for k, v in (
                    ("decode", t.decode_ms),
                    ("landmarks", t.landmarks_ms),
                    ("inference", t.inference_ms),
                    ("total", t.total_server_ms),
                )
            ),
            f"request {r.request_id}",
        ],
        10,
        24,
        scale=0.5,
        step=21,
    )
    return panel


def compose(p: DebugPayload, elapsed_ms: float, conns) -> np.ndarray:
    i = frame_at(p, elapsed_ms)
    k = model_frame_at(p, elapsed_ms) if p.trace.model_input is not None else None
    left = frames_pane(p, i, conns)
    top = np.hstack([left, model_pane(p, k, conns, left.shape[0])])
    return np.vstack([top, text_panel(p, top.shape[1])])


# --- stream view (FR12) ---------------------------------------------------------------------

STATE_BGR = {"rest": (70, 70, 70), "signing": (0, 140, 255), "ending": (0, 215, 255)}


def _frames_view(p: StreamDebugPayload):
    """Duck-typed stand-in so frames_pane / frame_at can draw a stream chunk."""
    return SimpleNamespace(
        trace=SimpleNamespace(images=p.images, landmarks=p.landmarks), timestamps_ms=p.timestamps_ms
    )


def _timings_line(t: StageTimings | None) -> str:
    if t is None:
        return "-"
    parts = []
    for k, v in (
        ("decode", t.decode_ms),
        ("landmarks", t.landmarks_ms),
        ("inference", t.inference_ms),
        ("total", t.total_server_ms),
    ):
        parts.append(f"{k} {'-' if v is None else round(v)}")
    return "  ".join(parts)


def timeline_pane(tl: Timeline, cursor_t: int | None, h: int = PANE) -> np.ndarray:
    import cv2

    w = TIMELINE_W
    pane = np.full((h, w, 3), 32, np.uint8)
    if not tl.rows:
        _text(pane, ["waiting for frames..."], 10, 30)
        return pane
    t_end = tl.rows[-1][0]
    t0 = t_end - STREAM_WINDOW_MS

    def x(t: float) -> int:
        return 10 + int((t - t0) / STREAM_WINDOW_MS * (w - 20))

    thr = tl.latest.motion_threshold if tl.latest is not None else 0.3
    y_top, y_bot = 110, h - 95
    vmax = 3 * thr

    def y(v: float) -> int:
        return y_bot - int(min(v, vmax) / vmax * (y_bot - y_top))

    # segments (top band): green = recognized, yellow = low confidence
    for g in tl.segments:
        x0, x1 = max(10, x(g.start_ms)), x(g.end_ms)
        color = (60, 180, 60) if g.status == "recognized" else (0, 200, 230)
        cv2.rectangle(pane, (x0, 40), (max(x0 + 2, x1), 90), color, -1)
        best = g.predictions[0] if g.predictions else None
        label = f"{best.gloss} {best.score:.2f}" if best else g.speak_text
        cv2.putText(pane, label, (x0 + 3, 70), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    # speed vs threshold
    cv2.line(pane, (10, y(thr)), (w - 10, y(thr)), (80, 80, 230), 1, cv2.LINE_AA)
    _text(pane, [f"threshold {thr:g} shoulder widths/s"], w - 280, y(thr) - 6, scale=0.4)
    pts = np.array([[x(t), y(v)] for t, _, v, _ in tl.rows], np.int32)
    if len(pts) > 1:
        cv2.polylines(pane, [pts], False, (240, 240, 240), 1, cv2.LINE_AA)
    # state and hands strips (one bar per frame, up to the next frame's time)
    for k, (t, present, _, state) in enumerate(tl.rows):
        t_next = tl.rows[k + 1][0] if k + 1 < len(tl.rows) else t + 70
        x0, x1 = x(t), max(x(t) + 1, x(t_next))
        cv2.rectangle(pane, (x0, h - 85), (x1, h - 65), STATE_BGR.get(state, (70, 70, 70)), -1)
        hand = (60, 170, 60) if present else (40, 40, 120)
        cv2.rectangle(pane, (x0, h - 55), (x1, h - 40), hand, -1)
    if cursor_t is not None and t0 <= cursor_t <= t_end:
        cv2.line(pane, (x(cursor_t), 30), (x(cursor_t), h - 35), (255, 255, 0), 1)
    _text(pane, ["segments (green = recognized, yellow = low confidence)"], 10, 26, scale=0.45)
    _text(pane, ["hand speed (smoothed)"], 10, y_top - 6, scale=0.45)
    _text(pane, ["state: grey rest / orange signing / yellow ending"], 10, h - 88, scale=0.4)
    _text(pane, ["hands in view (green) / none (red)"], 10, h - 22, scale=0.4)
    _text(pane, [f"-{STREAM_WINDOW_MS // 1000} s"], 10, h - 6, scale=0.4)
    _text(pane, ["now"], w - 40, h - 6, scale=0.4)
    return pane


def stream_text(tl: Timeline, width: int) -> np.ndarray:
    panel = np.zeros((TEXT_H, width, 3), np.uint8)
    p = tl.latest
    last = tl.segments[-1] if tl.segments else None
    top3 = "-"
    if last is not None:
        top3 = "   ".join(f"{q.gloss} {q.score:.2f}" for q in last.predictions[:3])
    fps = "-"
    if tl.last is not None and len(tl.last.timestamps_ms) > 1:
        span = (tl.last.timestamps_ms[-1] - tl.last.timestamps_ms[0]) / 1000
        if span > 0:
            fps = f"{(len(tl.last.timestamps_ms) - 1) / span:.1f}"
    status = "ENDED" if tl.ended else ("signing" if p is not None and p.signing else "watching")
    seq = p.seq if p is not None and p.seq is not None else "-"
    n_chunk = len(tl.last.timestamps_ms) if tl.last is not None else 0
    last_line = f"segments: {tl.total_segments}"
    if last is not None:
        last_line += f'   last: "{last.speak_text}" ({last.status})'
    _text(
        panel,
        [
            f"STREAM session {tl.session_id[:8]}   source: {p.source if p else '-'}   {status}",
            f"chunks: {tl.chunks}   last seq: {seq}   frames in chunk: {n_chunk}"
            f" ({frame_size(tl.last.images) if tl.last is not None else '-'})   fps: {fps}",
            f"server ms (last chunk): {_timings_line(p.timings if p is not None else None)}",
            last_line,
            f"last top-3: {top3}",
        ],
        10,
        24,
        scale=0.5,
        step=21,
    )
    return panel


def compose_stream(tl: Timeline, elapsed_ms: float, conns) -> np.ndarray:
    cursor = None
    if tl.last is not None:
        view = _frames_view(tl.last)
        i = frame_at(view, elapsed_ms)
        left = frames_pane(view, i, conns)
        cursor = tl.last.timestamps_ms[i]
    else:
        left = np.full((PANE, round(PANE * 9 / 16), 3), 32, np.uint8)
        _text(left, ["no frames yet"], 10, 30)
    top = np.hstack([left, timeline_pane(tl, cursor, left.shape[0])])
    return np.vstack([top, stream_text(tl, top.shape[1])])
