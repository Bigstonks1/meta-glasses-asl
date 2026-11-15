"""Dev-only live debug window: what the model received for the latest /v1/recognize/frames.

Enabled only by ASL_DEBUG_VIEW=1 (read once by create_app). Off: no thread, no window, no cost.

On: after each frames request, the route hands the viewer (in memory) the decoded frames, the
per-frame Holistic landmarks the request already computed, the exact model-input tensor, and the
result. The hand-off is a replace-latest slot guarded by a lock (never blocks the request). A
daemon thread owns the OpenCV window (all cv2 GUI calls happen there) and loops the latest
request until a newer one arrives:

    left    uploaded frames replayed at frame_timestamps_ms, with hands / pose / lips drawn
    right   the model input (resampled, normalized keypoints) as a skeleton, frame k of N
    bottom  status, top-k + probabilities, threshold, hands ratio, model, source, fps, counts

Keys: q closes the window (it reopens on the next request; the server keeps running),
space pause, r replay.

Privacy: nothing is written to disk (no images, landmarks, or logs with frame data). Only the
latest request is held in memory, and it is dropped as soon as a newer one replaces it.
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from asl_ml.landmarks import N_POINTS, part_slice
from asl_server.inference import Trace
from asl_server.schemas import RecognitionResult

log = logging.getLogger("asl_server.debug_view")

WIN = "GlassSign debug: model input (q close, space pause, r replay)"
PANE = 480  # pane height (px); the frames pane keeps the upload's aspect ratio
TEXT_H = 150
HOLD_MS = 600  # pause on the last frame before looping


@dataclass
class DebugPayload:
    trace: Trace
    result: RecognitionResult
    timestamps_ms: list[int]
    source: str
    fps: float
    keypoint_indices: np.ndarray  # (K,) model keypoint -> 543-point layout
    confidence_threshold: float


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

    def take(self) -> DebugPayload | None:
        with self._lock:
            p, self._latest = self._latest, None
            self._new.clear()
        return p

    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            log.exception("debug viewer stopped")

    def _loop(self) -> None:
        from asl_ml.view import connections

        conns = connections()
        payload, start, paused_at = None, 0.0, None
        while True:
            if payload is None:  # no window until a request arrives
                self._new.wait()
            if self._new.is_set() and (p := self.take()) is not None:
                payload, start, paused_at = p, time.perf_counter(), None
            if payload is None:
                continue
            now = paused_at if paused_at is not None else time.perf_counter()
            elapsed = (now - start) * 1000
            if elapsed > loop_ms(payload):
                start, elapsed = time.perf_counter(), 0.0
            self.display.show(compose(payload, elapsed, conns))
            key = self.display.wait_key(15)
            if key == ord("q") or self.display.closed():
                self.display.close()
                payload = None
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

    frame = _bgr(p.trace.images[i])
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (max(1, round(w * PANE / h)), PANE))
    render(frame, p.trace.landmarks.xyz[i], conns, frame.shape[1], PANE)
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
            f"frame {i + 1}/{len(lm)}",
            f"t={t} ms",
            f"hands: {' + '.join(hands) if hands else 'none'}",
        ],
        8,
        22,
    )
    return frame


def model_pane(p: DebugPayload, k: int | None, conns) -> np.ndarray:
    """The model input in its own normalized space, auto-fit over the whole clip (0 = missing)."""
    from asl_ml.view import render

    pane = np.full((PANE, PANE, 3), 32, np.uint8)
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
    render(pane, full, conns, PANE, PANE)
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
            f"   model frames: {n_model or '-'}",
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
    top = np.hstack([frames_pane(p, i, conns), model_pane(p, k, conns)])
    return np.vstack([top, text_panel(p, top.shape[1])])
