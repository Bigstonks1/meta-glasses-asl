"""MediaPipe Holistic (legacy mp.solutions API, mediapipe==0.10.21) -> Landmarks.

Shared by the server and the batch extractor so both produce identical landmarks.
- extract(): a fresh graph per clip (batch extractor; the reference semantics).
- WarmHolistic: one long-lived graph reused across clips (server). Building a graph costs
  ~0.2 s, so the server keeps one and, before each clip, feeds a blank frame: no person is found,
  which drops the pose/hand/face tracking ROIs and (MediaPipe's smoothing calculators reset on
  empty input) the landmark smoothing filters, so the next clip starts from fresh detection like a
  new graph. graph.reset() would do the same
  but costs about as much as building a new graph (~0.19 s vs ~0.02 s for the blank frame).
"""

import threading
from collections.abc import Iterable

import numpy as np

from asl_ml.landmarks import Landmarks, empty, part_slice

# Video mode (tracking across frames); MediaPipe defaults otherwise, as in ASL Citizen's pose.py.
HOLISTIC_KWARGS = dict(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

_BLANK = np.zeros((64, 64, 3), np.uint8)


def _points(result_part, with_visibility: bool = False) -> np.ndarray:
    lms = result_part.landmark
    if with_visibility:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in lms], np.float32)
    return np.array([[p.x, p.y, p.z] for p in lms], np.float32)


def _new_graph():
    import mediapipe as mp  # imported lazily: slow import, unused by stub-only tests

    return mp.solutions.holistic.Holistic(**HOLISTIC_KWARGS)


def _run(graph, frames_rgb: Iterable[np.ndarray], t_ms: Iterable[int]) -> Landmarks:
    frames_rgb, t_ms = list(frames_rgb), list(t_ms)
    lm = empty(len(frames_rgb))
    lm.t_ms[:] = t_ms
    for i, rgb in enumerate(frames_rgb):
        r = graph.process(np.ascontiguousarray(rgb))
        if r.pose_landmarks:
            pose = _points(r.pose_landmarks, with_visibility=True)
            lm.xyz[i, part_slice("pose")] = pose[:, :3]
            lm.pose_visibility[i] = pose[:, 3]
        if r.left_hand_landmarks:
            lm.xyz[i, part_slice("left_hand")] = _points(r.left_hand_landmarks)
        if r.right_hand_landmarks:
            lm.xyz[i, part_slice("right_hand")] = _points(r.right_hand_landmarks)
        if r.face_landmarks:
            # Holistic returns 468 face points (no iris refinement).
            lm.xyz[i, part_slice("face")] = _points(r.face_landmarks)[:468]
    return lm


def extract(frames_rgb: Iterable[np.ndarray], t_ms: Iterable[int]) -> Landmarks:
    """Run one fresh Holistic graph over a clip of RGB uint8 frames (H, W, 3), in memory."""
    with _new_graph() as graph:
        return _run(graph, frames_rgb, t_ms)


class WarmHolistic:
    """One reused graph; extract() calls are serialized with a lock (a graph is not reentrant)."""

    def __init__(self):
        self._graph = _new_graph()
        self._lock = threading.Lock()
        self._graph.process(_BLANK)  # load the models now rather than on the first request

    def extract(self, frames_rgb: Iterable[np.ndarray], t_ms: Iterable[int]) -> Landmarks:
        with self._lock:
            self._graph.process(_BLANK)  # forget the previous clip's tracking state
            return _run(self._graph, frames_rgb, t_ms)

    def close(self) -> None:
        self._graph.close()


class HolisticTracker:
    """A graph of its own that keeps its tracking state between extract() calls, so a clip sent
    in parts gives the same landmarks as extract() over the whole clip. Not thread-safe."""

    def __init__(self):
        self._graph = _new_graph()

    def extract(self, frames_rgb: Iterable[np.ndarray], t_ms: Iterable[int]) -> Landmarks:
        return _run(self._graph, frames_rgb, t_ms)

    def close(self) -> None:
        self._graph.close()
