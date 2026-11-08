"""MediaPipe Holistic (legacy mp.solutions API, mediapipe==0.10.21) -> Landmarks.

Shared by the server and the batch extractor so both produce identical landmarks.
"""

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


def _points(result_part, with_visibility: bool = False) -> np.ndarray:
    lms = result_part.landmark
    if with_visibility:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in lms], np.float32)
    return np.array([[p.x, p.y, p.z] for p in lms], np.float32)


def extract(frames_rgb: Iterable[np.ndarray], t_ms: Iterable[int]) -> Landmarks:
    """Run one fresh Holistic graph over a clip of RGB uint8 frames (H, W, 3), in memory."""
    import mediapipe as mp  # imported lazily: slow import, unused by stub-only tests

    frames_rgb, t_ms = list(frames_rgb), list(t_ms)
    lm = empty(len(frames_rgb))
    lm.t_ms[:] = t_ms
    with mp.solutions.holistic.Holistic(**HOLISTIC_KWARGS) as holistic:
        for i, rgb in enumerate(frames_rgb):
            r = holistic.process(np.ascontiguousarray(rgb))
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
