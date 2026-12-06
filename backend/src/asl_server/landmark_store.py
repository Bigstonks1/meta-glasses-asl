"""Opt-in landmark store for the glasses test set (PRD §8.2).

A frames request is stored only if the client sets `store_landmarks: true` AND the server runs
with ASL_LANDMARK_STORE set. Per stored request it writes:

  <store>/<request_id>.npz   raw Holistic landmarks (asl_ml.landmarks cache format, NOT
                             aspect-corrected) + frame_size, so evaluation can run with and
                             without correction
  <store>/index.jsonl        one line: request ids, source, fps, frame size, frame count,
                             hands_detected_ratio, time

Raw frames are never written. Predictions are deliberately left out, so the recorder
(`python -m asl_ml.glasses record`) cannot show them and bias keep/redo decisions.
Labels are attached on the laptop by that recorder, not sent by the app.
"""

import json
import threading
import time
from pathlib import Path

from asl_ml.landmarks import Landmarks, save_npz

INDEX = "index.jsonl"


class LandmarkStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._lock = threading.Lock()

    def save(
        self,
        *,
        request_id: str,
        lm: Landmarks,
        fps: float,
        frame_size: tuple[int, int] | None,
        source: str,
        session_id: str | None,
        client_request_id: str | None,
        hands_detected_ratio: float,
    ) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{request_id}.npz"
        save_npz(path, lm, fps, frame_size)
        entry = {
            "request_id": request_id,
            "client_request_id": client_request_id,
            "session_id": session_id,
            "source": source,
            "fps": fps,
            "width": frame_size[0],
            "height": frame_size[1],
            "n_frames": len(lm),
            "hands_detected_ratio": round(hands_detected_ratio, 4),
            "stored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with self._lock, open(self.root / INDEX, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return path
