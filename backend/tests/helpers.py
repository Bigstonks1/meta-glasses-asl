"""Synthetic request builders shared by tests. Never use dataset frames or landmarks here."""

import io
import json
from pathlib import Path

from PIL import Image

FIXTURE_MODEL = Path(__file__).parent / "fixtures" / "models" / "dev-fake"


def jpeg(color: tuple[int, int, int], size: int = 32) -> bytes:
    """Synthetic solid-color JPEG."""
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def frames_files(n: int, color=(200, 80, 40)):
    blob = jpeg(color)
    return [("frames", (f"f{i}.jpg", blob, "image/jpeg")) for i in range(n)]


def meta_part(**meta):
    meta = {"source": "mock", "fps": 15, **meta}
    return {"meta": (None, json.dumps(meta), "application/json")}


def landmark_frame(t_ms: int, hand: bool = True, x: float = 0.5) -> dict:
    frame = {"t_ms": t_ms, "pose": [[x, 0.5, 0.0, 1.0]] * 33}
    frame["right_hand"] = [[x, 0.4, 0.0]] * 21 if hand else None
    return frame


def landmarks_body(n: int = 16, hand: bool = True, x: float = 0.5, **extra) -> dict:
    return {
        "source": "mock",
        "fps": 15,
        "frames": [landmark_frame(i * 66, hand, x) for i in range(n)],
        **extra,
    }
