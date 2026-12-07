"""Write the parity fixtures for the phone's preprocessing (src/ondevice/classifier/preprocess.ts).

Synthetic landmarks only (random points, no dataset frames), run through the server's own
preprocessing (asl_ml.preprocess, or asl_ml.kaggle_islr.kaggle_input for the Kaggle model; the 4:3
correction as ASL_ASPECT_REF), so the TypeScript port is checked against the Python it copies.

    cd backend && uv run python ../mobile/scripts/make_classifier_fixtures.py
"""

import json
from pathlib import Path

import numpy as np

from asl_ml.kaggle_islr import CENTER, MAX_LEN, POINTS, kaggle_input
from asl_ml.landmarks import from_frames
from asl_ml.preprocess import correct_aspect, load_keypoint_set, parse_aspect, preprocess

MOBILE = Path(__file__).resolve().parent.parent
TESTS = MOBILE / "src/ondevice/classifier/__tests__"
OUT = TESTS / "preprocess.fixture.json"
KAGGLE_OUT = TESTS / "kaggle.fixture.json"
KEYPOINT_SET = "hands_pose_lips"
NUM_FRAMES = 16
ASPECT = "4:3"


def frame(rng: np.random.Generator, t_ms: int, left: bool, right: bool, face: bool) -> dict:
    def pts(n: int, dims: int) -> list[list[float]]:
        return np.round(rng.uniform(0.1, 0.9, (n, dims)), 3).tolist()

    return {
        "t_ms": t_ms,
        "pose": pts(33, 4),
        "left_hand": pts(21, 3) if left else None,
        "right_hand": pts(21, 3) if right else None,
        "face": pts(468, 3) if face else None,
    }


def window(seed: int, n: int, size: list[int] | None, kaggle: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    # The Kaggle input uses the face, so its windows have a face in most frames, not few.
    has_face = (lambda i: i % 3 != 1) if kaggle else (lambda i: i % 6 == 0)
    frames = [
        frame(rng, 66 * i, left=i % 3 != 0, right=i % 4 != 1, face=has_face(i)) for i in range(n)
    ]
    lm = from_frames(frames)
    if size is not None:
        lm = correct_aspect(lm, size[0], size[1], parse_aspect(ASPECT))
    if kaggle:
        x = kaggle_input(lm)
    else:
        x = preprocess(lm, load_keypoint_set(KEYPOINT_SET), "shoulder", NUM_FRAMES)
    return {"frames": frames, "size": size, "expected": [float(f"{v:.7g}") for v in x.reshape(-1)]}


def main() -> None:
    fixture = {
        "spec": {
            "model_id": "fixture",
            "num_frames": NUM_FRAMES,
            "keypoint_indices": load_keypoint_set(KEYPOINT_SET).indices.tolist(),
            "normalization": "shoulder",
            "fill": "zero",
            "aspect_ref": ASPECT,
            "confidence_threshold": 0.5,
            "labels": [{"gloss": "A", "english": "a"}],
        },
        "windows": {
            "portrait, fewer frames than the model takes": window(1, 10, [360, 640]),
            "landscape, more frames than the model takes": window(2, 37, [640, 480]),
            "no source size: no aspect correction": window(3, 23, None),
        },
    }
    OUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    kaggle = {
        "spec": {
            "model_id": "fixture-kaggle",
            "input": "kaggle_islr",
            "keypoint_indices": list(POINTS),
            "center_index": CENTER,
            "max_frames": MAX_LEN,
            "aspect_ref": ASPECT,
            "confidence_threshold": 0.5,
            "labels": [{"gloss": "A", "english": "a"}],
        },
        "windows": {
            "portrait, face in most frames": window(4, 14, [360, 640], kaggle=True),
            "no source size, one frame": window(5, 1, None, kaggle=True),
            "landscape, two frames": window(6, 2, [640, 480], kaggle=True),
        },
    }
    KAGGLE_OUT.write_text(json.dumps(kaggle) + "\n", encoding="utf-8")
    print(f"wrote {KAGGLE_OUT}")


if __name__ == "__main__":
    main()
