"""Write the parity fixture for the phone's segmenter (src/ondevice/classifier/segment.ts).

Synthetic landmarks only (moving points, no dataset frames), run through the server's own
segmenter (asl_ml.segment with configs/segmenter.yaml, after the 4:3 correction as
ASL_ASPECT_REF), so the TypeScript port is checked against the Python it copies.

    cd backend && uv run python ../mobile/scripts/make_segmenter_fixtures.py
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from asl_ml.landmarks import from_frames
from asl_ml.preprocess import correct_aspect, parse_aspect
from asl_ml.segment import Segmenter, SegmenterConfig

MOBILE = Path(__file__).resolve().parent.parent
OUT = MOBILE / "src/ondevice/classifier/__tests__/segment.fixture.json"
ASPECT = "4:3"


def sequence(seed: int, n: int, signing, hands_lost, shoulders_merged) -> list[dict]:
    """n frames at ~14 fps; hands move fast while signing(i), else stay still with jitter.

    Compact: the two shoulders and each hand's x, y only (all the segmenter reads); the test
    and expand() below rebuild full LandmarkFrames from them.
    """
    rng = np.random.default_rng(seed)
    t = 0
    frames = []
    base = {"l": rng.uniform(0.3, 0.45, (21, 2)), "r": rng.uniform(0.55, 0.7, (21, 2))}
    phase = 0.0
    for i in range(n):
        if signing(i):
            phase += 0.9
        offset = np.array([0.08 * np.sin(phase), 0.06 * np.cos(1.3 * phase)])
        hands = {
            k: np.round(b + offset + rng.normal(0, 0.0005, (21, 2)), 4).tolist()
            for k, b in base.items()
        }
        left = [round(0.4 + rng.normal(0, 0.001), 4), 0.55]
        right = left if shoulders_merged(i) else [round(0.6 + rng.normal(0, 0.001), 4), 0.55]
        lost = hands_lost(i)
        frames.append(
            {
                "t_ms": t,
                "shoulders": [left, right],
                "left_hand": None if lost else hands["l"],
                "right_hand": None if lost or i % 7 == 3 else hands["r"],
            }
        )
        t += int(rng.integers(60, 85))
    return frames


def expand(f: dict) -> dict:
    """A compact frame as an API LandmarkFrame (unread points are 0)."""
    pose = [[0.0, 0.0, 0.0, 0.0] for _ in range(33)]
    pose[11][:2], pose[12][:2] = f["shoulders"]

    def hand(h):
        return None if h is None else [[x, y, 0.0] for x, y in h]

    return {
        "t_ms": f["t_ms"],
        "pose": pose,
        "left_hand": hand(f["left_hand"]),
        "right_hand": hand(f["right_hand"]),
    }


def case(frames: list[dict], size: list[int] | None, config: SegmenterConfig) -> dict:
    lm = from_frames([expand(f) for f in frames])
    if size is not None:
        lm = correct_aspect(lm, size[0], size[1], parse_aspect(ASPECT))
    seg = Segmenter(config, record=True)
    spans = seg.push(lm) + seg.flush()
    states = [state for _, _, _, state in seg.take_trace()]
    return {
        "frames": frames,
        "size": size,
        "states": states,
        "spans": [asdict(s) for s in spans],
    }


def main() -> None:
    config = SegmenterConfig.load()
    never = lambda i: False  # noqa: E731
    cases = {
        "portrait: two signs, a short hand loss in the first": case(
            sequence(1, 120, lambda i: 10 <= i < 35 or 70 <= i < 90, lambda i: 20 <= i < 23, never),
            [360, 640],
            config,
        ),
        "landscape: a long sign cut at max_segment_ms, then hands gone": case(
            sequence(2, 140, lambda i: 5 <= i < 95, lambda i: i >= 110, never),
            [640, 480],
            config,
        ),
        "no size: shoulder width unusable at times, a sign still open at the end": case(
            sequence(3, 80, lambda i: 30 <= i < 80, never, lambda i: i % 5 == 0),
            None,
            config,
        ),
        "two brief motions: short segments (min_segment_ms is small)": case(
            sequence(4, 60, lambda i: i in (20, 40), never, never), [360, 640], config
        ),
    }
    fixture = {"aspect_ref": ASPECT, "config": asdict(config), "cases": cases}
    OUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for name, c in cases.items():
        print(f"  {name}: {len(c['spans'])} spans {[(s['start'], s['end']) for s in c['spans']]}")


if __name__ == "__main__":
    main()
