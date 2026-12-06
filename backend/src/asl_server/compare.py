"""How far device landmarks (FR13, MediaPipe Tasks on the phone) are from the server's (legacy
Holistic) on the same frames. Pure: no I/O."""

from dataclasses import dataclass

import numpy as np

from asl_ml.landmarks import Landmarks, part_slice

PARTS = ("pose", "left_hand", "right_hand")
HANDS = ("left_hand", "right_hand")


@dataclass(frozen=True)
class Comparison:
    distance: dict[str, float | None]  # mean x/y distance per part, None if never in both
    hand_agreement: float  # fraction of (frame, hand) pairs where both agree on presence
    hands_ratio_server: float
    hands_ratio_device: float


def _present(lm: Landmarks, part: str) -> np.ndarray:
    return ~np.isnan(lm.xyz[:, part_slice(part), 0]).all(axis=1)


def compare(server: Landmarks, device: Landmarks) -> Comparison:
    """Frame i of `server` and `device` must come from the same image."""
    if len(server) != len(device):
        raise ValueError(f"{len(server)} server frames but {len(device)} device frames")
    distance: dict[str, float | None] = {}
    for part in PARTS:
        both = _present(server, part) & _present(device, part)
        if not both.any():
            distance[part] = None
            continue
        a = server.xyz[both][:, part_slice(part), :2]
        b = device.xyz[both][:, part_slice(part), :2]
        distance[part] = round(float(np.nanmean(np.linalg.norm(a - b, axis=-1))), 6)
    agree = [_present(server, h) == _present(device, h) for h in HANDS]
    return Comparison(
        distance=distance,
        hand_agreement=float(np.mean(agree)),
        hands_ratio_server=float(server.hands_detected().mean()),
        hands_ratio_device=float(device.hands_detected().mean()),
    )
