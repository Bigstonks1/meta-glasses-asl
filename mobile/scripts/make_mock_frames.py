"""Generate the synthetic frames bundled with the `mock` frame source.

Abstract shapes only (no people, no dataset frames). 480x640 portrait, JPEG q=70,
matching the client guidance in contracts/openapi.yaml.

`mock-frames-dark/` is the same scene at near-black brightness: a "lens covered"
clip that exercises the server's no_hands path.

    python scripts/make_mock_frames.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parent.parent / "assets"
N, W, H = 16, 480, 640


def main() -> None:
    write_set(ASSETS / "mock-frames", N, brightness=1.0)
    write_set(ASSETS / "mock-frames-dark", 8, brightness=0.03)


def write_set(out: Path, n: int, brightness: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        t = i / (n - 1)
        img = Image.new("RGB", (W, H), (236, 236, 236))
        d = ImageDraw.Draw(img)
        # A static block and two dots that sweep in arcs, so frames differ.
        d.rounded_rectangle((150, 300, 330, 640), radius=60, fill=(60, 60, 60))
        d.ellipse((190, 160, 290, 260), fill=(90, 90, 90))
        for side, color in ((-1, (61, 31, 214)), (1, (230, 120, 20))):
            a = math.pi * (0.2 + 0.6 * t)
            x = W / 2 + side * 130 * math.cos(a)
            y = 330 - 150 * math.sin(a)
            d.ellipse((x - 34, y - 34, x + 34, y + 34), fill=color)
        d.text((16, 16), f"mock {i:02d}", fill=(0, 0, 0))
        if brightness < 1:
            img = img.point(lambda v: round(v * brightness))
        img.save(out / f"frame_{i:02d}.jpg", "JPEG", quality=70)


if __name__ == "__main__":
    main()
