"""Local live viewer for the landmark cache: replays the newest extracted clip with its landmarks.

    uv run python -m asl_ml.view                      # watch data/landmarks/asl_citizen/clean
    uv run python -m asl_ml.view --dir DIR --videos DIR [--clip NAME] [--interval 3]

Opens an OpenCV window and keeps picking up the most recently written .npz, then replays that
clip's video with hands, pose, and lips drawn on top. Shows progress (clips done / total) and
the clip's hand-detection ratio. Keys: q quit, space pause, n jump to newest, r replay.

Local only: ASL Citizen data and anything derived from it must not leave this machine.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from asl_ml.data import data_root
from asl_ml.landmarks import load_npz, part_slice

WIN = "GlassSign landmarks (q quit, space pause, n newest, r replay)"
COLORS = {
    "left_hand": (60, 200, 60),
    "right_hand": (60, 120, 255),
    "pose": (230, 230, 230),
    "lips": (40, 40, 220),
}


def connections():
    import mediapipe as mp

    s = mp.solutions
    lips = sorted({i for pair in s.face_mesh.FACEMESH_LIPS for i in pair})
    return (
        list(s.hands.HAND_CONNECTIONS),
        list(s.pose.POSE_CONNECTIONS),
        list(s.face_mesh.FACEMESH_LIPS),
        lips,
    )


def _read_frames(video: Path):
    import cv2

    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def _draw(img, pts, conns, color, w, h, radius=3):
    import cv2

    def px(p):
        return int(p[0] * w), int(p[1] * h)

    ok = ~np.isnan(pts[:, 0])
    for a, b in conns:
        if ok[a] and ok[b]:
            cv2.line(img, px(pts[a]), px(pts[b]), color, 2, cv2.LINE_AA)
    for p in pts[ok]:
        cv2.circle(img, px(p), radius, color, -1, cv2.LINE_AA)


def render(frame, xyz_t, conns, w, h, color=None):
    """Draws one frame's skeleton; `color` (BGR) draws every part in that one color."""
    hand_c, pose_c, lip_c, _ = conns
    upper = [(a, b) for a, b in pose_c if a <= 24 and b <= 24]  # skip legs
    _draw(frame, xyz_t[part_slice("pose")], upper, color or COLORS["pose"], w, h, 2)
    _draw(frame, xyz_t[part_slice("face")], lip_c, color or COLORS["lips"], w, h, 1)
    _draw(frame, xyz_t[part_slice("left_hand")], hand_c, color or COLORS["left_hand"], w, h)
    _draw(frame, xyz_t[part_slice("right_hand")], hand_c, color or COLORS["right_hand"], w, h)
    return frame


def _newest(d: Path) -> Path | None:
    """Newest finished clip; skips the extractor's in-progress *.tmp.npz files."""
    best, best_t = None, -1.0
    for f in d.glob("*.npz"):
        if f.name.endswith(".tmp.npz"):
            continue
        try:
            t = f.stat().st_mtime
        except FileNotFoundError:  # renamed or removed between glob and stat
            continue
        if t > best_t:
            best, best_t = f, t
    return best


def main(argv=None) -> None:
    import cv2

    root = data_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dir", type=Path, default=root / "landmarks/asl_citizen/clean")
    p.add_argument("--videos", type=Path, default=root / "asl_citizen/videos")
    p.add_argument(
        "--clip", default=None, help="show this clip (file stem) instead of following the newest"
    )
    p.add_argument(
        "--total", type=int, default=7963, help="expected clip count for the progress line"
    )
    p.add_argument(
        "--interval", type=float, default=3.0, help="seconds between checks for a newer clip"
    )
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args(argv)

    conns = connections()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    current, frames, lm, i, paused, last_check, done, delay = None, [], None, 0, False, 0.0, 0, 33
    while True:
        now = time.time()
        want_new = current is None or (
            a.clip is None and now - last_check > a.interval and i >= len(frames)
        )
        if want_new:
            last_check = now
            path = (a.dir / f"{a.clip}.npz") if a.clip else _newest(a.dir)
            if path is not None and path.exists() and path != current:
                try:
                    lm, fps = load_npz(path)
                except Exception:  # file being written or unreadable: try again next tick
                    lm = None
                if lm is not None:
                    current, i = path, 0
                    video = a.videos / f"{path.stem}.mp4"
                    frames = _read_frames(video) if video.exists() else []
                    if not frames:  # no video: draw on a blank canvas
                        frames = [np.zeros((480, 640, 3), np.uint8) for _ in range(len(lm))]
                    delay = max(1, int(1000 / (fps or 30)))
            elif path is not None and path == current and i >= len(frames):
                i = 0  # nothing newer yet: loop the current clip
        if lm is None:
            blank = np.zeros((240, 640, 3), np.uint8)
            cv2.putText(
                blank, f"waiting for .npz files in {a.dir}", (10, 120), 0, 0.5, (200, 200, 200), 1
            )
            cv2.imshow(WIN, blank)
            if cv2.waitKey(500) & 0xFF == ord("q"):
                break
            continue

        idx = min(i, len(frames) - 1, len(lm) - 1)
        frame = frames[idx].copy()
        h, w = frame.shape[:2]
        render(frame, lm.xyz[idx], conns, w, h)
        if i == 0:  # recount once per replay, not every frame
            done = sum(1 for f in a.dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
        hands = float(np.mean(lm.hands_detected())) if len(lm) else 0.0
        gloss = current.stem.split("-", 1)[-1]
        lines = [
            f"{gloss}   frame {idx + 1}/{len(lm)}   hands in {hands:.0%} of frames",
            f"{done}/{a.total} clips extracted ({done / max(a.total, 1):.1%})",
        ]
        for k, text in enumerate(lines):
            cv2.putText(frame, text, (10, 24 + 22 * k), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, text, (10, 24 + 22 * k), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if a.scale != 1.0:
            frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale)
        cv2.imshow(WIN, frame)
        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            i = 0
        elif key == ord("n"):
            current, i = None, 0
        elif not paused:
            i += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
