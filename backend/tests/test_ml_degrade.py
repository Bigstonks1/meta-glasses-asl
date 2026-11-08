"""Degradation library on generated frames (ffmpeg, no MediaPipe). All inputs are synthetic."""

import cv2
import numpy as np
import pytest

from asl_ml import degrade
from asl_ml.degrade import Degradation


def frames(n=30, w=320, h=240, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w, 3), np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 3)  # textured but compressible
    out = []
    for i in range(n):
        f = base.copy()
        cv2.circle(f, (60 + 5 * i, h // 2), 30, (230, 180, 150), -1)
        out.append(f)
    return out


def mse(a, b):
    return float(np.mean((np.stack(a).astype(float) - np.stack(b).astype(float)) ** 2))


def test_shipped_conditions_load():
    conds = degrade.load_conditions()
    assert {"res360", "crf42", "fps10", "view_mild", "motion_mild", "glasses_like"} <= set(conds)
    g = conds["glasses_like"]
    assert g.resolution and g.fps and g.crf and g.viewpoint and g.motion


def test_resolution_and_fps():
    src = frames(30, 640, 480)
    out, fps = Degradation("r", resolution=360)(src, 30.0, "a")
    assert out[0].shape == (360, 480, 3) and len(out) == 30 and fps == 30.0
    same, _ = Degradation("r", resolution=720)(src, 30.0, "a")  # never upscales
    assert same[0].shape == (480, 640, 3)
    out, fps = Degradation("f", fps=10)(src, 30.0, "a")
    assert fps == 10.0 and len(out) == 10
    assert np.array_equal(out[1], src[3])
    assert Degradation("f", fps=15)(src[:10], 10.0, "a")[1] == 10.0  # slower source: no-op


def test_crf_is_lossy_and_monotone():
    src = frames(12, 161, 121)  # odd sizes exercise the yuv420p padding
    errs = []
    for crf in (23, 36, 42):
        out, _ = Degradation("c", crf=crf)(src, 30.0, "a")
        assert len(out) == len(src) and out[0].shape == src[0].shape
        errs.append(mse(src, out))
    assert 0 < errs[0] < errs[1] < errs[2]


def test_geometry_is_deterministic_per_clip():
    src = frames(20)
    d = Degradation(
        "g",
        viewpoint={"pitch_deg": [10, 20], "scale": [0.7, 0.9], "shift": 0.1},
        motion={"rotation_deg": 3, "shift": 0.03, "smooth_s": 0.3},
    )
    a, _ = d(src, 30.0, "clip1")
    b, _ = d(src, 30.0, "clip1")
    c, _ = d(src, 30.0, "clip2")
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert mse(a, c) > 0 and mse(a, src) > 100
    # Motion changes frame to frame; a viewpoint-only warp is constant over the clip.
    still = [src[0]] * 5
    v, _ = Degradation("v", viewpoint=d.viewpoint)(still, 30.0, "x")
    m, _ = Degradation("m", motion=d.motion)(still, 30.0, "x")
    assert np.array_equal(v[0], v[4]) and not np.array_equal(m[0], m[4])


def test_viewpoint_shrinks_the_bottom():
    h = degrade.viewpoint_homography(400, 300, 20, 1.0, (0, 0))
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [400, 0], [400, 300], [0, 300]]]), h)[0]
    top_w, bottom_w = corners[1, 0] - corners[0, 0], corners[2, 0] - corners[3, 0]
    assert bottom_w < top_w


def test_write_h264_changes_codec_size_fps(tmp_path):
    src = frames(30, 640, 480)
    out, fps = Degradation("glasses", resolution=360, fps=15, crf=30)(src, 30.0, "a")
    path = tmp_path / "x.mp4"
    degrade.write_h264(path, out, fps)
    cap = cv2.VideoCapture(str(path))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode().lower()
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    n, got_fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert fourcc in ("avc1", "h264") and (w, h) == (480, 360)
    assert n == 15 and got_fps == pytest.approx(15)


def test_ffmpeg_falls_back_to_imageio_wheel(monkeypatch):
    from pathlib import Path

    degrade.ffmpeg_exe.cache_clear()
    monkeypatch.setattr(degrade.shutil, "which", lambda _: None)
    try:
        exe = degrade.ffmpeg_exe()
        assert "imageio_ffmpeg" in exe and Path(exe).is_file()
        out, _ = Degradation("c", crf=30)(frames(4), 30.0, "a")
        assert len(out) == 4
    finally:
        degrade.ffmpeg_exe.cache_clear()
