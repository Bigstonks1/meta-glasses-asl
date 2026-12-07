"""Recognition pipeline: decode -> landmarks -> classifier -> top-k + threshold.

Two seams:
- LandmarkExtractor: HolisticLandmarkExtractor (MediaPipe, default) or StubLandmarkExtractor
  (fast, for tests: near-black frames = no hands).
- Classifier: TorchScriptClassifier for an artifact with model.pt; FakeClassifier (deterministic)
  for a weightless dev artifact such as tests/fixtures/models/dev-fake.
"""

import hashlib
import io
import math
import random
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image, ImageStat

from asl_ml import holistic, landmarks
from asl_ml.landmarks import Landmarks, part_slice
from asl_ml.preprocess import KeypointSet, correct_aspect, load_keypoint_set, preprocess
from asl_server.artifact import ModelArtifact
from asl_server.schemas import LandmarkFrame, Prediction, RecognitionResult, StageTimings

FALLBACK_PHRASE = "Sorry, I didn't catch that."
# Server policy (not a model detail): below this fraction of frames with a hand -> no_hands.
MIN_HANDS_RATIO = 0.2


class LandmarkTracker(Protocol):
    """Extracts one clip sent in parts: tracking state carries over between extract() calls."""

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks: ...

    def close(self) -> None: ...


class LandmarkExtractor(Protocol):
    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks: ...

    def tracker(self) -> LandmarkTracker: ...


class Classifier(Protocol):
    kps: KeypointSet

    def prepare(self, lm: Landmarks) -> np.ndarray:
        """Landmarks -> the model-input tensor (num_frames, K, 2), per config.json."""
        ...

    def predict(self, x: np.ndarray) -> list[float]:
        """Return one probability per class (sums to 1) for a prepare() output."""
        ...


def _preparer(artifact: ModelArtifact):
    cfg = artifact.config
    kps = load_keypoint_set(cfg["keypoint_set"])
    return kps, cfg["normalization"], int(cfg["num_frames"]), cfg.get("fill", "zero")


class HolisticLandmarkExtractor:
    """MediaPipe Holistic: one warm graph for the server's lifetime, reset between clips
    (asl_ml.holistic.WarmHolistic). Requests are serialized on it."""

    def __init__(self):
        self.holistic = holistic.WarmHolistic()

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks:
        return self.holistic.extract(_rgb(images), timestamps_ms)

    def tracker(self) -> LandmarkTracker:
        """A new graph (~0.2 s to build) for one window session."""
        return _HolisticTracker()


def _rgb(images: list[Image.Image]):
    return (np.asarray(img.convert("RGB")) for img in images)


class _HolisticTracker:
    def __init__(self):
        self.holistic = holistic.HolisticTracker()

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks:
        return self.holistic.extract(_rgb(images), timestamps_ms)

    def close(self) -> None:
        self.holistic.close()


class StubLandmarkExtractor:
    """Deterministic, content-dependent fake landmarks for fast tests.

    A frame "has hands" unless it is near-black (mean luminance < 16/255), so all-black
    frames exercise the no_hands path without real hand detection.
    """

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks:
        lm = landmarks.empty(len(images))
        lm.t_ms[:] = timestamps_ms
        for i, img in enumerate(images):
            lum = ImageStat.Stat(img.convert("L")).mean[0] / 255
            lm.xyz[i, part_slice("pose")] = [lum, 0.5, 0.0]
            lm.pose_visibility[i] = 1.0
            if lum >= 16 / 255:
                lm.xyz[i, part_slice("right_hand")] = [lum, 0.5, 0.0]
        return lm

    def tracker(self) -> LandmarkTracker:
        return self  # stateless: parts give the same landmarks as the whole clip

    def close(self) -> None:
        pass


EXTRACTORS = {"holistic": HolisticLandmarkExtractor, "stub": StubLandmarkExtractor}


class FakeClassifier:
    """Deterministic fake over the real model input: same tensor in -> same probabilities out."""

    def __init__(self, artifact: ModelArtifact):
        self.num_classes = len(artifact.labels)
        self.kps, self.normalization, self.num_frames, self.fill = _preparer(artifact)

    def prepare(self, lm: Landmarks) -> np.ndarray:
        return preprocess(lm, self.kps, self.normalization, self.num_frames, fill=self.fill)

    def predict(self, x: np.ndarray) -> list[float]:
        rng = random.Random(hashlib.sha256(x.tobytes()).digest())
        logits = [rng.gauss(0, 1) * rng.uniform(0.5, 4.0) for _ in range(self.num_classes)]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        total = sum(exps)
        return [e / total for e in exps]


class TorchScriptClassifier:
    """model.pt from the artifact. Keypoints, normalization, frame count come from config.json."""

    def __init__(self, artifact: ModelArtifact, device: str | None = None):
        import torch  # lazy: weightless dev artifacts never need it

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = torch.jit.load(str(artifact.weights_file), map_location=self.device).eval()
        self.kps, self.normalization, self.num_frames, self.fill = _preparer(artifact)
        n = len(artifact.labels)
        out = self._logits(np.zeros((self.num_frames, self.kps.size, 2), np.float32))
        if out.shape[-1] != n:
            raise ValueError(f"model outputs {out.shape[-1]} classes, labels.json has {n}")

    def _logits(self, x: np.ndarray):
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x)[None].to(self.device)).float()

    def prepare(self, lm: Landmarks) -> np.ndarray:
        return preprocess(lm, self.kps, self.normalization, self.num_frames, fill=self.fill)

    def predict(self, x: np.ndarray) -> list[float]:
        return self.torch.softmax(self._logits(x)[0], 0).cpu().tolist()


def load_classifier(artifact: ModelArtifact) -> Classifier:
    weights = artifact.weights_file
    if weights is None:
        return FakeClassifier(artifact)
    if weights.suffix == ".onnx":
        raise NotImplementedError("model.onnx is not supported yet; export TorchScript model.pt")
    return TorchScriptClassifier(artifact)


def decode_jpegs(blobs: list[bytes]) -> list[Image.Image]:
    """Decode in memory only (never touches disk). Raises ValueError on a bad image."""
    images = []
    for i, blob in enumerate(blobs):
        try:
            img = Image.open(io.BytesIO(blob))
            img.load()
        except Exception as e:
            raise ValueError(f"frames[{i}] is not a decodable image") from e
        images.append(img)
    return images


@dataclass
class Trace:
    """What one frames request computed: decoded frames, full Holistic landmarks, and the exact
    tensor the classifier consumed (None when it wasn't run, e.g. no_hands)."""

    images: list[Image.Image]
    landmarks: Landmarks
    model_input: np.ndarray | None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class RecognitionService:
    def __init__(
        self,
        artifact: ModelArtifact,
        classifier: Classifier,
        extractor: LandmarkExtractor,
        aspect_ref: float | None = None,
    ):
        self.artifact = artifact
        self.classifier = classifier
        self.extractor = extractor
        # Frame shape the model was trained on (w/h); None = no correction (ASL_ASPECT_REF).
        self.aspect_ref = aspect_ref

    def recognize_frames(
        self, blobs: list[bytes], timestamps_ms: list[int], top_k: int
    ) -> tuple[RecognitionResult, Trace]:
        """Result plus the in-memory intermediates (for the dev debug viewer; never stored)."""
        t0 = time.perf_counter()
        images = decode_jpegs(blobs)
        decode_ms = _ms(t0)
        t1 = time.perf_counter()
        lm = self.extractor.extract(images, timestamps_ms)
        landmarks_ms = _ms(t1)
        frame_size = images[0].size if images else None  # the app sends one size per window
        result, x = self.classify_window(lm, frame_size, top_k, t0, decode_ms, landmarks_ms)
        # The trace keeps the uncorrected landmarks (they overlay the frames).
        return result, Trace(images, lm, x)

    def classify_window(
        self,
        lm: Landmarks,
        frame_size: tuple[int, int] | None,
        top_k: int,
        t0: float,
        decode_ms: float | None = None,
        landmarks_ms: float | None = None,
    ) -> tuple[RecognitionResult, np.ndarray | None]:
        """Classify one push window's uncorrected landmarks; returns the result and model input."""
        if self.aspect_ref is not None and frame_size is not None:
            lm = correct_aspect(lm, *frame_size, self.aspect_ref)
        return self._classify(lm, top_k, t0, decode_ms, landmarks_ms)

    def recognize_landmarks(
        self,
        frames: list[LandmarkFrame],
        top_k: int,
        frame_size: tuple[int, int] | None = None,
    ) -> tuple[RecognitionResult, Trace]:
        """Classify client landmarks; frame_size is the size of the images they come from."""
        t0 = time.perf_counter()
        lm = landmarks.from_frames(frames)
        result, x = self.classify_window(lm, frame_size, top_k, t0)
        return result, Trace([], lm, x)

    def classify(self, lm: Landmarks, top_k: int) -> RecognitionResult:
        """Classify landmarks as given (already aspect-corrected), e.g. one stream segment."""
        return self._classify(lm, top_k, time.perf_counter())[0]

    def _classify(
        self,
        lm: Landmarks,
        top_k: int,
        t0: float,
        decode_ms: float | None = None,
        landmarks_ms: float | None = None,
    ) -> tuple[RecognitionResult, np.ndarray | None]:
        hands_ratio = float(lm.hands_detected().mean())

        predictions: list[Prediction] = []
        inference_ms = None
        x = None
        if hands_ratio < MIN_HANDS_RATIO:
            status, speak_text = "no_hands", FALLBACK_PHRASE
        else:
            t2 = time.perf_counter()
            x = self.classifier.prepare(lm)
            probs = self.classifier.predict(x)
            inference_ms = _ms(t2)
            ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_k]
            labels = self.artifact.labels
            predictions = [
                Prediction(
                    gloss_id=i,
                    gloss=labels[i].gloss,
                    english=labels[i].english,
                    score=probs[i],
                )
                for i in ranked
            ]
            if predictions[0].score >= self.artifact.info.confidence_threshold:
                status, speak_text = "recognized", predictions[0].english
            else:
                status, speak_text = "low_confidence", FALLBACK_PHRASE

        # request_id / client_request_id are filled in by the route.
        result = RecognitionResult(
            request_id="",
            status=status,
            predictions=predictions,
            speak_text=speak_text,
            hands_detected_ratio=hands_ratio,
            model_id=self.artifact.info.model_id,
            timings=StageTimings(
                decode_ms=decode_ms,
                landmarks_ms=landmarks_ms,
                inference_ms=inference_ms,
                total_server_ms=_ms(t0),
            ),
        )
        return result, x
