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
from typing import Protocol

import numpy as np
from PIL import Image, ImageStat

from asl_ml import holistic, landmarks
from asl_ml.landmarks import Landmarks, part_slice
from asl_ml.preprocess import load_keypoint_set, preprocess
from asl_server.artifact import ModelArtifact
from asl_server.schemas import LandmarkFrame, Prediction, RecognitionResult, StageTimings

FALLBACK_PHRASE = "Sorry, I didn't catch that."
# Server policy (not a model detail): below this fraction of frames with a hand -> no_hands.
MIN_HANDS_RATIO = 0.2


class LandmarkExtractor(Protocol):
    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks: ...


class Classifier(Protocol):
    def predict(self, lm: Landmarks) -> list[float]:
        """Return one probability per class (sums to 1)."""
        ...


class HolisticLandmarkExtractor:
    """MediaPipe Holistic: one warm graph for the server's lifetime, reset between clips
    (asl_ml.holistic.WarmHolistic). Requests are serialized on it."""

    def __init__(self):
        self.holistic = holistic.WarmHolistic()

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> Landmarks:
        return self.holistic.extract(
            (np.asarray(img.convert("RGB")) for img in images), timestamps_ms
        )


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


EXTRACTORS = {"holistic": HolisticLandmarkExtractor, "stub": StubLandmarkExtractor}


class FakeClassifier:
    """Deterministic fake: same landmarks in -> same probabilities out."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def predict(self, lm: Landmarks) -> list[float]:
        rng = random.Random(hashlib.sha256(np.nan_to_num(lm.xyz, nan=-1.0).tobytes()).digest())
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
        cfg = artifact.config
        self.kps = load_keypoint_set(cfg["keypoint_set"])
        self.normalization = cfg["normalization"]
        self.num_frames = int(cfg["num_frames"])
        n = len(artifact.labels)
        out = self._logits(np.zeros((self.num_frames, self.kps.size, 2), np.float32))
        if out.shape[-1] != n:
            raise ValueError(f"model outputs {out.shape[-1]} classes, labels.json has {n}")

    def _logits(self, x: np.ndarray):
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x)[None].to(self.device)).float()

    def predict(self, lm: Landmarks) -> list[float]:
        x = preprocess(lm, self.kps, self.normalization, self.num_frames)
        return self.torch.softmax(self._logits(x)[0], 0).cpu().tolist()


def load_classifier(artifact: ModelArtifact) -> Classifier:
    weights = artifact.weights_file
    if weights is None:
        return FakeClassifier(num_classes=len(artifact.labels))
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


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class RecognitionService:
    def __init__(
        self, artifact: ModelArtifact, classifier: Classifier, extractor: LandmarkExtractor
    ):
        self.artifact = artifact
        self.classifier = classifier
        self.extractor = extractor

    def recognize_frames(
        self, blobs: list[bytes], timestamps_ms: list[int], top_k: int
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        images = decode_jpegs(blobs)
        decode_ms = _ms(t0)
        t1 = time.perf_counter()
        lm = self.extractor.extract(images, timestamps_ms)
        landmarks_ms = _ms(t1)
        return self._classify(lm, top_k, t0, decode_ms, landmarks_ms)

    def recognize_landmarks(self, frames: list[LandmarkFrame], top_k: int) -> RecognitionResult:
        t0 = time.perf_counter()
        return self._classify(landmarks.from_frames(frames), top_k, t0)

    def _classify(
        self,
        lm: Landmarks,
        top_k: int,
        t0: float,
        decode_ms: float | None = None,
        landmarks_ms: float | None = None,
    ) -> RecognitionResult:
        hands_ratio = float(lm.hands_detected().mean())

        predictions: list[Prediction] = []
        inference_ms = None
        if hands_ratio < MIN_HANDS_RATIO:
            status, speak_text = "no_hands", FALLBACK_PHRASE
        else:
            t2 = time.perf_counter()
            probs = self.classifier.predict(lm)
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
        return RecognitionResult(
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
