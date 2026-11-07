"""Recognition pipeline: decode -> landmarks -> classifier -> top-k + threshold.

Two seams the real implementation will fill in:
- LandmarkExtractor: StubLandmarkExtractor today, MediaPipe Holistic later.
- Classifier: FakeClassifier today, the TorchScript/ONNX model from the artifact later.
"""

import hashlib
import io
import json
import math
import random
import time
from typing import Protocol

from PIL import Image, ImageStat

from asl_server.artifact import ModelArtifact
from asl_server.schemas import LandmarkFrame, Prediction, RecognitionResult, StageTimings

FALLBACK_PHRASE = "Sorry, I didn't catch that."
# Server policy (not a model detail): below this fraction of frames with a hand -> no_hands.
MIN_HANDS_RATIO = 0.2


class LandmarkExtractor(Protocol):
    def extract(
        self, images: list[Image.Image], timestamps_ms: list[int]
    ) -> list[LandmarkFrame]: ...


class Classifier(Protocol):
    def predict(self, frames: list[LandmarkFrame]) -> list[float]:
        """Return one probability per class (sums to 1)."""
        ...


class StubLandmarkExtractor:
    """Placeholder for MediaPipe Holistic. Deterministic, content-dependent fake landmarks.

    A frame "has hands" unless it is near-black (mean luminance < 16/255), so all-black
    frames exercise the no_hands path without real hand detection.
    """

    def extract(self, images: list[Image.Image], timestamps_ms: list[int]) -> list[LandmarkFrame]:
        frames = []
        for img, t in zip(images, timestamps_ms, strict=True):
            lum = ImageStat.Stat(img.convert("L")).mean[0] / 255
            hand = [[lum, 0.5, 0.0]] * 21 if lum >= 16 / 255 else None
            frames.append(LandmarkFrame(t_ms=t, pose=[[lum, 0.5, 0.0, 1.0]] * 33, right_hand=hand))
        return frames


class FakeClassifier:
    """Deterministic fake: same landmarks in -> same probabilities out."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def predict(self, frames: list[LandmarkFrame]) -> list[float]:
        payload = json.dumps([f.model_dump() for f in frames], sort_keys=True).encode()
        rng = random.Random(hashlib.sha256(payload).digest())
        logits = [rng.gauss(0, 1) * rng.uniform(0.5, 4.0) for _ in range(self.num_classes)]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        total = sum(exps)
        return [e / total for e in exps]


def load_classifier(artifact: ModelArtifact) -> Classifier:
    if artifact.weights_file is not None:
        raise NotImplementedError(
            f"Loading real weights ({artifact.weights_file.name}) is not implemented yet"
        )
    return FakeClassifier(num_classes=len(artifact.labels))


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
        frames = self.extractor.extract(images, timestamps_ms)
        landmarks_ms = _ms(t1)
        return self._classify(frames, top_k, t0, decode_ms, landmarks_ms)

    def recognize_landmarks(self, frames: list[LandmarkFrame], top_k: int) -> RecognitionResult:
        return self._classify(frames, top_k, time.perf_counter())

    def _classify(
        self,
        frames: list[LandmarkFrame],
        top_k: int,
        t0: float,
        decode_ms: float | None = None,
        landmarks_ms: float | None = None,
    ) -> RecognitionResult:
        with_hands = sum(1 for f in frames if f.left_hand is not None or f.right_hand is not None)
        hands_ratio = with_hands / len(frames)

        predictions: list[Prediction] = []
        inference_ms = None
        if hands_ratio < MIN_HANDS_RATIO:
            status, speak_text = "no_hands", FALLBACK_PHRASE
        else:
            t2 = time.perf_counter()
            probs = self.classifier.predict(frames)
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
