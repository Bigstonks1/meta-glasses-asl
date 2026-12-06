"""Pydantic models mirroring contracts/openapi.yaml (components.schemas). Keep names in sync."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

FrameSource = Literal["glasses", "phone_camera", "mock"]
ErrorCode = Literal[
    "bad_request",
    "unauthorized",
    "payload_too_large",
    "model_not_loaded",
    "not_implemented",
    "session_not_found",
    "internal",
]

Point3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Point4 = Annotated[list[float], Field(min_length=4, max_length=4)]
Hand = Annotated[list[Point3], Field(min_length=21, max_length=21)]
Face = Annotated[list[Point3], Field(min_length=468, max_length=468)]
TopK = Annotated[int, Field(ge=1, le=10)]
Fps = Annotated[float, Field(gt=0, le=60)]


class Error(BaseModel):
    code: ErrorCode
    message: str
    request_id: str | None = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    api_version: str


class ModelInfo(BaseModel):
    model_id: str
    architecture: Literal["stgcn", "transformer", "other"]
    num_classes: int = Field(ge=1)
    num_frames: int
    keypoint_set: str
    confidence_threshold: float = Field(ge=0, le=1)
    trained_at: datetime | None = None


class Gloss(BaseModel):
    id: int = Field(ge=0)
    gloss: str
    english: str


class Vocabulary(BaseModel):
    glosses: list[Gloss]


class FramesMeta(BaseModel):
    session_id: UUID | None = None
    client_request_id: str | None = None
    source: FrameSource
    fps: Fps
    frame_timestamps_ms: list[Annotated[int, Field(ge=0)]] | None = None
    source_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None
    top_k: TopK = 3
    store_landmarks: bool = False


SourceResolution = Annotated[list[Annotated[int, Field(ge=1)]], Field(min_length=2, max_length=2)]


class LandmarkFrame(BaseModel):
    t_ms: int = Field(ge=0)
    pose: Annotated[list[Point4], Field(min_length=33, max_length=33)]
    left_hand: Hand | None = None
    right_hand: Hand | None = None
    face: Face | None = None


class LandmarksRequest(BaseModel):
    session_id: UUID | None = None
    client_request_id: str | None = None
    source: FrameSource
    fps: Fps
    top_k: TopK = 3
    source_resolution: SourceResolution | None = None
    # maxItems (300) is checked in the route so it can return 413 instead of 400.
    frames: list[LandmarkFrame] = Field(min_length=8)


class Prediction(BaseModel):
    gloss_id: int = Field(ge=0)
    gloss: str
    english: str
    score: float = Field(ge=0, le=1)


class StageTimings(BaseModel):
    decode_ms: float | None = None
    landmarks_ms: float | None = None
    inference_ms: float | None = None
    total_server_ms: float


class RecognitionResult(BaseModel):
    request_id: str
    client_request_id: str | None = None
    status: Literal["recognized", "low_confidence", "no_hands"]
    predictions: list[Prediction] = Field(max_length=10)
    speak_text: str
    hands_detected_ratio: float | None = Field(default=None, ge=0, le=1)
    model_id: str
    timings: StageTimings


class LatencyReport(BaseModel):
    request_id: str
    client_request_id: str | None = None
    session_id: UUID | None = None
    source: FrameSource
    capture_start_ms_epoch: int
    capture_end_ms_epoch: int
    request_sent_ms_epoch: int
    response_received_ms_epoch: int
    tts_start_ms_epoch: int | None = None
    frame_count: int | None = Field(default=None, ge=0)
    payload_bytes: int | None = Field(default=None, ge=0)
    network: Literal["wifi", "hotspot", "tunnel", "unknown"] | None = None
    # Contract default is "push"; None (omitted) means push and keeps old log lines unchanged.
    mode: Literal["push", "stream"] | None = None
    segment_id: str | None = None


class SentenceRequest(BaseModel):
    glosses: list[str] = Field(min_length=1, max_length=20)


SessionMode = Literal["stream", "window"]


class StreamSessionRequest(BaseModel):
    client_session_id: str | None = None
    source: FrameSource
    fps: Fps
    top_k: TopK = 3
    mode: SessionMode = "stream"
    store_landmarks: bool = False


class StreamSession(BaseModel):
    session_id: str
    client_session_id: str | None = None
    mode: SessionMode | None = None
    model_id: str
    idle_timeout_s: int = Field(ge=1)
    max_session_s: int = Field(ge=1)
    max_chunk_frames: int = Field(ge=1)
    recommended_chunk_ms: int = Field(ge=1)


class StreamChunkMeta(BaseModel):
    seq: int = Field(ge=0)
    client_request_id: str | None = None
    fps: Fps
    frame_timestamps_ms: list[Annotated[int, Field(ge=0)]]
    source_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None


class StreamLandmarksChunk(BaseModel):
    seq: int = Field(ge=0)
    client_request_id: str | None = None
    fps: Fps
    source_resolution: SourceResolution | None = None
    # maxItems (max_chunk_frames) is checked in the route so it can return 413 instead of 400.
    frames: list[LandmarkFrame] = Field(min_length=1)


class ClientResult(BaseModel):
    status: Literal["recognized", "low_confidence", "no_hands"]
    predictions: list[Prediction] = Field(max_length=10)
    model_id: str
    landmarks_ms: float | None = Field(default=None, ge=0)
    inference_ms: float | None = Field(default=None, ge=0)


class DebugCompareMeta(BaseModel):
    client_request_id: str | None = None
    source: FrameSource
    fps: Fps
    source_resolution: SourceResolution | None = None
    client_landmarks: list[LandmarkFrame] = Field(min_length=8, max_length=90)
    client_landmarker: str | None = None
    client_result: ClientResult | None = None


class PartDistance(BaseModel):
    pose: float | None = None
    left_hand: float | None = None
    right_hand: float | None = None


class HandsRatio(BaseModel):
    server: float = Field(ge=0, le=1)
    client: float = Field(ge=0, le=1)


class DebugCompareResult(BaseModel):
    request_id: str
    client_request_id: str | None = None
    frames: int = Field(ge=0)
    distance: PartDistance
    hand_agreement: float = Field(ge=0, le=1)
    hands_detected_ratio: HandsRatio
    server: RecognitionResult
    from_client_landmarks: RecognitionResult
    client_result: ClientResult | None = None


class WsFramesHeader(BaseModel):
    type: Literal["frames"]
    seq: int = Field(ge=0)
    client_request_id: str | None = None
    fps: Fps
    frame_timestamps_ms: list[Annotated[int, Field(ge=0)]]
    count: int = Field(ge=1)  # maximum (max_chunk_frames) checked in the handler
    source_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None


class WsLandmarks(StreamLandmarksChunk):
    type: Literal["landmarks"]


class WsFinish(BaseModel):
    type: Literal["finish"]
    seq: int = Field(ge=0)
    client_request_id: str | None = None


class WindowFinishMeta(BaseModel):
    seq: int = Field(ge=0)
    client_request_id: str | None = None
    fps: Fps
    frame_timestamps_ms: list[Annotated[int, Field(ge=0)]]
    source_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None


class Segment(BaseModel):
    segment_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    status: Literal["recognized", "low_confidence"]
    predictions: list[Prediction] = Field(max_length=10)
    speak_text: str
    hands_detected_ratio: float | None = Field(default=None, ge=0, le=1)


class StreamChunkResult(BaseModel):
    session_id: str
    request_id: str
    client_request_id: str | None = None
    seq: int | None = Field(default=None, ge=0)
    segments: list[Segment]
    signing: bool
    hands_in_view: bool | None = None
    model_id: str
    timings: StageTimings
