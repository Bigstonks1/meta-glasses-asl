"""Sessions: always-on stream sessions (FR12) and push-to-recognize window sessions.

Stream sessions keep a per-session landmark buffer and a rule-based segmenter.
Window sessions (mode=window) extract each chunk as it arrives with a Holistic tracker of their
own, so one window sent in parts gives the same landmarks as one /v1/recognize/frames request,
and finish() classifies the whole window.

A session takes JPEG frames or landmarks computed on the device (FR13), not both. Both inputs
go through the same de-duplication, segmentation and classification.

Each session keeps, in memory only, the landmarks an open or future segment can still need
(asl_ml.segment.Segmenter.keep_from) and nothing else; frames are decoded, run through the shared
warm Holistic extractor, and dropped. Nothing is written to disk (ASL_LANDMARK_STORE does not
apply to sessions). Sessions end on DELETE, after idle_timeout_s without a chunk, or after
max_session_s; expired sessions are removed lazily on access and by a sweep on every create.

Env (server policy, not model details):
  ASL_STREAM_IDLE_TIMEOUT_S     default 10
  ASL_STREAM_MAX_SESSION_S      default 120
  ASL_STREAM_MAX_CHUNK_FRAMES   default 45
  ASL_STREAM_CHUNK_MS           recommended chunk duration, default 2000
  ASL_WINDOW_CHUNK_MS           recommended chunk duration in window mode, default 500
  ASL_SEGMENTER_CONFIG          segmenter YAML, default configs/segmenter.yaml
"""

import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from asl_ml.landmarks import Landmarks
from asl_ml.preprocess import correct_aspect
from asl_ml.segment import DEFAULT_CONFIG, Segmenter, SegmenterConfig, SegmentSpan, crop
from asl_server.debug_view import StreamDebugPayload
from asl_server.inference import (
    MIN_HANDS_RATIO,
    LandmarkTracker,
    RecognitionService,
    decode_jpegs,
)
from asl_server.schemas import RecognitionResult, Segment, StageTimings, StreamSessionRequest

MIN_WINDOW_FRAMES = 8  # as /v1/recognize/frames


@dataclass(frozen=True)
class StreamSettings:
    idle_timeout_s: int = 10
    max_session_s: int = 120
    max_chunk_frames: int = 45
    recommended_chunk_ms: int = 2000
    window_chunk_ms: int = 500

    @classmethod
    def from_env(cls) -> "StreamSettings":
        env = {
            "idle_timeout_s": "ASL_STREAM_IDLE_TIMEOUT_S",
            "max_session_s": "ASL_STREAM_MAX_SESSION_S",
            "max_chunk_frames": "ASL_STREAM_MAX_CHUNK_FRAMES",
            "recommended_chunk_ms": "ASL_STREAM_CHUNK_MS",
            "window_chunk_ms": "ASL_WINDOW_CHUNK_MS",
        }
        return cls(**{k: int(os.environ[v]) for k, v in env.items() if os.environ.get(v)})


@dataclass
class ChunkOutcome:
    segments: list[Segment]
    signing: bool
    hands_in_view: bool | None
    timings: StageTimings


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def _concat(a: Landmarks, b: Landmarks) -> Landmarks:
    return Landmarks(
        xyz=np.concatenate([a.xyz, b.xyz]),
        pose_visibility=np.concatenate([a.pose_visibility, b.pose_visibility]),
        t_ms=np.concatenate([a.t_ms, b.t_ms]),
    )


Input = Literal["frames", "landmarks"]


@dataclass
class _NewFrames:
    """The landmarks of a chunk's frames that the session has not seen yet."""

    raw: Landmarks  # uncorrected
    frame_size: tuple[int, int] | None
    images: list[Image.Image]
    decode_ms: float | None = None
    landmarks_ms: float | None = None


Reader = Callable[[list[int]], _NewFrames]  # chunk indices of the new frames -> their landmarks


def _take(lm: Landmarks, idx: list[int]) -> Landmarks:
    return Landmarks(xyz=lm.xyz[idx], pose_visibility=lm.pose_visibility[idx], t_ms=lm.t_ms[idx])


@dataclass
class StreamSession:
    session_id: str
    request: StreamSessionRequest
    segmenter: Segmenter
    created: float
    last_seen: float
    buffer: Landmarks | None = None  # frames buffer_start.. (segmenter frame indices)
    buffer_start: int = 0
    last_t: int = -1  # newest t_ms buffered (dedupe of overlapping chunks)
    seen_seqs: set[int] = field(default_factory=set)
    hands_in_view: bool | None = None
    input: Input | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class WindowSession:
    session_id: str
    request: StreamSessionRequest
    tracker: LandmarkTracker
    created: float
    last_seen: float
    raw: Landmarks | None = None  # uncorrected landmarks of every frame so far
    frame_size: tuple[int, int] | None = None
    last_t: int = -1
    seen_seqs: set[int] = field(default_factory=set)
    hands_in_view: bool | None = None
    images: list[Image.Image] = field(default_factory=list)  # kept only for the debug viewer
    input: Input | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


Session = StreamSession | WindowSession


class SessionNotFound(Exception):
    pass


@dataclass
class WindowResult:
    request: StreamSessionRequest
    result: RecognitionResult
    landmarks: Landmarks
    frame_size: tuple[int, int] | None  # None for device landmarks sent without source_resolution
    images: list[Image.Image]  # empty unless the debug viewer is on, or for device landmarks
    model_input: np.ndarray | None
    device: bool  # the landmarks came from the device


def _check_increasing(timestamps: list[int]) -> None:
    if any(b <= a for a, b in zip(timestamps, timestamps[1:], strict=False)):
        raise ValueError("frame_timestamps_ms must be strictly increasing")


def _claim(s: Session, kind: Input) -> None:
    if s.input is None:
        s.input = kind
    elif s.input != kind:
        raise ValueError(f"This session takes {s.input}, not {kind}")


def _close(sessions: list[Session]) -> None:
    for s in sessions:
        if isinstance(s, WindowSession):
            with s.lock:
                s.tracker.close()


class SessionManager:
    def __init__(
        self,
        service: RecognitionService,
        settings: StreamSettings | None = None,
        segmenter_config: SegmenterConfig | None = None,
        clock=time.monotonic,
        on_chunk: Callable[[StreamDebugPayload], None] | None = None,
    ):
        self.service = service
        self.settings = settings or StreamSettings()
        self.segmenter_config = segmenter_config or SegmenterConfig.load(
            os.environ.get("ASL_SEGMENTER_CONFIG") or DEFAULT_CONFIG
        )
        self.clock = clock
        # Dev stream viewer hook (ASL_DEBUG_VIEW): must not block; gets in-memory data only.
        self.on_chunk = on_chunk
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _expired(self, s: Session, now: float) -> bool:
        return (
            now - s.last_seen > self.settings.idle_timeout_s
            or now - s.created > self.settings.max_session_s
        )

    def sweep(self) -> None:
        now = self.clock()
        with self._lock:
            expired = [s for s in self._sessions.values() if self._expired(s, now)]
            for s in expired:
                del self._sessions[s.session_id]
        _close(expired)

    def create(self, req: StreamSessionRequest) -> Session:
        self.sweep()
        now = self.clock()
        sid = str(uuid.uuid4())  # a UUID, so LatencyReport.session_id can carry it
        s: Session
        if req.mode == "window":
            s = WindowSession(sid, req, self.service.extractor.tracker(), now, now)
        else:
            s = StreamSession(
                session_id=sid,
                request=req,
                segmenter=Segmenter(self.segmenter_config, record=self.on_chunk is not None),
                created=now,
                last_seen=now,
            )
        with self._lock:
            self._sessions[s.session_id] = s
        return s

    def chunk_ms(self, s: Session) -> int:
        if isinstance(s, WindowSession):
            return self.settings.window_chunk_ms
        return self.settings.recommended_chunk_ms

    def get(self, session_id: str) -> Session:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is not None and self._expired(s, self.clock()):
                del self._sessions[session_id]
                _close([s])
                s = None
        if s is None:
            raise SessionNotFound(session_id)
        return s

    def _pop(self, session_id: str) -> Session:
        s = self.get(session_id)
        with self._lock:
            self._sessions.pop(session_id, None)
        return s

    def end(self, session_id: str) -> ChunkOutcome:
        s = self._pop(session_id)
        t0 = time.perf_counter()
        if isinstance(s, WindowSession):  # a cancelled window: drop it unclassified
            _close([s])
            return ChunkOutcome([], False, None, StageTimings(total_server_ms=_ms(t0)))
        with s.lock:
            segments, inference_ms = self._emit(s, s.segmenter.flush())
            s.buffer = None
        out = ChunkOutcome(
            segments=segments,
            signing=False,
            hands_in_view=None,
            timings=StageTimings(inference_ms=inference_ms, total_server_ms=_ms(t0)),
        )
        if self.on_chunk is not None:
            self.on_chunk(self._debug(s, None, [], None, [], out, ended=True))
        return out

    def _extend_window(
        self, s: WindowSession, seq: int, timestamps: list[int], read: Reader
    ) -> tuple[float | None, float | None]:
        """Add this chunk's new frames to s.raw (caller holds s.lock); returns the decode and
        landmark times, or None for each when nothing was new."""
        s.last_seen = self.clock()
        if seq in s.seen_seqs:
            return None, None
        s.seen_seqs.add(seq)
        new = [i for i, t in enumerate(timestamps) if t > s.last_t]
        if not new:
            return None, None
        got = read(new)
        s.frame_size = s.frame_size or got.frame_size
        s.raw = got.raw if s.raw is None else _concat(s.raw, got.raw)
        if self.on_chunk is not None:
            s.images.extend(got.images)
        s.last_t = int(got.raw.t_ms[-1])
        s.hands_in_view = bool(got.raw.hands_detected()[-1])
        return got.decode_ms, got.landmarks_ms

    def _frames_reader(
        self, s: Session, blobs: list[bytes], timestamps: list[int], t0: float
    ) -> Reader:
        def read(new: list[int]) -> _NewFrames:
            images = decode_jpegs([blobs[i] for i in new])
            decode_ms = _ms(t0)
            t1 = time.perf_counter()
            extract = (
                s.tracker.extract
                if isinstance(s, WindowSession)
                else self.service.extractor.extract
            )
            raw = extract(images, [timestamps[i] for i in new])
            return _NewFrames(raw, images[0].size, images, decode_ms, _ms(t1))

        return read

    def finish(
        self, session_id: str, seq: int, blobs: list[bytes], timestamps: list[int]
    ) -> WindowResult:
        """Extract the last frames, classify the whole window, and end the session.
        Raises SessionNotFound, or ValueError for a stream session, a bad image, non-increasing
        timestamps, frames sent to a landmarks session, or fewer than MIN_WINDOW_FRAMES frames
        in the window."""
        t0 = time.perf_counter()
        _check_increasing(timestamps)
        s = self.get(session_id)
        if not isinstance(s, WindowSession):
            raise ValueError("Not a window session (create it with mode: window)")
        self._pop(session_id)
        try:
            with s.lock:
                if blobs:
                    _claim(s, "frames")
                read = self._frames_reader(s, blobs, timestamps, t0)
                decode_ms, landmarks_ms = self._extend_window(s, seq, timestamps, read)
                n = 0 if s.raw is None else len(s.raw)
                if s.raw is None or n < MIN_WINDOW_FRAMES:
                    raise ValueError(f"Need at least {MIN_WINDOW_FRAMES} frames, got {n}")
                result, model_input = self.service.classify_window(
                    s.raw, s.frame_size, s.request.top_k, t0, decode_ms, landmarks_ms
                )
                return WindowResult(
                    s.request,
                    result,
                    s.raw,
                    s.frame_size,
                    s.images,
                    model_input,
                    s.input == "landmarks",
                )
        finally:
            _close([s])

    def process_chunk(
        self, s: Session, seq: int, blobs: list[bytes], timestamps: list[int]
    ) -> ChunkOutcome:
        """Decode, extract, de-duplicate by t_ms; for a stream session also segment and classify
        finished segments. Raises ValueError on a bad image, non-increasing timestamps, or a
        session that takes landmarks."""
        t0 = time.perf_counter()
        _check_increasing(timestamps)
        read = self._frames_reader(s, blobs, timestamps, t0)
        return self._process(s, "frames", seq, timestamps, read, t0)

    def process_landmarks(
        self, s: Session, seq: int, lm: Landmarks, frame_size: tuple[int, int] | None
    ) -> ChunkOutcome:
        """As process_chunk, for landmarks computed on the device from images of frame_size.
        Raises ValueError on non-increasing t_ms or a session that takes frames."""
        t0 = time.perf_counter()
        timestamps = [int(t) for t in lm.t_ms]
        _check_increasing(timestamps)

        def read(new: list[int]) -> _NewFrames:
            return _NewFrames(_take(lm, new), frame_size, [])

        return self._process(s, "landmarks", seq, timestamps, read, t0)

    def _process(
        self, s: Session, kind: Input, seq: int, timestamps: list[int], read: Reader, t0: float
    ) -> ChunkOutcome:
        if isinstance(s, WindowSession):
            with s.lock:
                _claim(s, kind)
                decode_ms, landmarks_ms = self._extend_window(s, seq, timestamps, read)
                timings = StageTimings(
                    decode_ms=decode_ms, landmarks_ms=landmarks_ms, total_server_ms=_ms(t0)
                )
                return ChunkOutcome([], False, s.hands_in_view, timings)
        with s.lock:
            _claim(s, kind)
            s.last_seen = self.clock()
            if seq in s.seen_seqs:  # retry of a chunk already processed: no new segments
                return ChunkOutcome(
                    [], s.segmenter.signing, s.hands_in_view, StageTimings(total_server_ms=_ms(t0))
                )
            new = [i for i, t in enumerate(timestamps) if t > s.last_t]
            decode_ms = landmarks_ms = None
            spans: list[SegmentSpan] = []
            images, raw_lm = [], None
            if new:
                got = read(new)
                images, raw_lm = got.images, got.raw
                decode_ms, landmarks_ms = got.decode_ms, got.landmarks_ms
                lm = got.raw
                if self.service.aspect_ref is not None and got.frame_size is not None:
                    lm = correct_aspect(lm, *got.frame_size, self.service.aspect_ref)
                s.buffer = lm if s.buffer is None else _concat(s.buffer, lm)
                s.last_t = int(lm.t_ms[-1])
                s.hands_in_view = bool(lm.hands_detected()[-1])
                spans = s.segmenter.push(lm)
            s.seen_seqs.add(seq)
            segments, inference_ms = self._emit(s, spans)
            if s.buffer is not None:  # keep only what an open or future segment can need
                keep = s.segmenter.trim()
                if keep > s.buffer_start:
                    s.buffer = crop(s.buffer, keep - s.buffer_start, len(s.buffer) - 1)
                    s.buffer_start = keep
            out = ChunkOutcome(
                segments,
                s.segmenter.signing,
                s.hands_in_view,
                StageTimings(
                    decode_ms=decode_ms,
                    landmarks_ms=landmarks_ms,
                    inference_ms=inference_ms,
                    total_server_ms=_ms(t0),
                ),
            )
            if self.on_chunk is not None:
                ts = [timestamps[i] for i in new]
                self.on_chunk(self._debug(s, seq, images, raw_lm, ts, out, ended=False))
            return out

    def _debug(self, s, seq, images, raw_lm, ts, out: ChunkOutcome, ended) -> StreamDebugPayload:
        return StreamDebugPayload(
            session_id=s.session_id,
            seq=seq,
            images=images,
            landmarks=raw_lm,
            timestamps_ms=ts,
            trace=s.segmenter.take_trace(),
            segments=out.segments,
            signing=out.signing,
            timings=out.timings,
            motion_threshold=self.segmenter_config.motion_threshold,
            source=s.request.source,
            ended=ended,
        )

    def _emit(
        self, s: StreamSession, spans: list[SegmentSpan]
    ) -> tuple[list[Segment], float | None]:
        if not spans or s.buffer is None:
            return [], None
        t2 = time.perf_counter()
        out = []
        for sp in spans:
            lm = crop(s.buffer, sp.start - s.buffer_start, sp.end - s.buffer_start)
            r = self.service.classify(lm, s.request.top_k)
            if r.status == "no_hands" or (r.hands_detected_ratio or 0) < MIN_HANDS_RATIO:
                continue  # segments without hands are never emitted
            out.append(
                Segment(
                    segment_id=f"seg_{uuid.uuid4().hex[:12]}",
                    start_ms=sp.start_ms,
                    end_ms=sp.end_ms,
                    status=r.status,
                    predictions=r.predictions,
                    speak_text=r.speak_text,
                    hands_detected_ratio=r.hands_detected_ratio,
                )
            )
        return out, _ms(t2)
