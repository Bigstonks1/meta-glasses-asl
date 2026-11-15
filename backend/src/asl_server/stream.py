"""Always-on stream sessions (FR12): per-session landmark buffer + rule-based segmenter.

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
  ASL_SEGMENTER_CONFIG          segmenter YAML, default configs/segmenter.yaml
"""

import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from asl_ml.landmarks import Landmarks
from asl_ml.preprocess import correct_aspect
from asl_ml.segment import DEFAULT_CONFIG, Segmenter, SegmenterConfig, SegmentSpan, crop
from asl_server.debug_view import StreamDebugPayload
from asl_server.inference import MIN_HANDS_RATIO, RecognitionService, decode_jpegs
from asl_server.schemas import Segment, StageTimings, StreamSessionRequest


@dataclass(frozen=True)
class StreamSettings:
    idle_timeout_s: int = 10
    max_session_s: int = 120
    max_chunk_frames: int = 45
    recommended_chunk_ms: int = 2000

    @classmethod
    def from_env(cls) -> "StreamSettings":
        env = {
            "idle_timeout_s": "ASL_STREAM_IDLE_TIMEOUT_S",
            "max_session_s": "ASL_STREAM_MAX_SESSION_S",
            "max_chunk_frames": "ASL_STREAM_MAX_CHUNK_FRAMES",
            "recommended_chunk_ms": "ASL_STREAM_CHUNK_MS",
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
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionNotFound(Exception):
    pass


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
        self._sessions: dict[str, StreamSession] = {}
        self._lock = threading.Lock()

    def _expired(self, s: StreamSession, now: float) -> bool:
        return (
            now - s.last_seen > self.settings.idle_timeout_s
            or now - s.created > self.settings.max_session_s
        )

    def sweep(self) -> None:
        now = self.clock()
        with self._lock:
            for sid in [k for k, s in self._sessions.items() if self._expired(s, now)]:
                del self._sessions[sid]

    def create(self, req: StreamSessionRequest) -> StreamSession:
        self.sweep()
        now = self.clock()
        s = StreamSession(
            session_id=str(uuid.uuid4()),  # a UUID, so LatencyReport.session_id can carry it
            request=req,
            segmenter=Segmenter(self.segmenter_config, record=self.on_chunk is not None),
            created=now,
            last_seen=now,
        )
        with self._lock:
            self._sessions[s.session_id] = s
        return s

    def get(self, session_id: str) -> StreamSession:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is not None and self._expired(s, self.clock()):
                del self._sessions[session_id]
                s = None
        if s is None:
            raise SessionNotFound(session_id)
        return s

    def end(self, session_id: str) -> ChunkOutcome:
        s = self.get(session_id)
        with self._lock:
            self._sessions.pop(session_id, None)
        t0 = time.perf_counter()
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

    def process_chunk(
        self, s: StreamSession, seq: int, blobs: list[bytes], timestamps: list[int]
    ) -> ChunkOutcome:
        """Decode, extract, de-duplicate by t_ms, segment, classify finished segments.
        Raises ValueError on a bad image or non-increasing timestamps."""
        t0 = time.perf_counter()
        if any(b <= a for a, b in zip(timestamps, timestamps[1:], strict=False)):
            raise ValueError("frame_timestamps_ms must be strictly increasing")
        with s.lock:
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
                images = decode_jpegs([blobs[i] for i in new])
                decode_ms = _ms(t0)
                t1 = time.perf_counter()
                lm = raw_lm = self.service.extractor.extract(images, [timestamps[i] for i in new])
                landmarks_ms = _ms(t1)
                if self.service.aspect_ref is not None:
                    w, h = images[0].size
                    lm = correct_aspect(lm, w, h, self.service.aspect_ref)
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
