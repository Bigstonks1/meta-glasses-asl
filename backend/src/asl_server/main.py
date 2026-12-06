"""FastAPI app implementing contracts/openapi.yaml.

Env:
  ASL_MODEL_DIR      model artifact dir (labels.json + config.json [+ model.pt]).
                     Unset -> 503 model_not_loaded.
  ASL_LANDMARKS      landmark extractor for /v1/recognize/frames: holistic (default) | stub.
  ASL_API_KEY        if set, every request must send a matching X-API-Key header.
  ASL_TELEMETRY_LOG  JSONL file for POST /v1/telemetry/latency (default: <repo>/data/telemetry/).
  ASL_SERVER_TIMINGS_LOG  JSONL of per-request server stage timings, keyed by request_id
                     (default: server_timings.jsonl next to the telemetry log). No frames or
                     landmarks. Joined with the telemetry by `python -m asl_server.latency`.
  ASL_CORS_ORIGINS   comma-separated browser origins allowed by CORS (default: Expo web dev on
                     localhost/127.0.0.1:8091). "*" allows any origin; empty disables CORS.
  ASL_DEBUG_VIEW     1 -> dev-only OpenCV window showing what the model received for the latest
                     push recognition (asl_server.debug_view). In memory only. Off by default.
  ASL_ASPECT_REF     frame shape the model was trained on, e.g. 4:3 (ASL Citizen: 99.6% of
                     train clips are 640x480). If set, /v1/recognize/frames rescales landmark y
                     so frames of any shape match it (asl_ml.preprocess.correct_aspect).
                     Unset -> no correction. Not applied to /v1/recognize/landmarks.
  ASL_LANDMARK_STORE directory for the glasses test set. If set, frames requests with
                     store_landmarks: true have their raw landmarks (never frames) saved there
                     (asl_server.landmark_store). Unset -> such requests are answered, not stored.
                     Never applies to stream sessions.
  ASL_STREAM_*, ASL_SEGMENTER_CONFIG  stream-session limits and segmenter YAML (asl_server.stream).
"""

import json
import logging
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartParser

from asl_ml.landmarks import from_frames
from asl_ml.preprocess import parse_aspect
from asl_server import API_VERSION
from asl_server.artifact import load_artifact
from asl_server.compare import compare
from asl_server.debug_view import DebugPayload, DebugViewer
from asl_server.inference import EXTRACTORS, RecognitionService, Trace, load_classifier
from asl_server.landmark_store import LandmarkStore
from asl_server.schemas import (
    DebugCompareMeta,
    DebugCompareResult,
    ErrorCode,
    FramesMeta,
    HandsRatio,
    Health,
    LandmarksRequest,
    LatencyReport,
    ModelInfo,
    PartDistance,
    RecognitionResult,
    StreamChunkMeta,
    StreamChunkResult,
    StreamLandmarksChunk,
    StreamSession,
    StreamSessionRequest,
    Vocabulary,
    WindowFinishMeta,
    WsFinish,
    WsFramesHeader,
    WsLandmarks,
)
from asl_server.stream import SessionManager, SessionNotFound, StreamSettings, WindowSession

log = logging.getLogger("asl_server")

MIN_FRAMES = 8
MAX_FRAMES = 90
TOP_K = 3  # contract default
MAX_LANDMARK_FRAMES = 300
MAX_BODY_BYTES = 32 * 1024 * 1024
# Starlette spools uploads > spool_max_size to a temp file. Raise it to the body cap so
# frames are always held in memory (privacy rule: never write raw frames to disk).
MultiPartParser.spool_max_size = MAX_BODY_BYTES

# Expo web dev server (mobile/ Playwright suite). No cookies are used, so no credentials.
DEFAULT_CORS_ORIGINS = "http://localhost:8091,http://127.0.0.1:8091"
DEFAULT_TELEMETRY_LOG = Path(__file__).resolve().parents[3] / "data/telemetry/latency.jsonl"


class APIError(Exception):
    def __init__(self, status: int, code: ErrorCode, message: str):
        self.status, self.code, self.message = status, code, message


def _error(request: Request, status: int, code: ErrorCode, message: str) -> JSONResponse:
    body = {"code": code, "message": message}
    request_id = getattr(request.state, "request_id", None)
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(body, status_code=status)


@dataclass(frozen=True)
class Call:
    """One HTTP request or WebSocket message: its server request id and path, for the logs."""

    request_id: str
    path: str


def _call(request: Request) -> Call:
    return Call(request.state.request_id, request.url.path)


def _dump(model) -> dict:
    # Optional fields are omitted rather than sent as null (the contract doesn't allow null).
    return model.model_dump(mode="json", exclude_none=True)


def _json(model, status_code: int = 200) -> JSONResponse:
    return JSONResponse(_dump(model), status_code=status_code)


def _size(source_resolution: list[int] | None) -> tuple[int, int] | None:
    if not source_resolution:
        return None
    w, h = source_resolution
    return w, h


def _validation_message(errors) -> str:
    return (
        "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors)
        or "invalid request"
    )


async def _read_frames_form[M: BaseModel](
    request: Request, meta_model: type[M], min_frames: int, max_frames: int
) -> tuple[M, list[bytes]]:
    """Parse a multipart frames body: the JSON `meta` part and the JPEG `frames` parts."""
    try:
        form = await request.form(max_files=max_frames + 1, max_part_size=MAX_BODY_BYTES)
    except StarletteHTTPException as e:
        if "files" in str(e.detail).lower():
            raise APIError(413, "payload_too_large", f"At most {max_frames} frames") from e
        raise APIError(400, "bad_request", f"Invalid multipart body: {e.detail}") from e
    raw_meta = form.get("meta")
    if raw_meta is None:
        raise APIError(400, "bad_request", "Missing 'meta' part")
    if isinstance(raw_meta, UploadFile):
        raw_meta = (await raw_meta.read()).decode("utf-8", errors="replace")
    try:
        meta = meta_model.model_validate(json.loads(raw_meta))
    except json.JSONDecodeError as e:
        raise APIError(400, "bad_request", f"meta is not valid JSON: {e}") from e
    except ValidationError as e:
        raise APIError(400, "bad_request", "meta." + _validation_message(e.errors())) from e
    parts = form.getlist("frames")
    if len(parts) > max_frames:
        raise APIError(413, "payload_too_large", f"At most {max_frames} frames")
    if len(parts) < min_frames:
        unit = "frame" if min_frames == 1 else "frames"
        raise APIError(400, "bad_request", f"Need at least {min_frames} {unit}")
    if not all(isinstance(p, UploadFile) for p in parts):
        raise APIError(400, "bad_request", "Each 'frames' part must be a JPEG file")
    return meta, [await p.read() for p in parts]


def create_app(
    model_dir: str | None = None,
    api_key: str | None = None,
    telemetry_log: str | Path | None = None,
    landmarks: str | None = None,
    cors_origins: str | None = None,
    timings_log: str | Path | None = None,
    debug_viewer: DebugViewer | None = None,
    aspect_ref: str | None = None,
    landmark_store: str | Path | None = None,
    stream_settings: StreamSettings | None = None,
) -> FastAPI:
    model_dir = model_dir if model_dir is not None else os.environ.get("ASL_MODEL_DIR")
    api_key = api_key if api_key is not None else os.environ.get("ASL_API_KEY")
    landmarks = landmarks or os.environ.get("ASL_LANDMARKS") or "holistic"
    if landmarks not in EXTRACTORS:
        raise ValueError(f"ASL_LANDMARKS must be one of {sorted(EXTRACTORS)}, got {landmarks!r}")
    telemetry_log = Path(
        telemetry_log or os.environ.get("ASL_TELEMETRY_LOG") or DEFAULT_TELEMETRY_LOG
    )
    timings_log = Path(
        timings_log
        or os.environ.get("ASL_SERVER_TIMINGS_LOG")
        or telemetry_log.parent / "server_timings.jsonl"
    )
    timings_lock = threading.Lock()
    if cors_origins is None:
        cors_origins = os.environ.get("ASL_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in cors_origins.split(",") if o.strip()]

    aspect_ref = aspect_ref if aspect_ref is not None else os.environ.get("ASL_ASPECT_REF", "")
    aspect = parse_aspect(aspect_ref) if aspect_ref.strip() else None

    if landmark_store is None:
        landmark_store = os.environ.get("ASL_LANDMARK_STORE") or None
    store = LandmarkStore(landmark_store) if landmark_store else None
    if store is not None:
        log.warning("ASL_LANDMARK_STORE: storing opted-in landmarks in %s", store.root)

    service: RecognitionService | None = None
    if model_dir:
        artifact = load_artifact(model_dir)
        service = RecognitionService(
            artifact, load_classifier(artifact), EXTRACTORS[landmarks](), aspect_ref=aspect
        )
        log.info(
            "loaded model %s from %s (landmarks: %s, aspect correction: %s)",
            artifact.info.model_id,
            model_dir,
            landmarks,
            aspect_ref or "off",
        )
    else:
        log.warning("ASL_MODEL_DIR not set: recognition endpoints will return 503")

    if debug_viewer is None and os.environ.get("ASL_DEBUG_VIEW") == "1" and service is not None:
        debug_viewer = DebugViewer()
    if debug_viewer is not None:
        debug_viewer.start()
        log.warning("ASL_DEBUG_VIEW: dev debug window on (in memory only)")

    stream_settings = stream_settings or StreamSettings.from_env()
    sessions = (
        SessionManager(
            service,
            stream_settings,
            on_chunk=debug_viewer.submit_stream if debug_viewer is not None else None,
        )
        if service is not None
        else None
    )

    app = FastAPI(title="GlassSign Recognition API", version=API_VERSION)
    app.state.debug_viewer = debug_viewer
    app.state.sessions = sessions

    def require_model() -> RecognitionService:
        if service is None:
            raise APIError(503, "model_not_loaded", "No model loaded (set ASL_MODEL_DIR)")
        return service

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        if api_key and not secrets.compare_digest(request.headers.get("x-api-key", ""), api_key):
            return _error(request, 401, "unauthorized", "Missing or invalid X-API-Key")
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return _error(request, 413, "payload_too_large", "Request body too large")
        return await call_next(request)

    # Added last = outermost: answers preflights before the API-key check (browsers never send
    # X-API-Key on a preflight) and adds CORS headers to error responses too.
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        return _error(request, exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return _error(request, 400, "bad_request", _validation_message(exc.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        code = "internal" if exc.status_code >= 500 else "bad_request"
        return _error(request, exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(request, 500, "internal", "Internal server error")

    @app.get("/v1/health", response_model=Health)
    def get_health():
        return _json(
            Health(
                status="ok" if service else "degraded",
                model_loaded=service is not None,
                api_version=API_VERSION,
            )
        )

    @app.get("/v1/model", response_model=ModelInfo)
    def get_model():
        return _json(require_model().artifact.info)

    @app.get("/v1/vocabulary", response_model=Vocabulary)
    def get_vocabulary():
        return _json(Vocabulary(glosses=require_model().artifact.labels))

    @app.post("/v1/recognize/frames", response_model=RecognitionResult)
    async def recognize_frames(request: Request):
        svc = require_model()
        meta, blobs = await _read_frames_form(request, FramesMeta, MIN_FRAMES, MAX_FRAMES)
        timestamps = meta.frame_timestamps_ms
        if timestamps is None:
            timestamps = [round(i * 1000 / meta.fps) for i in range(len(blobs))]
        elif len(timestamps) != len(blobs):
            raise APIError(400, "bad_request", "frame_timestamps_ms length != number of frames")

        try:
            # Off the event loop: MediaPipe takes ~0.5-1 s, and /v1/health should stay responsive.
            result, trace = await run_in_threadpool(
                svc.recognize_frames, blobs, timestamps, meta.top_k
            )
        except ValueError as e:
            raise APIError(400, "bad_request", str(e)) from e
        response = _json(_result(_call(request), result, meta.client_request_id))
        if meta.store_landmarks:
            if store is None:
                log.warning("store_landmarks requested but ASL_LANDMARK_STORE is unset: not stored")
            else:
                await run_in_threadpool(
                    store.save,
                    request_id=request.state.request_id,
                    lm=trace.landmarks,
                    fps=meta.fps,
                    frame_size=trace.images[0].size,
                    source=meta.source,
                    session_id=str(meta.session_id) if meta.session_id else None,
                    client_request_id=meta.client_request_id,
                    hands_detected_ratio=result.hands_detected_ratio,
                )
        show(_call(request), trace, result, timestamps, meta.source, meta.fps)
        return response

    @app.post("/v1/recognize/landmarks", response_model=RecognitionResult)
    def recognize_landmarks(request: Request, body: LandmarksRequest):
        svc = require_model()
        if len(body.frames) > MAX_LANDMARK_FRAMES:
            raise APIError(413, "payload_too_large", f"At most {MAX_LANDMARK_FRAMES} frames")
        size = _size(body.source_resolution)
        result, trace = svc.recognize_landmarks(body.frames, body.top_k, size)
        call = _call(request)
        response = _json(_result(call, result, body.client_request_id))
        timestamps = [f.t_ms for f in body.frames]
        show(call, trace, result, timestamps, body.source, body.fps)
        return response

    @app.post("/v1/telemetry/latency", status_code=204)
    def report_latency(report: LatencyReport):
        line = report.model_dump_json(exclude_none=True)
        log.info("latency %s", line)
        telemetry_log.parent.mkdir(parents=True, exist_ok=True)
        with telemetry_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return Response(status_code=204)

    # --- stream sessions (FR12) -----------------------------------------------------------

    def require_sessions() -> SessionManager:
        require_model()
        assert sessions is not None
        return sessions

    def session_not_found(e: SessionNotFound) -> APIError:
        return APIError(404, "session_not_found", "Unknown session, or it ended or timed out")

    def _chunk_result(call: Call, session_id, outcome, seq=None, client_request_id=None):
        result = StreamChunkResult(
            session_id=session_id,
            request_id=call.request_id,
            client_request_id=client_request_id,
            seq=seq,
            segments=outcome.segments,
            signing=outcome.signing,
            hands_in_view=outcome.hands_in_view,
            model_id=service.artifact.info.model_id,
            timings=outcome.timings,
        )
        _log_timings(call, client_request_id, "stream", result.timings)
        log.info(
            "stream %s seq=%s segments=%s signing=%s timings=%s",
            session_id,
            seq,
            [(g.segment_id, g.status, g.speak_text) for g in result.segments],
            result.signing,
            result.timings.model_dump(exclude_none=True),
        )
        return result

    @app.post("/v1/sessions", response_model=StreamSession, status_code=201)
    def create_stream_session(body: StreamSessionRequest):
        mgr = require_sessions()
        s = mgr.create(body)
        cfg = mgr.settings
        log.info("%s session %s started (source=%s)", body.mode, s.session_id, body.source)
        return _json(
            StreamSession(
                session_id=s.session_id,
                client_session_id=body.client_session_id,
                mode=body.mode,
                model_id=service.artifact.info.model_id,
                idle_timeout_s=cfg.idle_timeout_s,
                max_session_s=cfg.max_session_s,
                max_chunk_frames=cfg.max_chunk_frames,
                recommended_chunk_ms=mgr.chunk_ms(s),
            ),
            status_code=201,
        )

    @app.post("/v1/sessions/{session_id}/frames", response_model=StreamChunkResult)
    async def post_stream_chunk(request: Request, session_id: str):
        mgr = require_sessions()
        try:
            session = mgr.get(session_id)
        except SessionNotFound as e:
            raise session_not_found(e) from e
        meta, blobs = await _read_frames_form(
            request, StreamChunkMeta, 1, mgr.settings.max_chunk_frames
        )
        if len(meta.frame_timestamps_ms) != len(blobs):
            raise APIError(400, "bad_request", "frame_timestamps_ms length != number of frames")
        try:
            outcome = await run_in_threadpool(
                mgr.process_chunk, session, meta.seq, blobs, meta.frame_timestamps_ms
            )
        except ValueError as e:
            raise APIError(400, "bad_request", str(e)) from e
        return _json(
            _chunk_result(_call(request), session_id, outcome, meta.seq, meta.client_request_id)
        )

    @app.post("/v1/sessions/{session_id}/recognize", response_model=RecognitionResult)
    async def finish_window_session(request: Request, session_id: str):
        mgr = require_sessions()
        meta, blobs = await _read_frames_form(
            request, WindowFinishMeta, 0, mgr.settings.max_chunk_frames
        )
        if len(meta.frame_timestamps_ms) != len(blobs):
            raise APIError(400, "bad_request", "frame_timestamps_ms length != number of frames")
        try:
            out = await run_in_threadpool(
                mgr.finish, session_id, meta.seq, blobs, meta.frame_timestamps_ms
            )
        except SessionNotFound as e:
            raise session_not_found(e) from e
        except ValueError as e:
            raise APIError(400, "bad_request", str(e)) from e
        call = _call(request)
        result = _result(call, out.result, meta.client_request_id)
        await _after_window(call, out, meta.fps, meta.client_request_id)
        return _json(result)

    @app.websocket("/v1/sessions/{session_id}/ws")
    async def session_socket(ws: WebSocket, session_id: str):
        """One session over a WebSocket (contract x-websocket): same results as the HTTP routes."""
        await ws.accept()
        path = f"/v1/sessions/{session_id}/ws"

        async def reject(code: ErrorCode, message: str, close: int | None = None) -> None:
            await ws.send_json({"type": "error", "code": code, "message": message})
            if close is not None:
                await ws.close(close)

        if api_key and not secrets.compare_digest(ws.headers.get("x-api-key", ""), api_key):
            return await reject("unauthorized", "Missing or invalid X-API-Key", 1008)
        if sessions is None:
            return await reject("model_not_loaded", "No model loaded (set ASL_MODEL_DIR)", 1011)
        try:
            session = sessions.get(session_id)
        except SessionNotFound:
            return await reject(
                "session_not_found", "Unknown session, or it ended or timed out", 1008
            )

        async def receive() -> str | bytes:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            return msg["text"] if msg.get("text") is not None else msg["bytes"]

        ended = False
        try:
            while True:
                raw = await receive()
                call = Call(uuid.uuid4().hex, path)
                kind = None
                try:
                    if isinstance(raw, bytes):
                        raise ValueError("Expected a JSON message, got binary data")
                    msg = json.loads(raw)
                    kind = msg.get("type") if isinstance(msg, dict) else None
                    if kind == "frames":
                        h = WsFramesHeader.model_validate(msg)
                        if h.count > sessions.settings.max_chunk_frames:
                            await reject(
                                "payload_too_large",
                                f"At most {sessions.settings.max_chunk_frames} frames",
                            )
                            continue
                        if h.count != len(h.frame_timestamps_ms):
                            raise ValueError("frame_timestamps_ms length != count")
                        blobs = [await receive() for _ in range(h.count)]
                        if not all(isinstance(b, bytes) for b in blobs):
                            raise ValueError("Expected one binary JPEG message per frame")
                        outcome = await run_in_threadpool(
                            sessions.process_chunk, session, h.seq, blobs, h.frame_timestamps_ms
                        )
                        r = _chunk_result(call, session_id, outcome, h.seq, h.client_request_id)
                        await ws.send_json({"type": "chunk_result", **_dump(r)})
                    elif kind == "finish":
                        f = WsFinish.model_validate(msg)
                        ended = True
                        if isinstance(session, WindowSession):
                            out = await run_in_threadpool(
                                sessions.finish, session_id, f.seq, [], []
                            )
                            result = _result(call, out.result, f.client_request_id)
                            await _after_window(call, out, session.request.fps, f.client_request_id)
                            await ws.send_json({"type": "result", **_dump(result)})
                        else:
                            r = _chunk_result(call, session_id, sessions.end(session_id))
                            await ws.send_json({"type": "ended", **_dump(r)})
                        await ws.close(1000)
                        return
                    elif kind == "landmarks":
                        c = WsLandmarks.model_validate(msg)
                        if len(c.frames) > sessions.settings.max_chunk_frames:
                            await reject(
                                "payload_too_large",
                                f"At most {sessions.settings.max_chunk_frames} frames",
                            )
                            continue
                        outcome = await run_in_threadpool(
                            sessions.process_landmarks,
                            session,
                            c.seq,
                            from_frames(c.frames),
                            _size(c.source_resolution),
                        )
                        r = _chunk_result(call, session_id, outcome, c.seq, c.client_request_id)
                        await ws.send_json({"type": "chunk_result", **_dump(r)})
                    else:
                        raise ValueError("type must be frames, landmarks or finish")
                except (json.JSONDecodeError, ValidationError, ValueError) as e:
                    # A failed finish has already ended the session (as on the HTTP route).
                    await reject("bad_request", str(e), 1000 if kind == "finish" else None)
                    if kind == "finish":
                        return
        except SessionNotFound:
            ended = True
            await reject("session_not_found", "Unknown session, or it ended or timed out", 1008)
        except WebSocketDisconnect:
            pass
        except Exception:
            log.exception("session socket %s failed", session_id)
            await reject("internal", "Internal server error", 1011)
        finally:
            if not ended:
                try:
                    sessions.end(session_id)
                except SessionNotFound:
                    pass

    async def _after_window(call: Call, out, fps: float, client_request_id: str | None) -> None:
        """Stores a finished window's landmarks if asked, and shows it in the debug viewer."""
        if out.request.store_landmarks:
            if store is None:
                log.warning("store_landmarks requested but ASL_LANDMARK_STORE is unset: not stored")
            else:
                await run_in_threadpool(
                    store.save,
                    request_id=call.request_id,
                    lm=out.landmarks,
                    fps=fps,
                    frame_size=out.frame_size,
                    source=out.request.source,
                    session_id=out.request.client_session_id,
                    client_request_id=client_request_id,
                    hands_detected_ratio=out.result.hands_detected_ratio,
                )
        if debug_viewer is not None and (out.images or out.device):
            trace = Trace(out.images, out.landmarks, out.model_input)
            timestamps = [int(t) for t in out.landmarks.t_ms]
            show(call, trace, out.result, timestamps, out.request.source, fps)

    @app.delete("/v1/sessions/{session_id}", response_model=StreamChunkResult)
    def end_stream_session(request: Request, session_id: str):
        mgr = require_sessions()
        try:
            outcome = mgr.end(session_id)
        except SessionNotFound as e:
            raise session_not_found(e) from e
        log.info("stream session %s ended", session_id)
        return _json(_chunk_result(_call(request), session_id, outcome))

    @app.post("/v1/sessions/{session_id}/landmarks", response_model=StreamChunkResult)
    async def post_stream_landmarks(request: Request, session_id: str, body: StreamLandmarksChunk):
        mgr = require_sessions()
        try:
            session = mgr.get(session_id)
        except SessionNotFound as e:
            raise session_not_found(e) from e
        if len(body.frames) > mgr.settings.max_chunk_frames:
            raise APIError(
                413, "payload_too_large", f"At most {mgr.settings.max_chunk_frames} frames"
            )
        lm = from_frames(body.frames)
        size = _size(body.source_resolution)
        try:
            outcome = await run_in_threadpool(mgr.process_landmarks, session, body.seq, lm, size)
        except ValueError as e:
            raise APIError(400, "bad_request", str(e)) from e
        return _json(
            _chunk_result(_call(request), session_id, outcome, body.seq, body.client_request_id)
        )

    @app.post("/v1/debug/compare", response_model=DebugCompareResult)
    async def debug_compare_landmarks(request: Request):
        svc = require_model()
        meta, blobs = await _read_frames_form(request, DebugCompareMeta, MIN_FRAMES, MAX_FRAMES)
        if len(meta.client_landmarks) != len(blobs):
            raise APIError(400, "bad_request", "client_landmarks length != number of frames")
        timestamps = [f.t_ms for f in meta.client_landmarks]
        try:
            server, trace = await run_in_threadpool(svc.recognize_frames, blobs, timestamps, TOP_K)
        except ValueError as e:
            raise APIError(400, "bad_request", str(e)) from e
        size = _size(meta.source_resolution) or trace.images[0].size
        device, device_trace = svc.recognize_landmarks(meta.client_landmarks, TOP_K, size)
        c = compare(trace.landmarks, device_trace.landmarks)
        rid = request.state.request_id
        result = DebugCompareResult(
            request_id=rid,
            client_request_id=meta.client_request_id,
            frames=len(blobs),
            distance=PartDistance(**c.distance),
            hand_agreement=c.hand_agreement,
            hands_detected_ratio=HandsRatio(
                server=c.hands_ratio_server, client=c.hands_ratio_device
            ),
            server=server.model_copy(update={"request_id": rid}),
            from_client_landmarks=device.model_copy(update={"request_id": rid}),
            client_result=meta.client_result,
        )
        log.info(
            "compare %s landmarker=%s distance=%s hand_agreement=%.2f server=%s device=%s",
            rid,
            meta.client_landmarker,
            c.distance,
            c.hand_agreement,
            server.speak_text,
            device.speak_text,
        )
        show(
            _call(request), trace, server, timestamps, meta.source, meta.fps, device_trace.landmarks
        )
        return _json(result)

    @app.post("/v1/sentence")
    def compose_sentence():
        raise APIError(501, "not_implemented", "Sentence composition is a stretch goal")

    def show(call: Call, trace, result, timestamps_ms, source, fps, device_landmarks=None) -> None:
        """Hands one recognition to the debug viewer, if it is on (non-blocking)."""
        if debug_viewer is None:
            return
        svc = require_model()
        debug_viewer.submit(
            DebugPayload(
                trace=trace,
                result=result.model_copy(update={"request_id": call.request_id}),
                timestamps_ms=timestamps_ms,
                source=source,
                fps=fps,
                keypoint_indices=svc.classifier.kps.indices,
                confidence_threshold=svc.artifact.info.confidence_threshold,
                device_landmarks=device_landmarks,
            )
        )

    def _log_timings(call: Call, client_request_id: str | None, status: str, timings):
        record = {
            "request_id": call.request_id,
            "client_request_id": client_request_id,
            "ts_ms_epoch": round(time.time() * 1000),
            "path": call.path,
            "status": status,
            "model_id": service.artifact.info.model_id if service else None,
            **timings.model_dump(exclude_none=True),
        }
        with timings_lock:
            timings_log.parent.mkdir(parents=True, exist_ok=True)
            with timings_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def _result(call: Call, result: RecognitionResult, client_request_id: str | None):
        result = result.model_copy(
            update={"request_id": call.request_id, "client_request_id": client_request_id}
        )
        _log_timings(call, client_request_id, result.status, result.timings)
        log.info(
            "recognize %s status=%s timings=%s",
            result.request_id,
            result.status,
            result.timings.model_dump(exclude_none=True),
        )
        return result

    return app


app = create_app()
