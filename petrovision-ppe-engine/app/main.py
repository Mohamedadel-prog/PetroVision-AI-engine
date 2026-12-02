import os


def _load_dotenv(path: str = ".env"):
    """Reads KEY=VALUE lines from a local .env file (never committed). Real environment variables win."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8-sig") as f:   # utf-8-sig: tolerates a BOM from Notepad
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# --- CPU threading: must be set BEFORE torch / cv2 are imported to take effect ---
try:
    import psutil
    CPU_CORES = psutil.cpu_count(logical=False) or max(2, (os.cpu_count() or 4) // 2)
except ImportError:
    CPU_CORES = max(2, (os.cpu_count() or 4) // 2)  # physical cores ~= logical / 2
os.environ["OMP_NUM_THREADS"] = str(CPU_CORES)
os.environ["MKL_NUM_THREADS"] = str(CPU_CORES)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import json
import queue
import time
import uuid
import base64
import threading
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
import asyncio
import cv2
import torch
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException, Request, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from app.engine.ppe_engine import PetroVisionUltimateEngine
from app.engine.fire_smoke_engine import FireSmokeWorker, load_from_env as load_fire_smoke
from app.integrations.backend_client import BackendClient, describe_missing
from app.integrations.camera import open_capture

# Optimize CPU threading so OpenCV never steals cores from PyTorch
cv2.setNumThreads(0)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "weights" / "best.pt"

# Camera address comes from the environment / .env file (never hard-code the password in the repo).
# Example: RTSP_CAMERA_URL=rtsp://USER:PASSWORD@192.168.100.12:554/stream2   (stream2 = fast decoding, stream1 = 1080p)
# A USB webcam also works: RTSP_CAMERA_URL=0 (Windows) or /dev/video0 (Linux)
DEFAULT_RTSP_URL = os.getenv("RTSP_CAMERA_URL", "")
if not DEFAULT_RTSP_URL:
    print("WARNING: RTSP_CAMERA_URL is not set - copy .env.example to .env and fill it in. "
          "The API will start, but the camera will show as disconnected.")

# ---- Backend integration settings (all optional) ----
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")   # used to build absolute snapshot links
WEBHOOK_URL = os.getenv("BACKEND_WEBHOOK_URL", "")            # if set, every event is POSTed here
WEBHOOK_TOKEN = os.getenv("BACKEND_WEBHOOK_TOKEN", "")        # sent as "Authorization: Bearer <token>"
WEBHOOK_EVENTS = os.getenv("BACKEND_WEBHOOK_EVENTS", "violation")   # "violation" (default) or "all"
SNAPSHOT_KEEP = int(os.getenv("PETRO_SNAPSHOT_KEEP", "300"))        # newest N snapshots are kept on disk

# ---- PetroVision backend (ASP.NET Core API): alerts with snapshots, heartbeat, per-camera model config ----
BACKEND_URL = os.getenv("BACKEND_URL", "")                    # e.g. http://localhost:5187
BACKEND_API_KEY = os.getenv("BACKEND_API_KEY", "")            # = Detection:ApiKey of the API
CAMERA_ID = int(os.getenv("CAMERA_ID", "0") or 0) or None     # the camera's id in the backend database
VIDEO_KEEP_HOURS = float(os.getenv("PETRO_VIDEO_KEEP_HOURS", "24"))
MAX_UPLOAD_MB = int(os.getenv("PETRO_MAX_UPLOAD_MB", "2000"))
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

TEMP_DIR = Path("temp_videos")
SNAP_DIR = TEMP_DIR / "snapshots"
TEMP_DIR.mkdir(exist_ok=True)
SNAP_DIR.mkdir(parents=True, exist_ok=True)
STARTED_AT = time.time()

engine = PetroVisionUltimateEngine(str(MODEL_PATH))
fire_smoke = load_fire_smoke(BASE_DIR)     # None when FIRE_SMOKE_WEIGHTS is missing / disabled


# ----------------------------------------------------------------------------------------------
# Files: snapshots + retention (the disk filled up once already, so old files are pruned)
# ----------------------------------------------------------------------------------------------
_snap_counter = 0


def prune_dir(directory: Path, keep: Optional[int] = None, max_age_hours: Optional[float] = None, pattern: str = "*"):
    try:
        files = sorted((f for f in directory.glob(pattern) if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)
        now = time.time()
        for i, f in enumerate(files):
            too_many = keep is not None and i >= keep
            too_old = max_age_hours is not None and (now - f.stat().st_mtime) > max_age_hours * 3600
            if too_many or too_old:
                try:
                    f.unlink()
                except OSError:
                    pass
    except Exception as e:
        print(f"prune_dir error: {e}")


def save_snapshot(frame, prefix: str = "alert") -> str:
    """Writes synchronously (so the file exists before the event is published) and returns the relative URL."""
    global _snap_counter
    name = f"{prefix}_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(str(SNAP_DIR / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    _snap_counter += 1
    if _snap_counter % 20 == 0:
        prune_dir(SNAP_DIR, keep=SNAPSHOT_KEEP, pattern="*.jpg")
    return f"/temp_videos/snapshots/{name}"


# ----------------------------------------------------------------------------------------------
# Event bus: every consumer (REST polling, SSE, WebSocket, webhook) sees every event.
# (Before, get_latest() cleared the event on first read, so only ONE consumer ever received it.)
# ----------------------------------------------------------------------------------------------
class EventBus:
    def __init__(self, maxlen: int = 500):
        self._events = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._next_id = 1
        self._webhook_q: "queue.Queue[dict]" = queue.Queue(maxsize=1000)
        if WEBHOOK_URL:
            threading.Thread(target=self._webhook_loop, daemon=True).start()
            print(f"Webhook enabled -> {WEBHOOK_URL} (events: {WEBHOOK_EVENTS})")

    def publish(self, event: dict) -> dict:
        with self._lock:
            event["event_id"] = self._next_id
            self._next_id += 1
            self._events.append(event)
        if WEBHOOK_URL and (WEBHOOK_EVENTS == "all" or event.get("type") == "violation"):
            try:
                self._webhook_q.put_nowait(event)
            except queue.Full:
                print("Webhook queue full - event dropped")
        return event

    def latest_id(self) -> int:
        with self._lock:
            return self._next_id - 1

    def latest(self) -> Optional[dict]:
        with self._lock:
            return self._events[-1] if self._events else None

    def latest_violation(self) -> Optional[dict]:
        with self._lock:
            for e in reversed(self._events):
                if e["type"] == "violation":
                    return e
        return None

    def since(self, after_id: int = 0, limit: int = 100, only_violations: bool = False) -> list:
        with self._lock:
            out = [e for e in self._events if e["event_id"] > after_id and (not only_violations or e["type"] == "violation")]
        return out[:limit]

    def _webhook_loop(self):
        while True:
            event = self._webhook_q.get()
            body = json.dumps(event).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if WEBHOOK_TOKEN:
                headers["Authorization"] = f"Bearer {WEBHOOK_TOKEN}"
            for attempt in range(4):
                try:
                    req = urllib.request.Request(WEBHOOK_URL, data=body, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=5) as r:
                        if 200 <= r.status < 300:
                            break
                except Exception as e:
                    print(f"Webhook attempt {attempt + 1} failed: {e}")
                time.sleep(2 ** attempt)     # 1s, 2s, 4s, 8s


bus = EventBus()


# ----------------------------------------------------------------------------------------------
# Camera + AI worker
# ----------------------------------------------------------------------------------------------
class CameraStreamThread:
    """Zero-copy frame grabber for RTSP/HTTP cameras or a local USB webcam (splits grab and retrieve
    so decoding only happens when AI is ready)."""
    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.cap = open_capture(self.rtsp_url)
        self.ret, self.frame = self.cap.read()
        self.last_frame_time = time.time() if self.ret else 0.0
        self.running = True
        self.lock = threading.Lock()

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1.0)
                self.cap = open_capture(self.rtsp_url)
                continue

            if self.cap.grab():
                ret, frame = self.cap.retrieve()
                if ret and frame is not None:
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                        self.last_frame_time = time.time()
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return self.ret, self.frame

    @property
    def connected(self) -> bool:
        return (time.time() - self.last_frame_time) < 5.0

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


class AIWorkerThread:
    """High-priority AI worker with compact 640x360 output for zero-latency streaming."""
    def __init__(self, ai_engine, stream_source: CameraStreamThread, event_bus: EventBus, backend: BackendClient,
                 fire_smoke=None):
        self.engine = ai_engine
        self.stream = stream_source
        self.bus = event_bus
        self.backend = backend
        self.fire_smoke = fire_smoke              # only used to draw its latest boxes on the live frame
        self.running = True
        self.lock = threading.Lock()

        self.latest_jpeg_bytes: Optional[bytes] = None
        self.instant: dict = {"pass_ids": [], "violation_details": [], "pending": []}
        self.frame_seq: int = 0
        self.fps: float = 0.0

        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()

    def _publish(self, processed_frame, stats: dict):
        new_violation = bool(stats.pop("new_violation", False)) and stats.get("violation_count", 0) > 0
        snapshot_url = save_snapshot(processed_frame, "alert") if new_violation else None
        event = {
            "type": "violation" if new_violation else "update",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **stats,
            "new_violation": new_violation,
            "snapshot_url": snapshot_url,
            "snapshot_full_url": f"{PUBLIC_BASE_URL}{snapshot_url}" if snapshot_url else None,
        }
        self.bus.publish(event)
        self._send_ppe_alerts(processed_frame)

    def _send_ppe_alerts(self, processed_frame):
        """One backend detection per worker whose alert fired in this frame, with the annotated frame as evidence."""
        alerts = list(getattr(self.engine, "last_new_alerts", None) or [])
        if not alerts or not self.backend.enabled or not self.backend.model_enabled("PPE"):
            return
        ok, buf = cv2.imencode(".jpg", processed_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        jpeg = buf.tobytes() if ok else None
        for alert in alerts:
            self.backend.send_detection("PPE", alert["confidence"], describe_missing(alert["missing"]),
                                        alert["track_id"], jpeg)

    def _process_loop(self):
        # Enable full CPU multi-core parallelism for PyTorch inside the worker thread
        torch.set_num_threads(CPU_CORES)

        # Compact JPEG quality (60) for instant encoding and minimal network payload
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        last_frame_ref = None

        while self.running:
            ret, frame = self.stream.read()
            if not ret or frame is None or frame is last_frame_ref:
                time.sleep(0.001)
                continue

            last_frame_ref = frame
            t0 = time.perf_counter()

            try:
                processed_frame, raw_stats = self.engine.process_frame(frame.copy())
                if self.fire_smoke is not None:
                    self.fire_smoke.draw(processed_frame)
                if raw_stats:
                    self._publish(processed_frame, raw_stats)
            except Exception as e:      # one bad frame must not kill the worker
                print(f"AI worker error: {e}")
                time.sleep(0.05)
                continue

            # Resize output frame to compact 640x360 for instant JPEG encoding and zero network lag
            display_frame = cv2.resize(processed_frame, (640, 360), interpolation=cv2.INTER_NEAREST)
            _, buffer = cv2.imencode('.jpg', display_frame, encode_params)
            jpeg_bytes = buffer.tobytes()

            current_fps = 1.0 / max(time.perf_counter() - t0, 0.001)
            with self.lock:
                self.latest_jpeg_bytes = jpeg_bytes
                self.frame_seq += 1
                self.fps = current_fps
                self.instant = dict(self.engine.last_instant)

    def get_instant(self) -> dict:
        with self.lock:
            return self.instant

    def get_frame(self):
        with self.lock:
            return self.frame_seq, self.latest_jpeg_bytes, self.fps


backend = BackendClient(BACKEND_URL, BACKEND_API_KEY, CAMERA_ID,
                        heartbeat_sec=float(os.getenv("BACKEND_HEARTBEAT_SEC", "10")),
                        config_sec=float(os.getenv("BACKEND_CONFIG_SEC", "30")))
camera_stream = CameraStreamThread(DEFAULT_RTSP_URL)
ai_worker = AIWorkerThread(engine, camera_stream, bus, backend, fire_smoke)
backend.start(lambda: (camera_stream.connected, ai_worker.fps))


def _on_hazard(event: dict, evidence_frame):
    """Confirmed fire/smoke -> backend (Fire = incident, Smoke = High alert), with the boxes drawn on the snapshot."""
    ok, buf = cv2.imencode(".jpg", evidence_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    print(f"{event['type']} confirmed (confidence {event['confidence']:.2f}, {len(event['boxes'])} box(es))")
    backend.send_detection(event["type"], event["confidence"], f"{event['type']} detected", None,
                           buf.tobytes() if ok else None)


fire_worker = FireSmokeWorker(
    fire_smoke, camera_stream.read, _on_hazard,
    # skip the model entirely when both are disabled for this camera in the dashboard (saves GPU/CPU)
    enabled_types=lambda: [t for t in ("Fire", "Smoke") if backend.model_enabled(t)],
    interval=float(os.getenv("FIRE_SMOKE_INTERVAL_SEC", "0.5")),
) if fire_smoke is not None else None


# ----------------------------------------------------------------------------------------------
# API models
# ----------------------------------------------------------------------------------------------
class LiveEvent(BaseModel):
    event_id: int
    type: str = Field(..., description="'violation' = a NEW confirmed violation (has a snapshot); 'update' = the reported state changed")
    timestamp: str
    total_workers_in_frame: int
    pass_count: int
    violation_count: int
    pass_ids: list[str]
    violation_details: list[str]
    new_violation: bool
    snapshot_url: Optional[str] = None
    snapshot_full_url: Optional[str] = None


class PendingItem(BaseModel):
    id: int
    text: str
    reason: str = Field(..., description="Why it is not reported to the backend yet (observing Ns / occluded / unstable detection)")


class OnScreen(BaseModel):
    pass_ids: list[str]
    violation_details: list[str]
    pending: list[PendingItem] = Field(..., description="Violations visible in the video that are NOT confirmed yet, with the reason")


class LiveStatsResponse(BaseModel):
    camera_connected: bool
    fps: float
    note: Optional[str] = None
    state: Optional[LiveEvent] = Field(None, description="CONFIRMED state = what the backend receives (null until the first event)")
    last_violation: Optional[LiveEvent] = Field(None, description="Most recent confirmed violation event (has the snapshot)")
    on_screen: OnScreen = Field(..., description="What the video HUD shows right now (instant, unconfirmed)")


class EventsResponse(BaseModel):
    last_event_id: int
    events: list[LiveEvent]


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    camera_connected: bool
    fps: float
    uptime_seconds: int
    queued_video_jobs: int
    backend: Optional[dict] = Field(None, description="PetroVision backend client: enabled, reachable, sent/failed counts, last error")
    fire_smoke: Optional[dict] = Field(None, description="Fire/smoke detector (null when no weights are configured)")


class ViolationDetail(BaseModel):
    id: int
    missing: list[str]
    first_seen_sec: float
    confirmed_at_sec: float
    snapshot_url: Optional[str] = None


class VideoStatistics(BaseModel):
    total_workers: int
    pass_count: int
    violation_count: int
    pass_ids: list[int]
    violations_details: list[ViolationDetail]
    ignored_tracks: int = Field(0, description="People seen for less than PETRO_VIDEO_MIN_TRACK_SEC (not counted)")


class VideoInfo(BaseModel):
    width: int
    height: int
    source_width: int
    source_height: int
    fps: float
    frames_processed: int
    duration_sec: float
    processing_seconds: float


class VideoAnalysisResponse(BaseModel):
    status: str
    download_url: str
    video: VideoInfo
    statistics: VideoStatistics


class JobStatus(BaseModel):
    job_id: str
    status: str = Field(..., description="queued | processing | done | failed")
    progress: float = Field(0.0, description="0..1")
    status_url: str
    result: Optional[VideoAnalysisResponse] = None
    error: Optional[str] = None


# ----------------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------------
API_DESCRIPTION = """
**Live camera** -> push to your backend with any of:
* `GET /api/v1/live/events?after_id=N` - polling (keep the last `event_id` you processed)
* `GET /api/v1/live/events/stream` - Server-Sent Events (real time)
* Webhook: set `BACKEND_WEBHOOK_URL` (+ optional `BACKEND_WEBHOOK_TOKEN`) and every violation is POSTed to you
* `WS /ws/analyze/live` - dashboard WebSocket (frame + stats), `WS /ws/stream/raw` - binary frames  *(WebSockets are not shown in Swagger)*

**Uploaded video** -> `POST /api/v1/analyze/video/async`, then poll `GET /api/v1/jobs/{job_id}`.
"""

app = FastAPI(title="PetroVision 360 AI Engine API", version="1.7.0", description=API_DESCRIPTION,
              docs_url="/docs", redoc_url="/redoc")

app.mount("/temp_videos", StaticFiles(directory=str(TEMP_DIR)), name="temp_videos")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


# ----------------------------------------------------------------------------------------------
# Health + live REST endpoints (these show real data in Swagger, unlike the MJPEG/WebSocket ones)
# ----------------------------------------------------------------------------------------------
@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health():
    with JOBS_LOCK:
        queued = sum(1 for j in JOBS.values() if j["status"] in ("queued", "processing"))
    return HealthResponse(
        status="ok" if camera_stream.connected else "camera_disconnected",
        version=app.version, device=engine.device, camera_connected=camera_stream.connected,
        fps=round(ai_worker.fps, 1), uptime_seconds=int(time.time() - STARTED_AT), queued_video_jobs=queued,
        backend=backend.status(),
        fire_smoke=({**fire_smoke.status(), "errors": fire_worker.errors} if fire_smoke is not None else None),
    )


@app.get("/api/v1/live/stats", response_model=LiveStatsResponse, tags=["Live Camera Analytics"])
async def live_stats():
    """`state` is what the backend gets (confirmed only). `on_screen` is what the video shows right now, and
    `on_screen.pending` explains why a violation you can SEE in the video was not reported yet."""
    state = bus.latest()
    inst = ai_worker.get_instant()
    note = None
    if not camera_stream.connected:
        note = "camera not connected"
    elif state is None:
        note = "no confirmed event yet - see on_screen.pending for violations that are still being verified"
    return {"camera_connected": camera_stream.connected, "fps": round(ai_worker.fps, 1), "note": note,
            "state": state, "last_violation": bus.latest_violation(), "on_screen": inst}


@app.get("/api/v1/live/events", response_model=EventsResponse, tags=["Live Camera Analytics"])
async def live_events(after_id: int = Query(0, ge=0, description="Return events with event_id greater than this"),
                      limit: int = Query(50, ge=1, le=500),
                      only_violations: bool = Query(False, description="Only new confirmed violations")):
    """Polling endpoint for the backend. Remember the largest `event_id` you received and pass it as `after_id` next time."""
    return {"last_event_id": bus.latest_id(), "events": bus.since(after_id, limit, only_violations)}


@app.get("/api/v1/live/events/stream", tags=["Live Camera Analytics"])
async def live_events_stream(request: Request, after_id: Optional[int] = Query(None, description="Replay events after this id (default: only new ones)"),
                             only_violations: bool = False):
    """Server-Sent Events. Example: `curl -N http://localhost:8000/api/v1/live/events/stream`"""
    async def gen():
        last = bus.latest_id() if after_id is None else after_id
        yield "retry: 3000\n\n"
        idle = 0.0
        while True:
            if await request.is_disconnected():
                break
            events = bus.since(last, 100, only_violations)
            if events:
                for e in events:
                    last = e["event_id"]
                    yield f"id: {last}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n"
                idle = 0.0
            else:
                await asyncio.sleep(0.25)
                idle += 0.25
                if idle >= 15:
                    yield ": keep-alive\n\n"
                    idle = 0.0

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------------------------
# Video upload: jobs (an upload of a long / 4K video takes minutes - never block the request on it)
# ----------------------------------------------------------------------------------------------
JOBS: dict = {}
JOBS_LOCK = threading.Lock()
VIDEO_SEM = threading.Semaphore(1)     # one video at a time (GPU / memory)


def _run_video_job(job_id: str, input_path: str, output_path: str, download_url: str):
    job = JOBS[job_id]
    with VIDEO_SEM:
        job["status"] = "processing"
        try:
            def on_progress(done, total):
                job["progress"] = round(done / total, 3) if total > 0 else 0.0

            result = engine.process_video(
                input_path, output_path, progress_cb=on_progress,
                snapshot_dir=str(SNAP_DIR), snapshot_prefix=f"video_{job_id[:8]}",
            )
            job["result"] = {"status": "success", "download_url": download_url, **result}
            job["progress"] = 1.0
            job["status"] = "done"
        except Exception as e:
            job["status"] = "failed"
            job["error"] = str(e)
            print(f"Video job {job_id} failed: {e}")
        finally:
            try:
                os.remove(input_path)
            except OSError:
                pass


async def _save_upload(file: UploadFile) -> tuple:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXT:
        raise HTTPException(status_code=415, detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXT)}")

    prune_dir(TEMP_DIR, max_age_hours=VIDEO_KEEP_HOURS, pattern="processed_*")
    job_id = uuid.uuid4().hex
    input_path = str((TEMP_DIR / f"input_{job_id}{ext}").resolve())
    max_bytes, written = MAX_UPLOAD_MB * 1024 * 1024, 0
    with open(input_path, "wb") as buffer:
        while chunk := await file.read(1 << 20):
            written += len(chunk)
            if written > max_bytes:
                buffer.close()
                os.remove(input_path)
                raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB} MB")
            buffer.write(chunk)
    return job_id, input_path


def _new_job(job_id: str, input_path: str):
    output_name = f"processed_{job_id}.mp4"
    output_path = str((TEMP_DIR / output_name).resolve())
    download_url = f"/temp_videos/{output_name}"
    with JOBS_LOCK:
        JOBS[job_id] = {"job_id": job_id, "status": "queued", "progress": 0.0,
                        "status_url": f"/api/v1/jobs/{job_id}", "result": None, "error": None}
        if len(JOBS) > 200:     # forget the oldest finished jobs
            for k in [k for k, v in JOBS.items() if v["status"] in ("done", "failed")][:50]:
                JOBS.pop(k, None)
    return output_path, download_url


@app.post("/api/v1/analyze/video", response_model=VideoAnalysisResponse, tags=["Video Processing Analytics"])
async def analyze_video_upload(file: UploadFile = File(...)):
    """Synchronous: waits for the result. Fine for short clips; for long/4K videos use `/analyze/video/async`."""
    job_id, input_path = await _save_upload(file)
    output_path, download_url = _new_job(job_id, input_path)
    await asyncio.to_thread(_run_video_job, job_id, input_path, output_path, download_url)
    job = JOBS[job_id]
    if job["status"] != "done":
        raise HTTPException(status_code=500, detail=job["error"] or "Video processing failed")
    return job["result"]


@app.post("/api/v1/analyze/video/async", response_model=JobStatus, status_code=202, tags=["Video Processing Analytics"])
async def analyze_video_async(file: UploadFile = File(...)):
    """Returns immediately with a job id. Poll `GET /api/v1/jobs/{job_id}` until status is `done` or `failed`."""
    job_id, input_path = await _save_upload(file)
    output_path, download_url = _new_job(job_id, input_path)
    threading.Thread(target=_run_video_job, args=(job_id, input_path, output_path, download_url), daemon=True).start()
    return JOBS[job_id]


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatus, tags=["Video Processing Analytics"])
async def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id (the server may have restarted)")
    return job


# ----------------------------------------------------------------------------------------------
# Live streaming endpoints used by the dashboard / viewer (behavior unchanged)
# ----------------------------------------------------------------------------------------------
# 1. Binary WebSocket for Zero-Latency Raw Frame Streaming (Fastest possible in browser)
@app.websocket("/ws/stream/raw")
async def raw_binary_stream(websocket: WebSocket):
    await websocket.accept()
    last_seq = -1
    try:
        while True:
            seq, jpeg_bytes, _ = ai_worker.get_frame()
            if jpeg_bytes is None or seq == last_seq:
                await asyncio.sleep(0.002)
                continue
            last_seq = seq
            await websocket.send_bytes(jpeg_bytes)
    except WebSocketDisconnect:
        pass


# 2. JSON WebSocket for Frontend Dashboard (Image + Event-Driven Alerts)
@app.websocket("/ws/analyze/live")
async def live_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    last_seq = -1
    last_event_id = bus.latest_id()          # each connection tracks its own position
    try:
        while True:
            seq, jpeg_bytes, fps = ai_worker.get_frame()
            if jpeg_bytes is None or seq == last_seq:
                await asyncio.sleep(0.002)
                continue

            last_seq = seq
            events = bus.since(last_event_id, 100)
            stats = {}
            if events:
                last_event_id = events[-1]["event_id"]
                stats = dict(events[-1])
                snaps = [e["snapshot_url"] for e in events if e.get("snapshot_url")]
                if snaps:
                    stats["snapshot_url"] = snaps[-1]       # never lose a snapshot because a later update arrived

            b64_frame = base64.b64encode(jpeg_bytes).decode('utf-8')
            await websocket.send_json({
                "image": f"data:image/jpeg;base64,{b64_frame}",
                "fps": round(fps, 1),
                "stats": stats
            })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket Error: {e}")


# 3. Standard MJPEG Stream Endpoint (640x360) - open it in a browser tab / <img>, Swagger cannot display it
@app.get("/api/v1/stream/video", tags=["Live Camera Streaming"])
async def mjpeg_video_feed():
    async def generate_frames():
        last_seq = -1
        while True:
            seq, jpeg_bytes, _ = ai_worker.get_frame()
            if jpeg_bytes is None or seq == last_seq:
                await asyncio.sleep(0.002)
                continue

            last_seq = seq
            header = (
                f"--frame\r\n"
                f"Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
            ).encode("utf-8")
            yield header + jpeg_bytes + b"\r\n"

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"}
    )


# 4. Compact 640x360 Binary WebSocket Canvas Viewer
@app.get("/live", tags=["Live Camera Streaming"], response_class=HTMLResponse)
async def fast_live_viewer():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>PetroVision 360 - Turbo Live Stream (640x360)</title>
        <style>
            body { margin: 0; background: #0b0f19; color: #fff; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; }
            canvas { width: 640px; height: 360px; border: 2px solid #10b981; border-radius: 8px; background: #000; box-shadow: 0 8px 25px rgba(0,0,0,0.6); }
            .bar { margin-top: 10px; font-size: 15px; color: #38bdf8; font-weight: 600; }
        </style>
    </head>
    <body>
        <canvas id="canvas" width="640" height="360"></canvas>
        <div class="bar" id="status"> Connecting to Turbo Binary WebSocket...</div>
        <script>
            const canvas = document.getElementById('canvas');
            const ctx = canvas.getContext('2d');
            const status = document.getElementById('status');
            const ws = new WebSocket(`ws://${location.host}/ws/stream/raw`);
            ws.binaryType = 'arraybuffer';
            let frames = 0, lastTime = performance.now();

            ws.onopen = () => status.innerText = ' Connected - Zero-Buffer Binary Stream (640x360)';
            ws.onmessage = async (event) => {
                const blob = new Blob([event.data], { type: 'image/jpeg' });
                const bmp = await createImageBitmap(blob);
                ctx.drawImage(bmp, 0, 0, 640, 360);
                bmp.close();
                frames++;
                const now = performance.now();
                if (now - lastTime >= 1000) {
                    status.innerText = ` Live Turbo Stream (640x360) | Speed: ${frames} FPS`;
                    frames = 0;
                    lastTime = now;
                }
            };
        </script>
    </body>
    </html>
    """