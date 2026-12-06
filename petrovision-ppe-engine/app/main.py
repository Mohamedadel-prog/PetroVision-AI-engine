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
from fastapi.responses import StreamingResponse, HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from app.engine.ppe_engine import PetroVisionUltimateEngine
from app.engine.fire_smoke_engine import FireSmokeWorker, load_from_env as load_fire_smoke
from app.integrations.backend_client import BackendClient, describe_missing
from app.integrations.camera import open_capture
from app.integrations.fleet import CameraFleet

# Optimize CPU threading so OpenCV never steals cores from PyTorch
cv2.setNumThreads(0)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "weights" / "best.pt"

# Which cameras to watch:
#  * With the PetroVision API (BACKEND_URL + BACKEND_API_KEY): every camera added in the dashboard, read from
#    GET /api/Detections/cameras every BACKEND_CAMERAS_SEC. Nothing per camera is configured here.
#    RTSP_CAMERA_URL + CAMERA_ID, if both set, make that one camera read from a local source instead
#    (e.g. a USB webcam: 0 on Windows, /dev/video0 on Linux).
#  * Without the API (engine alone): the single camera in RTSP_CAMERA_URL.
LOCAL_SOURCE = os.getenv("RTSP_CAMERA_URL", "")

# ---- Backend integration settings (all optional) ----
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")   # used to build absolute snapshot links
WEBHOOK_URL = os.getenv("BACKEND_WEBHOOK_URL", "")            # if set, every event is POSTed here
WEBHOOK_TOKEN = os.getenv("BACKEND_WEBHOOK_TOKEN", "")        # sent as "Authorization: Bearer <token>"
WEBHOOK_EVENTS = os.getenv("BACKEND_WEBHOOK_EVENTS", "violation")   # "violation" (default) or "all"
SNAPSHOT_KEEP = int(os.getenv("PETRO_SNAPSHOT_KEEP", "300"))        # newest N snapshots are kept on disk

# ---- PetroVision backend (ASP.NET Core API): alerts with snapshots, heartbeat, per-camera model config ----
BACKEND_URL = os.getenv("BACKEND_URL", "")                    # e.g. http://localhost:5187
BACKEND_API_KEY = os.getenv("BACKEND_API_KEY", "")            # = Detection:ApiKey of the API
CAMERA_ID = int(os.getenv("CAMERA_ID", "0") or 0) or None     # with RTSP_CAMERA_URL: the camera it stands for
CAMERAS_SEC = float(os.getenv("BACKEND_CAMERAS_SEC", "15"))   # how often the camera list is read
MAX_CAMERAS = int(os.getenv("MAX_CAMERAS", "0") or 0)          # 0 = no limit (each camera costs CPU/GPU)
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

    def latest(self, camera_id: Optional[int] = None) -> Optional[dict]:
        with self._lock:
            for e in reversed(self._events):
                if camera_id is None or e.get("camera_id") == camera_id:
                    return e
        return None

    def latest_violation(self, camera_id: Optional[int] = None) -> Optional[dict]:
        with self._lock:
            for e in reversed(self._events):
                if e["type"] == "violation" and (camera_id is None or e.get("camera_id") == camera_id):
                    return e
        return None

    def since(self, after_id: int = 0, limit: int = 100, only_violations: bool = False,
              camera_id: Optional[int] = None) -> list:
        with self._lock:
            out = [e for e in self._events if e["event_id"] > after_id
                   and (not only_violations or e["type"] == "violation")
                   and (camera_id is None or e.get("camera_id") == camera_id)]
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
# One camera = stream reader + PPE session + fire/smoke + its backend client (a pipeline)
# ----------------------------------------------------------------------------------------------
class CameraStreamThread:
    """Zero-copy frame grabber for RTSP/HTTP cameras or a local USB webcam (splits grab and retrieve
    so decoding only happens when AI is ready). Opening happens in its own thread: a camera that does
    not answer never holds up the others."""
    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.cap = None
        self.ret, self.frame = False, None
        self.last_frame_time = 0.0
        self.running = True
        self.lock = threading.Lock()

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        retry = 1.0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                if self.cap is not None:
                    self.cap.release()
                self.cap = open_capture(self.rtsp_url) if self.rtsp_url else None
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(retry)
                    retry = min(retry * 2, 10.0)       # 1, 2, 4, 8, 10 s: an unplugged camera is not hammered
                continue

            if self.cap.grab():
                ret, frame = self.cap.retrieve()
                if ret and frame is not None:
                    retry = 1.0
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                        self.last_frame_time = time.time()
            elif not self.connected and time.time() - self.last_frame_time > 10:
                self.cap.release()                     # stalled stream: reopen it
                self.cap = None
            else:
                time.sleep(0.005)
        if self.cap is not None:
            self.cap.release()

    def read(self):
        with self.lock:
            return self.ret, self.frame

    @property
    def connected(self) -> bool:
        return (time.time() - self.last_frame_time) < 5.0

    def release(self):
        self.running = False
        self.thread.join(timeout=2.0)


class AIWorkerThread:
    """High-priority AI worker with compact 640x360 output for zero-latency streaming."""
    RAW_FRAME_INTERVAL = 0.2        # live view only (PPE off for this camera): 5 frames per second is enough

    def __init__(self, ai_engine, stream_source: CameraStreamThread, event_bus: EventBus, backend: BackendClient,
                 fire_smoke=None, camera_id: Optional[int] = None):
        self.engine = ai_engine
        self.stream = stream_source
        self.bus = event_bus
        self.backend = backend
        self.fire_smoke = fire_smoke              # only used to draw its latest boxes on the live frame
        self.camera_id = camera_id
        self.running = True
        self.lock = threading.Lock()

        self.latest_jpeg_bytes: Optional[bytes] = None
        self.instant: dict = {"pass_ids": [], "violation_details": [], "pending": []}
        self.frame_seq: int = 0
        self.fps: float = 0.0

        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _publish(self, processed_frame, stats: dict):
        new_violation = bool(stats.pop("new_violation", False)) and stats.get("violation_count", 0) > 0
        snapshot_url = save_snapshot(processed_frame, f"alert_cam{self.camera_id or 0}") if new_violation else None
        event = {
            "type": "violation" if new_violation else "update",
            "camera_id": self.camera_id,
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
        last_output = None          # when the previous frame was finished: fps = frames really delivered per second

        while self.running:
            ret, frame = self.stream.read()
            if not ret or frame is None or frame is last_frame_ref:
                time.sleep(0.001)
                continue

            last_frame_ref = frame
            run_ppe = self.backend.model_enabled("PPE")      # turned off in the dashboard: no PPE inference at all

            try:
                if run_ppe:
                    processed_frame, raw_stats = self.engine.process_frame(frame.copy())
                else:
                    processed_frame, raw_stats = frame.copy(), None
                if self.fire_smoke is not None:
                    self.fire_smoke.draw(processed_frame)
                if raw_stats:
                    self._publish(processed_frame, raw_stats)
            except Exception as e:      # one bad frame must not kill the worker
                print(f"AI worker error (camera {self.camera_id}): {e}")
                time.sleep(0.05)
                continue

            # Resize output frame to compact 640x360 for instant JPEG encoding and zero network lag
            display_frame = cv2.resize(processed_frame, (640, 360), interpolation=cv2.INTER_NEAREST)
            _, buffer = cv2.imencode('.jpg', display_frame, encode_params)
            jpeg_bytes = buffer.tobytes()

            now = time.perf_counter()
            if last_output is not None:
                # Smoothed rate of finished frames (not 1 / processing time, which said 400 fps when PPE is off)
                instant = 1.0 / max(now - last_output, 0.001)
                current_fps = instant if self.fps == 0 else 0.8 * self.fps + 0.2 * instant
            else:
                current_fps = 0.0
            last_output = now
            with self.lock:
                self.latest_jpeg_bytes = jpeg_bytes
                self.frame_seq += 1
                self.fps = current_fps
                self.instant = dict(self.engine.last_instant) if run_ppe else {"pass_ids": [], "violation_details": [], "pending": []}
            if not run_ppe:
                time.sleep(self.RAW_FRAME_INTERVAL)

    def get_instant(self) -> dict:
        with self.lock:
            return self.instant

    def get_frame(self):
        with self.lock:
            return self.frame_seq, self.latest_jpeg_bytes, self.fps


class CameraPipeline:
    """Everything one camera needs. The heavy models are loaded once (engine, fire/smoke) and shared;
    each camera has its own tracker, confirmation history, live frame and heartbeat."""

    def __init__(self, camera: dict, source: str):
        self.camera_id = int(camera["cameraId"])
        self.name = camera.get("name") or f"Camera {self.camera_id}"
        self.source = source
        self.backend = BackendClient(BACKEND_URL, BACKEND_API_KEY, self.camera_id,
                                     heartbeat_sec=float(os.getenv("BACKEND_HEARTBEAT_SEC", "10")),
                                     config_sec=0)      # the camera list brings the config
        self.backend.set_config(camera)
        self.stream = CameraStreamThread(source)
        self.session = engine._new_session()
        self.fire_smoke = fire_smoke.for_camera() if fire_smoke is not None else None
        self.worker = AIWorkerThread(self.session, self.stream, bus, self.backend, self.fire_smoke, self.camera_id)
        self.fire_worker = FireSmokeWorker(
            self.fire_smoke, self.stream.read, self._on_hazard,
            # skip the model entirely when both are disabled for this camera in the dashboard (saves GPU/CPU)
            enabled_types=lambda: [t for t in ("Fire", "Smoke") if self.backend.model_enabled(t)],
            interval=float(os.getenv("FIRE_SMOKE_INTERVAL_SEC", "0.5")),
            # the camera's "Alert from" in the dashboard; the model's own conf (FIRE_SMOKE_CONF) is the floor
            min_conf=lambda: {t: self.backend.threshold(t, 0.0) for t in ("Fire", "Smoke")},
        ) if self.fire_smoke is not None else None
        self.backend.start(lambda: (self.stream.connected, self.worker.fps))
        print(f"Camera {self.camera_id} ({self.name}): watching")

    def _on_hazard(self, event: dict, evidence_frame):
        """Confirmed fire/smoke -> backend (Fire = incident, Smoke = High alert), with the boxes drawn on the snapshot."""
        ok, buf = cv2.imencode(".jpg", evidence_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f"Camera {self.camera_id}: {event['type']} confirmed (confidence {event['confidence']:.2f}, "
              f"{len(event['boxes'])} box(es))")
        self.backend.send_detection(event["type"], event["confidence"], f"{event['type']} detected", None,
                                    buf.tobytes() if ok else None)

    def update(self, camera: dict):
        """New models / thresholds / name from the dashboard: applied at once, the stream keeps running."""
        self.name = camera.get("name") or self.name
        self.backend.set_config(camera)

    def stop(self):
        if self.fire_worker is not None:
            self.fire_worker.stop()
        self.worker.stop()
        self.backend.stop()
        self.stream.release()
        print(f"Camera {self.camera_id} ({self.name}): stopped")

    def status(self) -> dict:
        models = self.backend.status().get("config_loaded")
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "connected": self.stream.connected,
            "fps": round(self.worker.fps, 1),
            "models": [t for t in ("PPE", "Fall", "Fire", "Smoke") if models and self.backend.model_enabled(t)],
            "stream_url": f"/api/v1/cameras/{self.camera_id}/stream",
            "backend": self.backend.status(),
        }


api_client = BackendClient(BACKEND_URL, BACKEND_API_KEY, None)
camera_list_problem: Optional[str] = None      # why the last camera-list read failed (None = it worked)


def list_cameras() -> Optional[list]:
    """GET /api/Detections/cameras, saying in the log when it starts or stops working (not on every poll)."""
    global camera_list_problem
    cameras = api_client.list_cameras()
    if cameras is None:
        problem = api_client.stats.get("last_error") or "no answer"
        if problem != camera_list_problem:
            print(f"Cannot read the camera list from {BACKEND_URL}: {problem} - retrying every {CAMERAS_SEC:g} s")
        camera_list_problem = problem
    else:
        if camera_list_problem is not None:
            print(f"Camera list read again ({len(cameras)} camera(s))")
        elif fleet.last_sync is None:
            print(f"Camera list: {len(cameras)} camera(s) - " + (", ".join(
                f"{c.get('cameraId')} {c.get('name')}" for c in cameras) or "none yet, add them in the dashboard"))
        camera_list_problem = None
    return cameras


if api_client.connected_to_api:
    fleet = CameraFleet(list_cameras, CameraPipeline, interval=CAMERAS_SEC,
                        local_sources={CAMERA_ID: LOCAL_SOURCE} if CAMERA_ID and LOCAL_SOURCE else None,
                        max_cameras=MAX_CAMERAS)
    print(f"Watching every camera listed by {BACKEND_URL} (refreshed every {CAMERAS_SEC:g} s)")
else:
    # Engine alone: one camera from RTSP_CAMERA_URL, nothing reported anywhere.
    if not LOCAL_SOURCE:
        print("WARNING: no PetroVision API (BACKEND_URL / BACKEND_API_KEY) and no RTSP_CAMERA_URL - "
              "copy .env.example to .env and set one of them.")
    _standalone = [{"cameraId": CAMERA_ID or 1, "name": "Camera", "streamUrl": LOCAL_SOURCE, "models": []}]
    fleet = CameraFleet(lambda: _standalone if LOCAL_SOURCE else [], CameraPipeline, interval=3600)
fleet.refresh()
fleet.start()


def pipeline_for(camera_id: Optional[int]) -> Optional[CameraPipeline]:
    """The camera asked for, or the first one when none is given (the single-camera endpoints)."""
    pipelines = fleet.pipelines()
    if camera_id is not None:
        return pipelines.get(camera_id)
    return pipelines[min(pipelines)] if pipelines else None


def require_pipeline(camera_id: Optional[int]) -> CameraPipeline:
    pipeline = pipeline_for(camera_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail="No such camera on this engine" if camera_id is not None
                            else "No camera is being watched yet")
    return pipeline


# ----------------------------------------------------------------------------------------------
# API models
# ----------------------------------------------------------------------------------------------
class LiveEvent(BaseModel):
    event_id: int
    camera_id: Optional[int] = Field(None, description="The camera's id in the PetroVision dashboard")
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


class CameraStatus(BaseModel):
    camera_id: int
    name: str
    connected: bool
    fps: float
    models: list[str] = Field(..., description="Models turned on for this camera in the dashboard")
    stream_url: str = Field(..., description="Annotated MJPEG of this camera")
    backend: dict = Field(..., description="Its backend client: reachable, sent/failed counts, last error")


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok = every watched camera is streaming; degraded = some are not; no_cameras")
    version: str
    device: str
    camera_connected: bool = Field(..., description="At least one camera is streaming")
    cameras_watched: int
    cameras_connected: int
    cameras_skipped: list[int] = Field([], description="Over MAX_CAMERAS: listed by the API but not watched")
    camera_list_refreshed_at: Optional[str] = None
    camera_list_problem: Optional[str] = Field(None, description="Why the camera list cannot be read from the API (null = fine)")
    fps: float = Field(..., description="Of the first camera")
    uptime_seconds: int
    queued_video_jobs: int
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

app = FastAPI(title="PetroVision 360 AI Engine API", version="1.8.0", description=API_DESCRIPTION,
              docs_url="/docs", redoc_url="/redoc")

app.mount("/temp_videos", StaticFiles(directory=str(TEMP_DIR)), name="temp_videos")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


# ----------------------------------------------------------------------------------------------
# Health + live REST endpoints (these show real data in Swagger, unlike the MJPEG/WebSocket ones)
# ----------------------------------------------------------------------------------------------
CAMERA_QUERY = Query(None, description="The camera's id in the dashboard (default: the first camera watched)")


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health():
    with JOBS_LOCK:
        queued = sum(1 for j in JOBS.values() if j["status"] in ("queued", "processing"))
    pipelines = fleet.pipelines()
    connected = sum(1 for p in pipelines.values() if p.stream.connected)
    first = pipeline_for(None)
    return HealthResponse(
        status="no_cameras" if not pipelines else "ok" if connected == len(pipelines) else "degraded",
        version=app.version, device=engine.device, camera_connected=connected > 0,
        cameras_watched=len(pipelines), cameras_connected=connected, cameras_skipped=fleet.skipped,
        camera_list_refreshed_at=fleet.last_sync, camera_list_problem=camera_list_problem,
        fps=round(first.worker.fps, 1) if first else 0.0, uptime_seconds=int(time.time() - STARTED_AT),
        queued_video_jobs=queued,
        fire_smoke=fire_smoke.status() if fire_smoke is not None else None,
    )


@app.get("/api/v1/cameras", response_model=list[CameraStatus], tags=["Live Camera Analytics"])
async def cameras():
    """Every camera this engine watches (the dashboard's cameras), with its stream and backend status."""
    return [p.status() for _, p in sorted(fleet.pipelines().items())]


@app.get("/api/v1/live/stats", response_model=LiveStatsResponse, tags=["Live Camera Analytics"])
async def live_stats(camera_id: Optional[int] = CAMERA_QUERY):
    """`state` is what the backend gets (confirmed only). `on_screen` is what the video shows right now, and
    `on_screen.pending` explains why a violation you can SEE in the video was not reported yet."""
    pipeline = require_pipeline(camera_id)
    state = bus.latest(pipeline.camera_id)
    inst = pipeline.worker.get_instant()
    note = None
    if not pipeline.stream.connected:
        note = "camera not connected"
    elif state is None:
        note = "no confirmed event yet - see on_screen.pending for violations that are still being verified"
    return {"camera_connected": pipeline.stream.connected, "fps": round(pipeline.worker.fps, 1), "note": note,
            "state": state, "last_violation": bus.latest_violation(pipeline.camera_id), "on_screen": inst}


@app.get("/api/v1/live/events", response_model=EventsResponse, tags=["Live Camera Analytics"])
async def live_events(after_id: int = Query(0, ge=0, description="Return events with event_id greater than this"),
                      limit: int = Query(50, ge=1, le=500),
                      only_violations: bool = Query(False, description="Only new confirmed violations"),
                      camera_id: Optional[int] = Query(None, description="Only this camera (default: all)")):
    """Polling endpoint for the backend. Remember the largest `event_id` you received and pass it as `after_id` next time."""
    return {"last_event_id": bus.latest_id(), "events": bus.since(after_id, limit, only_violations, camera_id)}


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
async def raw_binary_stream(websocket: WebSocket, camera_id: Optional[int] = None):
    pipeline = pipeline_for(camera_id)
    if pipeline is None:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    last_seq = -1
    try:
        while pipeline.worker.running:
            seq, jpeg_bytes, _ = pipeline.worker.get_frame()
            if jpeg_bytes is None or seq == last_seq:
                await asyncio.sleep(0.002)
                continue
            last_seq = seq
            await websocket.send_bytes(jpeg_bytes)
    except WebSocketDisconnect:
        pass


# 2. JSON WebSocket for Frontend Dashboard (Image + Event-Driven Alerts)
@app.websocket("/ws/analyze/live")
async def live_stream_endpoint(websocket: WebSocket, camera_id: Optional[int] = None):
    pipeline = pipeline_for(camera_id)
    if pipeline is None:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    last_seq = -1
    last_event_id = bus.latest_id()          # each connection tracks its own position
    try:
        while pipeline.worker.running:
            seq, jpeg_bytes, fps = pipeline.worker.get_frame()
            if jpeg_bytes is None or seq == last_seq:
                await asyncio.sleep(0.002)
                continue

            last_seq = seq
            events = bus.since(last_event_id, 100, camera_id=pipeline.camera_id)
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
FPS_QUERY = Query(None, ge=1, le=30, description="Most frames per second to send (default: every frame)")


@app.get("/api/v1/cameras/{camera_id}/stream", tags=["Live Camera Streaming"])
async def camera_mjpeg(camera_id: int, request: Request, fps: Optional[float] = FPS_QUERY):
    """One camera's annotated video (MJPEG). The API's GET /api/Cameras/{id}/live relays it (at 12 fps)."""
    return _mjpeg(require_pipeline(camera_id), request, fps)


@app.get("/api/v1/cameras/{camera_id}/snapshot", tags=["Live Camera Streaming"],
         responses={200: {"content": {"image/jpeg": {}}, "description": "The latest annotated frame"},
                    404: {"description": "Not watched, or no picture while it is not streaming"}})
async def camera_snapshot(camera_id: int):
    """The camera's latest annotated frame (640x360 JPEG, already encoded: costs nothing to serve).
    The API's GET /api/Cameras/{id}/snapshot keeps it a second and shares it between viewers."""
    pipeline = require_pipeline(camera_id)
    _, jpeg_bytes, _ = pipeline.worker.get_frame()
    if jpeg_bytes is None or not pipeline.stream.connected:
        raise HTTPException(status_code=404, detail="No picture from this camera right now")
    return Response(content=jpeg_bytes, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/v1/stream/video", tags=["Live Camera Streaming"])
async def mjpeg_video_feed(request: Request, camera_id: Optional[int] = CAMERA_QUERY, fps: Optional[float] = FPS_QUERY):
    return _mjpeg(require_pipeline(camera_id), request, fps)


def _mjpeg(pipeline: CameraPipeline, request: Request, fps: Optional[float] = None):
    min_gap = 1.0 / fps if fps else 0.0     # fewer frames for a viewer that does not need them all (less bandwidth)

    async def generate_frames():
        last_seq = -1
        last_sent = 0.0
        while pipeline.worker.running:
            if await request.is_disconnected():
                break
            seq, jpeg_bytes, _ = pipeline.worker.get_frame()
            wait = min_gap - (time.monotonic() - last_sent)
            if jpeg_bytes is None or seq == last_seq or wait > 0:
                await asyncio.sleep(max(0.01, wait if wait > 0 else 0))
                continue

            last_seq = seq
            last_sent = time.monotonic()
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
            const ws = new WebSocket(`ws://${location.host}/ws/stream/raw${location.search}`);   // /live?camera_id=3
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