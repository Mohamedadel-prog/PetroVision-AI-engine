"""PetroVision backend client (the ASP.NET Core API).

One client per camera. Background threads, all non-blocking for the AI loop:
  * sender     - POST /api/Detections (multipart: fields + JPEG snapshot), retried with backoff
  * heartbeat  - POST /api/Detections/heartbeat every BACKEND_HEARTBEAT_SEC (camera online + fps)
  * config     - GET  /api/Detections/config/{cameraId} every config_sec (enabled models, thresholds);
                 off (config_sec=0) when the camera list already brings the config (see fleet.py)

list_cameras() reads GET /api/Detections/cameras: every camera the engine should watch.

Configured from the environment (see .env.example):
  BACKEND_URL=http://localhost:5187     BACKEND_API_KEY=<Detection:ApiKey of the API>
Without both the client is disabled and every call is a no-op.

Only the standard library is used (urllib), so no new dependency.
"""
import json
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Callable, Optional, Tuple

DETECTION_TYPES = ("PPE", "Fall", "Fire", "Smoke")


class BackendClient:
    def __init__(self, base_url: str, api_key: str, camera_id: Optional[int],
                 heartbeat_sec: float = 10.0, config_sec: float = 30.0, timeout: float = 5.0, queue_size: int = 200):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.camera_id = camera_id
        self.connected_to_api = bool(self.base_url and self.api_key)    # can list cameras
        self.enabled = bool(self.connected_to_api and camera_id)          # can report for one camera
        self.heartbeat_sec = heartbeat_sec
        self.config_sec = config_sec
        self.timeout = timeout

        self._queue: "queue.Queue[dict]" = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._models: Optional[dict] = None         # type -> {"isEnabled", "confidenceThreshold", ...}; None = not loaded
        self._running = False
        self.stats = {"sent": 0, "ignored": 0, "failed": 0, "dropped": 0,
                      "last_result": None, "last_error": None, "config_loaded_at": None, "reachable": None}

    # ------------------------------------------------------------------ public API
    def start(self, status_fn: Callable[[], Tuple[bool, float]]):
        """status_fn() -> (camera_online, fps), used by the heartbeat."""
        if not self.enabled:
            print("Backend client disabled (set BACKEND_URL, BACKEND_API_KEY and CAMERA_ID to enable it)")
            return
        self._running = True
        loops = [(self._send_loop, ()), (self._heartbeat_loop, (status_fn,))]
        if self.config_sec > 0:
            loops.append((self._config_loop, ()))
        for target, args in loops:
            threading.Thread(target=target, args=args, daemon=True).start()
        print(f"Backend client -> {self.base_url} (camera {self.camera_id})")

    def stop(self):
        """Ends the threads (the sender after the detection it is sending, if any)."""
        self._running = False
        try:
            self._queue.put_nowait(None)    # wakes the sender up
        except queue.Full:
            pass

    def set_config(self, config: dict):
        """Applies a camera's settings as the API sends them (enabled models, thresholds)."""
        models = {m["type"]: m for m in (config or {}).get("models", []) if "type" in m}
        with self._lock:
            self._models = models
        self.stats["config_loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    def list_cameras(self) -> Optional[list]:
        """Every camera the engine should watch, or None when the API cannot be asked (keep what runs)."""
        if not self.connected_to_api:
            return None
        code, payload = self._request("GET", "/api/Detections/cameras")
        if code == 200 and isinstance(payload, list):
            return payload
        if code == 401:
            self.stats["last_error"] = "HTTP 401: the API refused BACKEND_API_KEY (it must equal the API's Detection:ApiKey)"
        elif code == 404:
            self.stats["last_error"] = "HTTP 404: this API has no /api/Detections/cameras (update and rebuild the API)"
        elif code is not None:
            self.stats["last_error"] = f"HTTP {code}: {payload}"
        return None

    def model_enabled(self, detection_type: str) -> bool:
        """False only when the backend config is loaded and says the model is off / not assigned to this camera.
        Until the first config arrives everything is allowed (the backend filters again anyway)."""
        with self._lock:
            if self._models is None:
                return True
            model = self._models.get(detection_type)
            return bool(model and model.get("isEnabled"))

    def threshold(self, detection_type: str, default: float) -> float:
        with self._lock:
            model = (self._models or {}).get(detection_type)
            return float(model["confidenceThreshold"]) if model and "confidenceThreshold" in model else default

    def send_detection(self, detection_type: str, confidence: float, reason: Optional[str] = None,
                       track_id: Optional[int] = None, snapshot_jpeg: Optional[bytes] = None) -> bool:
        """Queues a detection; never blocks the AI loop. Returns False if the client is off or the queue is full."""
        if not self.enabled:
            return False
        if detection_type not in DETECTION_TYPES:
            raise ValueError(f"Unknown detection type {detection_type!r}")
        item = {
            "fields": {
                "cameraId": str(self.camera_id),
                "type": detection_type,
                "confidence": f"{max(0.0, min(1.0, float(confidence))):.4f}",
                **({"reason": reason[:250]} if reason else {}),
                **({"trackId": str(int(track_id))} if track_id is not None else {}),
            },
            "snapshot": snapshot_jpeg,
        }
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.stats["dropped"] += 1
            print("Backend client: queue full, detection dropped")
            return False

    def status(self) -> dict:
        with self._lock:
            loaded = self._models is not None
        return {"enabled": self.enabled, "url": self.base_url or None, "camera_id": self.camera_id,
                "config_loaded": loaded, "queued": self._queue.qsize(), **self.stats}

    # ------------------------------------------------------------------ loops
    def _send_loop(self):
        while self._running:
            item = self._queue.get()
            if item is None:            # stop()
                break
            body, content_type = _multipart(item["fields"], item["snapshot"])
            for attempt in range(5):
                code, payload = self._request("POST", "/api/Detections", body, content_type)
                if code is not None and 200 <= code < 300:
                    outcome = (payload or {}).get("outcome", "?")
                    self.stats["sent"] += 1
                    if outcome.startswith("Ignored"):
                        self.stats["ignored"] += 1
                        # not an error, but the reason nothing showed up in the dashboard
                        print(f"Camera {self.camera_id}: backend ignored {item['fields']['type']} "
                              f"(confidence {item['fields']['confidence']}): {outcome}")
                    self.stats["last_result"] = f"{item['fields']['type']} -> {outcome}"
                    break
                if code is not None and 400 <= code < 500:      # bad key / unknown camera / invalid data: retrying won't help
                    self.stats["failed"] += 1
                    self.stats["last_error"] = f"HTTP {code}: {payload}"
                    print(f"Backend rejected detection ({code}): {payload}")
                    break
                time.sleep(min(2 ** attempt, 15))               # network error or 5xx: 1, 2, 4, 8, 15 s
            else:
                self.stats["failed"] += 1
                print("Backend unreachable, detection dropped after 5 attempts")

    def _heartbeat_loop(self, status_fn):
        last_online = None
        while self._running:
            try:
                online, fps = status_fn()
            except Exception:
                online, fps = False, 0.0
            body = json.dumps({"cameraId": self.camera_id, "isOnline": bool(online),
                               "fps": round(float(fps), 1) if online else None}).encode()
            code, payload = self._request("POST", "/api/Detections/heartbeat", body, "application/json")
            if code is not None and 400 <= code < 500 and code != 429:
                self.stats["last_error"] = f"heartbeat HTTP {code}: {payload}"
            if online != last_online:
                print(f"Heartbeat: camera {'online' if online else 'offline'} (backend answered {code})")
                last_online = online
            time.sleep(self.heartbeat_sec)

    def _config_loop(self):
        while self._running:
            code, payload = self._request("GET", f"/api/Detections/config/{self.camera_id}")
            if code == 200 and isinstance(payload, dict):
                self.set_config(payload)
            elif code is not None:
                self.stats["last_error"] = f"config HTTP {code}: {payload}"
                if code == 404:
                    print(f"Backend: camera {self.camera_id} not found - check CAMERA_ID")
            time.sleep(self.config_sec)

    # ------------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, body: Optional[bytes] = None, content_type: Optional[str] = None):
        """Returns (status_code, parsed_json_or_text). status_code is None when the backend is unreachable."""
        headers = {"X-Api-Key": self.api_key, "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.base_url + path, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                self.stats["reachable"] = True
                return r.status, _parse(r.read())
        except urllib.error.HTTPError as e:
            self.stats["reachable"] = True
            return e.code, _parse(e.read())
        except Exception as e:                                  # connection refused, DNS, timeout...
            self.stats["reachable"] = False
            self.stats["last_error"] = f"{type(e).__name__}: {e}"
            return None, None


def _parse(raw: bytes):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", "replace")[:300]


def _multipart(fields: dict, jpeg: Optional[bytes]):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    if jpeg:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="snapshot"; filename="snapshot.jpg"\r\n'
                     f'Content-Type: image/jpeg\r\n\r\n'.encode() + jpeg + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def describe_missing(items) -> str:
    """["Helmet", "Vest"] -> "Missing helmet & vest" (the alert reason shown in the dashboard)."""
    names = [str(i).lower() for i in items] or ["PPE"]
    return "Missing " + " & ".join(names)
