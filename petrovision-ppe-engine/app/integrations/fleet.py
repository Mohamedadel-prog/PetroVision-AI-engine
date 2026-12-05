"""Keeps one pipeline running per camera the PetroVision API lists (GET /api/Detections/cameras).

The dashboard is the single place where cameras are added, edited and removed; the engine follows it:
  * a new camera           -> a pipeline starts (stream reader + models + heartbeat)
  * its stream URL changed -> its pipeline restarts on the new address
  * models / thresholds    -> applied to the running pipeline, no restart
  * a removed camera       -> its pipeline stops
If the API cannot be reached, nothing is stopped: the cameras keep being watched and reported as soon
as it is back (detections are queued and retried by each camera's client).

Pure Python (no OpenCV / torch) so it is unit tested on its own; main.py supplies the pipeline factory.
"""
import threading
import time
from typing import Callable, Dict, Optional, Protocol


class Pipeline(Protocol):
    source: str

    def update(self, camera: dict) -> None: ...

    def stop(self) -> None: ...


class CameraFleet:
    def __init__(self, list_cameras: Callable[[], Optional[list]], start_pipeline: Callable[[dict, str], Pipeline],
                 interval: float = 15.0, local_sources: Optional[Dict[int, str]] = None, max_cameras: int = 0):
        """
        list_cameras()            -> the API's camera list, or None when it could not be read
        start_pipeline(cam, src)  -> a running pipeline for that camera, reading from src
        local_sources             -> {camera_id: source} opened instead of the API's address (e.g. a USB webcam)
        max_cameras               -> 0 = no limit; otherwise the lowest ids are watched and the rest reported
        """
        self._list = list_cameras
        self._start = start_pipeline
        self.interval = interval
        self.local_sources = dict(local_sources or {})
        self.max_cameras = max_cameras
        self._pipelines: Dict[int, Pipeline] = {}
        self._lock = threading.Lock()
        self._running = False
        self.last_sync: Optional[str] = None
        self.skipped: list = []           # camera ids over max_cameras
        self.errors = 0

    # ------------------------------------------------------------------ state
    def pipelines(self) -> Dict[int, Pipeline]:
        with self._lock:
            return dict(self._pipelines)

    def get(self, camera_id: int) -> Optional[Pipeline]:
        with self._lock:
            return self._pipelines.get(camera_id)

    def source_for(self, camera: dict) -> str:
        return self.local_sources.get(int(camera["cameraId"])) or (camera.get("streamUrl") or "")

    # ------------------------------------------------------------------ sync
    def sync(self, cameras: list) -> dict:
        """Makes the running pipelines match `cameras`. Returns what changed (ids), for logs and tests."""
        wanted = sorted((c for c in cameras if c.get("cameraId")), key=lambda c: int(c["cameraId"]))
        self.skipped = []
        if self.max_cameras > 0 and len(wanted) > self.max_cameras:
            self.skipped = [int(c["cameraId"]) for c in wanted[self.max_cameras:]]
            wanted = wanted[:self.max_cameras]
        by_id = {int(c["cameraId"]): c for c in wanted}
        changes = {"started": [], "restarted": [], "stopped": [], "updated": []}

        with self._lock:
            current = dict(self._pipelines)

        for camera_id in [i for i in current if i not in by_id]:
            self._stop(camera_id, current[camera_id])
            changes["stopped"].append(camera_id)

        for camera_id, camera in by_id.items():
            source = self.source_for(camera)
            running = current.get(camera_id)
            if running is not None and running.source == source:
                running.update(camera)
                changes["updated"].append(camera_id)
                continue
            if running is not None:
                self._stop(camera_id, running)
            try:
                pipeline = self._start(camera, source)
            except Exception as e:          # one camera that cannot start must not stop the others
                self.errors += 1
                print(f"Camera {camera_id}: could not start ({e})")
                continue
            with self._lock:
                self._pipelines[camera_id] = pipeline
            changes["restarted" if running is not None else "started"].append(camera_id)

        self.last_sync = time.strftime("%Y-%m-%dT%H:%M:%S")
        for kind in ("started", "restarted", "stopped"):
            if changes[kind]:
                print(f"Cameras {kind}: {changes[kind]}")
        if self.skipped:
            print(f"MAX_CAMERAS={self.max_cameras}: not watching cameras {self.skipped}")
        return changes

    def refresh(self) -> Optional[dict]:
        """One poll: reads the list and syncs. None when the list could not be read (nothing changes)."""
        cameras = self._list()
        if cameras is None:
            return None
        return self.sync(cameras)

    def _stop(self, camera_id: int, pipeline: Pipeline):
        with self._lock:
            if self._pipelines.get(camera_id) is pipeline:
                del self._pipelines[camera_id]
        try:
            pipeline.stop()
        except Exception as e:
            print(f"Camera {camera_id}: error while stopping ({e})")

    # ------------------------------------------------------------------ loop
    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._running = False
        for camera_id, pipeline in self.pipelines().items():
            self._stop(camera_id, pipeline)

    def _loop(self):
        while self._running:
            try:
                self.refresh()
            except Exception as e:
                self.errors += 1
                print(f"Camera list refresh failed: {e}")
            time.sleep(self.interval)
