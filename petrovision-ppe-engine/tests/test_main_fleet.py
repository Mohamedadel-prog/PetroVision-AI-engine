"""End-to-end check of app/main.py's camera handling, with the AI models replaced by fakes:
the engine watches every camera the API lists, follows additions and removals, and reports each one.

Needs fastapi + httpx (in requirements); torch / ultralytics / CLIP are not loaded.
Run from petrovision-ppe-engine/:   python -m unittest tests.test_main_fleet -v
"""
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import fastapi  # noqa: F401
    from fastapi.testclient import TestClient
except ImportError:          # pragma: no cover
    TestClient = None

API_KEY = "fleet-test-key-0123"


class FakeApi(BaseHTTPRequestHandler):
    cameras = []
    heartbeats = []

    def log_message(self, *args):
        pass

    def _reply(self, code, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("X-Api-Key") != API_KEY:
            return self._reply(401)
        if self.path == "/api/Detections/cameras":
            return self._reply(200, FakeApi.cameras)
        return self._reply(404)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/api/Detections/heartbeat":
            FakeApi.heartbeats.append(json.loads(raw))
        self._reply(204)


def camera(camera_id, models=("PPE",)):
    return {"cameraId": camera_id, "name": f"Cam {camera_id}", "streamUrl": f"rtsp://10.0.0.{camera_id}/stream1",
            "models": [{"type": t, "isEnabled": True, "confidenceThreshold": 0.7, "cooldownMinutes": 2} for t in models]}


class FakeCapture:
    def __init__(self, source):
        self.source = source

    def isOpened(self):
        return True

    def grab(self):
        time.sleep(0.02)
        return True

    def retrieve(self):
        return True, np.zeros((360, 640, 3), dtype=np.uint8)

    def read(self):
        return self.retrieve()

    def release(self):
        pass


class FakeEngine:
    device = "cpu"

    def __init__(self, *args):
        self.last_instant = {"pass_ids": [], "violation_details": [], "pending": []}
        self.last_new_alerts = []
        self.frames = 0

    def _new_session(self):
        return FakeEngine()

    def process_frame(self, frame):
        self.frames += 1
        return frame, None


def wait_for(cond, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


@unittest.skipIf(TestClient is None, "fastapi / httpx not installed")
class MainFleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        FakeApi.cameras = [camera(1), camera(2, ("Fire",))]

        cls.cwd = os.getcwd()
        cls.tmp = tempfile.TemporaryDirectory()
        os.chdir(cls.tmp.name)       # snapshots / temp_videos are written here
        cls.env = {"BACKEND_URL": f"http://127.0.0.1:{cls.server.server_address[1]}", "BACKEND_API_KEY": API_KEY,
                   "BACKEND_HEARTBEAT_SEC": "0.2", "BACKEND_CAMERAS_SEC": "0.3", "FIRE_SMOKE_ENABLED": "false",
                   "RTSP_CAMERA_URL": "", "CAMERA_ID": ""}
        cls.saved_env = {k: os.environ.get(k) for k in cls.env}
        os.environ.update(cls.env)

        cls.saved_modules = {m: sys.modules.get(m) for m in ("torch", "app.engine.ppe_engine", "app.main")}
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                sys.modules["torch"] = types.SimpleNamespace(set_num_threads=lambda n: None)
        sys.modules["app.engine.ppe_engine"] = types.SimpleNamespace(PetroVisionUltimateEngine=FakeEngine)
        camera_module = importlib.import_module("app.integrations.camera")
        cls.real_open = camera_module.open_capture
        camera_module.open_capture = FakeCapture
        sys.modules.pop("app.main", None)
        cls.main = importlib.import_module("app.main")
        cls.client = TestClient(cls.main.app)

    @classmethod
    def tearDownClass(cls):
        cls.main.fleet.stop()
        importlib.import_module("app.integrations.camera").open_capture = cls.real_open
        for name, module in cls.saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for k, v in cls.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        os.chdir(cls.cwd)
        cls.server.shutdown()

    def test_follows_the_dashboard_and_reports_every_camera(self):
        # Every listed camera is watched and reported online, with nothing set per camera.
        self.assertTrue(wait_for(lambda: {h["cameraId"] for h in FakeApi.heartbeats if h["isOnline"]} >= {1, 2}))
        cams = self.client.get("/api/v1/cameras").json()
        self.assertEqual([(c["camera_id"], c["models"]) for c in cams], [(1, ["PPE"]), (2, ["Fire"])])
        self.assertEqual(self.client.get("/api/v1/health").json()["cameras_watched"], 2)

        # PPE is off on camera 2: its frames are shown but never go through the PPE model.
        self.assertEqual(self.main.fleet.get(2).session.frames, 0)
        self.assertTrue(wait_for(lambda: self.main.fleet.get(1).session.frames > 0))

        # Added in the dashboard -> watched; removed -> stopped. No restart, no .env.
        removed = self.main.fleet.get(1)
        FakeApi.cameras = [camera(2, ("Fire",)), camera(6)]
        self.assertTrue(wait_for(lambda: sorted(self.main.fleet.pipelines()) == [2, 6]))
        self.assertFalse(removed.worker.running)
        FakeApi.heartbeats.clear()
        self.assertTrue(wait_for(lambda: any(h["cameraId"] == 6 and h["isOnline"] for h in FakeApi.heartbeats)))

        self.assertEqual(self.client.get("/api/v1/live/stats", params={"camera_id": 6}).status_code, 200)

        # The grid's picture: the latest encoded frame, as is.
        self.assertTrue(wait_for(lambda: self.main.fleet.get(6).worker.get_frame()[1] is not None))
        shot = self.client.get("/api/v1/cameras/6/snapshot")
        self.assertEqual(shot.status_code, 200)
        self.assertEqual(shot.headers["content-type"], "image/jpeg")
        self.assertEqual(shot.content[:2], b"\xff\xd8")
        self.assertEqual(self.client.get("/api/v1/cameras/1/snapshot").status_code, 404)    # removed
        self.assertEqual(self.client.get("/api/v1/cameras/1/stream").status_code, 404)


if __name__ == "__main__":
    unittest.main()
