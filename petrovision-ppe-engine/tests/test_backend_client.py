"""Unit tests for app/integrations/backend_client.py against a fake PetroVision API (standard library only).

Run from petrovision-ppe-engine/:   python -m unittest discover -s tests -v
"""
import email
import email.policy
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.integrations.backend_client import BackendClient, describe_missing

API_KEY = "test-key-0123456789"


class FakeApi(BaseHTTPRequestHandler):
    detections, heartbeats = [], []
    fail_next = 0                    # answer 500 this many times
    camera_lists = 0
    models = [{"type": "PPE", "isEnabled": True, "confidenceThreshold": 0.7, "cooldownMinutes": 2},
              {"type": "Fire", "isEnabled": False, "confidenceThreshold": 0.6, "cooldownMinutes": 2}]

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
            return self._reply(401, {"detail": "Invalid or missing API key."})
        if self.path == "/api/Detections/cameras":
            FakeApi.camera_lists += 1
            return self._reply(200, [{"cameraId": 2, "name": "Cam 2", "streamUrl": "rtsp://admin:pw@10.0.0.2/stream1",
                                      "models": FakeApi.models}])
        if self.path == "/api/Detections/config/2":
            return self._reply(200, {"cameraId": 2, "name": "Cam 2", "models": FakeApi.models})
        return self._reply(404, {"detail": "Camera not found."})

    def do_POST(self):
        if self.headers.get("X-Api-Key") != API_KEY:
            return self._reply(401, {"detail": "Invalid or missing API key."})
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/api/Detections/heartbeat":
            FakeApi.heartbeats.append(json.loads(raw))
            return self._reply(204)
        if FakeApi.fail_next > 0:
            FakeApi.fail_next -= 1
            return self._reply(500, {"detail": "boom"})
        message = email.message_from_bytes(
            f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + raw, policy=email.policy.HTTP)
        record = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            data = part.get_payload(decode=True)
            record[name] = data if name == "snapshot" else data.decode()
        FakeApi.detections.append(record)
        self._reply(200, {"outcome": "AlertCreated", "id": len(FakeApi.detections)})


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


class BackendClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        FakeApi.detections.clear()
        FakeApi.heartbeats.clear()
        FakeApi.fail_next = 0

    def make(self, key=API_KEY, camera_id=2):
        client = BackendClient(self.url, key, camera_id, heartbeat_sec=0.2, config_sec=0.2, timeout=2)
        client.start(lambda: (True, 7.5))
        self.addCleanup(client.stop)
        return client

    def test_disabled_without_settings(self):
        client = BackendClient("", "", None)
        client.start(lambda: (True, 1.0))
        self.assertFalse(client.enabled)
        self.assertFalse(client.send_detection("PPE", 0.9))

    def test_detection_is_sent_as_multipart_with_snapshot(self):
        client = self.make()
        jpeg = b"\xff\xd8\xff\xe0" + b"x" * 100
        self.assertTrue(client.send_detection("PPE", 0.93, "Missing helmet & vest", 14, jpeg))
        self.assertTrue(wait_for(lambda: FakeApi.detections))
        d = FakeApi.detections[0]
        self.assertEqual(d["cameraId"], "2")
        self.assertEqual(d["type"], "PPE")
        self.assertEqual(d["confidence"], "0.9300")
        self.assertEqual(d["reason"], "Missing helmet & vest")
        self.assertEqual(d["trackId"], "14")
        self.assertEqual(d["snapshot"], jpeg)
        self.assertTrue(wait_for(lambda: client.stats["sent"] == 1))
        self.assertEqual(client.stats["last_result"], "PPE -> AlertCreated")

    def test_confidence_is_clamped_and_optional_fields_omitted(self):
        self.make().send_detection("Fire", 1.7)
        self.assertTrue(wait_for(lambda: FakeApi.detections))
        d = FakeApi.detections[0]
        self.assertEqual(d["confidence"], "1.0000")
        self.assertNotIn("reason", d)
        self.assertNotIn("trackId", d)
        self.assertNotIn("snapshot", d)

    def test_server_error_is_retried(self):
        FakeApi.fail_next = 1
        client = self.make()
        client.send_detection("Smoke", 0.8)
        self.assertTrue(wait_for(lambda: FakeApi.detections, timeout=6))
        self.assertEqual(client.stats["failed"], 0)

    def test_wrong_api_key_is_not_retried(self):
        client = self.make(key="wrong-key-000000000")
        client.send_detection("PPE", 0.9)
        self.assertTrue(wait_for(lambda: client.stats["failed"] == 1))
        self.assertIn("401", client.stats["last_error"])
        self.assertEqual(FakeApi.detections, [])

    def test_heartbeat_reports_camera_and_fps(self):
        self.make()
        self.assertTrue(wait_for(lambda: FakeApi.heartbeats))
        self.assertEqual(FakeApi.heartbeats[0], {"cameraId": 2, "isOnline": True, "fps": 7.5})

    def test_config_drives_model_enabled(self):
        client = self.make()
        self.assertTrue(client.model_enabled("Fire"))                    # not loaded yet -> allowed
        self.assertTrue(wait_for(lambda: client.status()["config_loaded"]))
        self.assertTrue(client.model_enabled("PPE"))
        self.assertFalse(client.model_enabled("Fire"))                   # disabled in the dashboard
        self.assertFalse(client.model_enabled("Smoke"))                  # not assigned to this camera
        self.assertEqual(client.threshold("Fire", 0.5), 0.6)
        self.assertEqual(client.threshold("Smoke", 0.5), 0.5)

    def test_lists_the_cameras_to_watch(self):
        client = BackendClient(self.url, API_KEY, None)
        cameras = client.list_cameras()
        self.assertEqual([c["cameraId"] for c in cameras], [2])
        self.assertEqual(cameras[0]["streamUrl"], "rtsp://admin:pw@10.0.0.2/stream1")

    def test_no_list_without_the_api_or_with_a_wrong_key(self):
        self.assertIsNone(BackendClient("", "", None).list_cameras())
        wrong = BackendClient(self.url, "wrong-key-000000000", None)
        self.assertIsNone(wrong.list_cameras())
        self.assertIn("401", wrong.stats["last_error"])
        unreachable = BackendClient("http://127.0.0.1:9", API_KEY, None, timeout=1)
        self.assertIsNone(unreachable.list_cameras())
        self.assertFalse(unreachable.stats["reachable"])

    def test_config_from_the_camera_list_needs_no_polling(self):
        client = BackendClient(self.url, API_KEY, 2, heartbeat_sec=0.2, config_sec=0, timeout=2)
        client.set_config({"models": [{"type": "Smoke", "isEnabled": True, "confidenceThreshold": 0.5}]})
        client.start(lambda: (True, 5.0))
        self.addCleanup(client.stop)
        self.assertTrue(wait_for(lambda: FakeApi.heartbeats))
        self.assertTrue(client.model_enabled("Smoke"))
        self.assertFalse(client.model_enabled("PPE"))           # no config poll replaced it

    def test_stop_ends_the_sender(self):
        client = self.make()
        client.stop()
        time.sleep(0.3)
        self.assertTrue(client.send_detection("PPE", 0.9))       # queued, but nobody sends it any more
        time.sleep(0.5)
        self.assertEqual(FakeApi.detections, [])

    def test_unknown_camera_is_reported(self):
        client = self.make(camera_id=99)
        self.assertTrue(wait_for(lambda: "404" in (client.stats["last_error"] or "")))
        self.assertFalse(client.status()["config_loaded"])

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make().send_detection("Smoking", 0.9)

    def test_describe_missing(self):
        self.assertEqual(describe_missing(["Helmet", "Vest"]), "Missing helmet & vest")
        self.assertEqual(describe_missing(["Vest"]), "Missing vest")


if __name__ == "__main__":
    unittest.main()
