"""Unit tests for app/integrations/fleet.py: the engine follows the dashboard's camera list.

Run from petrovision-ppe-engine/:   python -m unittest discover -s tests -v
"""
import unittest

from app.integrations.fleet import CameraFleet


class FakePipeline:
    def __init__(self, camera, source):
        self.camera, self.source = camera, source
        self.stopped = False
        self.updates = []

    def update(self, camera):
        self.updates.append(camera)

    def stop(self):
        self.stopped = True


def cam(camera_id, url=None, models=("PPE",)):
    return {"cameraId": camera_id, "name": f"Cam {camera_id}", "streamUrl": url or f"rtsp://10.0.0.{camera_id}/stream1",
            "models": [{"type": t, "isEnabled": True, "confidenceThreshold": 0.7} for t in models]}


class FleetTests(unittest.TestCase):
    def setUp(self):
        self.started = []
        self.answer = []

        def start(camera, source):
            p = FakePipeline(camera, source)
            self.started.append(p)
            return p

        self.fleet = CameraFleet(lambda: self.answer, start)

    def test_a_camera_added_in_the_dashboard_starts_without_any_engine_setting(self):
        self.answer = [cam(1), cam(2)]
        self.assertEqual(self.fleet.refresh()["started"], [1, 2])

        self.answer = [cam(1), cam(2), cam(6)]
        changes = self.fleet.refresh()

        self.assertEqual(changes["started"], [6])
        self.assertEqual(sorted(self.fleet.pipelines()), [1, 2, 6])
        self.assertEqual(self.fleet.get(6).source, "rtsp://10.0.0.6/stream1")

    def test_a_removed_camera_stops(self):
        self.answer = [cam(1), cam(2)]
        self.fleet.refresh()
        first = self.fleet.get(1)

        self.answer = [cam(2)]
        self.assertEqual(self.fleet.refresh()["stopped"], [1])
        self.assertTrue(first.stopped)
        self.assertIsNone(self.fleet.get(1))

    def test_a_new_stream_address_restarts_only_that_camera(self):
        self.answer = [cam(1), cam(2)]
        self.fleet.refresh()
        old, other = self.fleet.get(1), self.fleet.get(2)

        self.answer = [cam(1, "rtsp://10.0.0.99/stream2"), cam(2)]
        changes = self.fleet.refresh()

        self.assertEqual(changes["restarted"], [1])
        self.assertTrue(old.stopped)
        self.assertEqual(self.fleet.get(1).source, "rtsp://10.0.0.99/stream2")
        self.assertIs(self.fleet.get(2), other)
        self.assertFalse(other.stopped)

    def test_model_changes_reach_the_running_pipeline_without_a_restart(self):
        self.answer = [cam(1)]
        self.fleet.refresh()
        running = self.fleet.get(1)

        self.answer = [cam(1, models=("PPE", "Fire"))]
        self.fleet.refresh()

        self.assertIs(self.fleet.get(1), running)
        self.assertEqual([m["type"] for m in running.updates[-1]["models"]], ["PPE", "Fire"])

    def test_nothing_stops_while_the_api_cannot_be_reached(self):
        self.answer = [cam(1)]
        self.fleet.refresh()

        self.answer = None
        self.assertIsNone(self.fleet.refresh())
        self.assertFalse(self.fleet.get(1).stopped)

    def test_a_local_source_stands_in_for_one_camera(self):
        self.fleet.local_sources = {2: "/dev/video0"}
        self.answer = [cam(1), cam(2)]
        self.fleet.refresh()

        self.assertEqual(self.fleet.get(2).source, "/dev/video0")
        self.assertEqual(self.fleet.get(1).source, "rtsp://10.0.0.1/stream1")

    def test_max_cameras_watches_the_lowest_ids_and_says_which_are_left_out(self):
        self.fleet.max_cameras = 2
        self.answer = [cam(5), cam(1), cam(3)]
        self.fleet.refresh()

        self.assertEqual(sorted(self.fleet.pipelines()), [1, 3])
        self.assertEqual(self.fleet.skipped, [5])

    def test_one_camera_that_cannot_start_does_not_stop_the_others(self):
        def start(camera, source):
            if camera["cameraId"] == 2:
                raise RuntimeError("no such device")
            return FakePipeline(camera, source)

        fleet = CameraFleet(lambda: [cam(1), cam(2), cam(3)], start)
        fleet.refresh()

        self.assertEqual(sorted(fleet.pipelines()), [1, 3])
        self.assertEqual(fleet.errors, 1)


if __name__ == "__main__":
    unittest.main()
