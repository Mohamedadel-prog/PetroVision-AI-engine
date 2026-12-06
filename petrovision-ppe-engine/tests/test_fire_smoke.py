"""Unit tests for app/engine/fire_smoke_engine.py with a fake YOLO model (no weights / GPU needed).

Run from petrovision-ppe-engine/:   python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from app.engine.fire_smoke_engine import FireSmokeDetector


class _Boxes:
    def __init__(self, dets):
        self.cls = _T([d[0] for d in dets])
        self.conf = _T([d[1] for d in dets])
        self.xyxy = _T([list(d[2]) for d in dets])
        self._n = len(dets)

    def __len__(self):
        return self._n


class _T(list):
    def tolist(self):
        return list(self)


class FakeModel:
    """Mimics ultralytics: .names and .predict(...)[0].boxes.{cls,conf,xyxy}."""
    names = {0: "fire", 1: "smoke"}

    def __init__(self):
        self.next = []          # detections returned by the next predict: [(cls, conf, (x1, y1, x2, y2))]
        self.calls = 0

    def predict(self, frame, **kwargs):
        self.calls += 1
        return [type("R", (), {"boxes": _Boxes(self.next)})()]


FIRE = (0, 0.8, (10, 10, 50, 50))
SMOKE = (1, 0.6, (60, 10, 120, 80))
FRAME = np.zeros((360, 640, 3), dtype=np.uint8)


class FireSmokeTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.det = FireSmokeDetector("unused.pt", model=self.model, fire_hold=2.0, smoke_hold=5.0,
                                     ratio=0.7, cooldown=60.0, min_samples=3)

    def run_for(self, seconds, dets, start=0.0, step=0.5, enabled=("Fire", "Smoke")):
        self.model.next = dets
        events, t = [], start
        while t <= start + seconds + 1e-9:
            events += [(t, e) for e in self.det.detect(FRAME, now=t, enabled=enabled)]
            t += step
        return events, t

    def test_single_frame_never_alerts(self):
        self.model.next = [FIRE]
        self.assertEqual(self.det.detect(FRAME, now=0.0), [])

    def test_fire_confirmed_after_about_two_seconds(self):
        events, _ = self.run_for(3.0, [FIRE])
        self.assertEqual(len(events), 1)
        t, e = events[0]
        self.assertEqual(e["type"], "Fire")
        self.assertGreaterEqual(t, 1.5)
        self.assertLessEqual(t, 2.0)
        self.assertAlmostEqual(e["confidence"], 0.8)
        self.assertEqual(e["boxes"], [(0.8, (10, 10, 50, 50))])

    def test_smoke_needs_longer_confirmation(self):
        events, _ = self.run_for(3.0, [SMOKE])
        self.assertEqual(events, [])                       # 3 s of smoke is not enough
        events, _ = self.run_for(3.0, [SMOKE], start=3.5)
        self.assertEqual([e["type"] for _, e in events], ["Smoke"])

    def test_flickering_detection_is_not_confirmed(self):
        t = 0.0
        for i in range(20):                                # present in 1 sample of 3 -> ratio 0.33 < 0.7
            self.model.next = [FIRE] if i % 3 == 0 else []
            self.assertEqual(self.det.detect(FRAME, now=t), [])
            t += 0.5

    def test_one_event_while_the_fire_continues(self):
        events, _ = self.run_for(30.0, [FIRE])
        self.assertEqual(len(events), 1)

    def test_new_event_only_after_clearing_and_cooldown(self):
        events, t = self.run_for(3.0, [FIRE])
        self.assertEqual(len(events), 1)
        _, t = self.run_for(3.0, [], start=t)               # fire cleared
        events, t = self.run_for(3.0, [FIRE], start=t)      # back within the 60 s cooldown
        self.assertEqual(events, [])
        _, t = self.run_for(3.0, [], start=t)
        events, _ = self.run_for(3.0, [FIRE], start=70.0)   # after the cooldown
        self.assertEqual(len(events), 1)

    def test_sustained_smoke_is_reported_again_after_the_cooldown(self):
        events, _ = self.run_for(70.0, [SMOKE])
        self.assertEqual([event["type"] for _, event in events], ["Smoke", "Smoke"])
        self.assertGreaterEqual(events[1][0] - events[0][0], 60.0)

    def test_fire_and_smoke_are_independent(self):
        events, _ = self.run_for(6.0, [FIRE, SMOKE])
        self.assertEqual(sorted(e["type"] for _, e in events), ["Fire", "Smoke"])

    def test_disabled_type_is_ignored(self):
        events, _ = self.run_for(6.0, [FIRE, SMOKE], enabled=("Smoke",))
        self.assertEqual([e["type"] for _, e in events], ["Smoke"])

    def test_draw_uses_recent_boxes_only(self):
        self.model.next = [FIRE]
        self.det.detect(FRAME, now=0.0)
        drawn = self.det.draw(FRAME.copy(), now=1.0)
        self.assertGreater(int(drawn.sum()), 0)            # boxes drawn
        stale = self.det.draw(FRAME.copy(), now=5.0)
        self.assertEqual(int(stale.sum()), 0)              # older than 1.5 s -> nothing drawn

    def test_boxes_below_the_cameras_alert_threshold_do_not_count(self):
        # FIRE is detected at 0.80: with "Alert from 85%" it never confirms, with 70% it does.
        self.model.next = [FIRE]
        events = [e for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
                  for e in self.det.detect(FRAME, now=t, min_conf={"Fire": 0.85})]
        self.assertEqual(events, [])
        events = [e for t in (3.0, 3.5, 4.0, 4.5, 5.0)
                  for e in self.det.detect(FRAME, now=t, min_conf={"Fire": 0.70})]
        self.assertEqual([e["type"] for e in events], ["Fire"])
        self.assertGreaterEqual(events[0]["confidence"], 0.70)        # what the API checks against

    def test_each_camera_confirms_on_its_own_with_one_shared_model(self):
        other = self.det.for_camera()
        self.assertIs(other.model, self.model)                          # loaded once
        self.model.next = [FIRE]
        for t in (0.0, 0.5, 1.0, 1.5, 2.0):
            self.det.detect(FRAME, now=t)                                # camera A sees fire for 2 s
        self.assertEqual(other.detect(FRAME, now=2.0), [])               # camera B saw it once: not confirmed
        self.assertTrue(self.det.status()["active"]["Fire"])
        self.assertFalse(other.status()["active"]["Fire"])

    def test_model_without_fire_classes_is_rejected(self):
        model = FakeModel()
        model.names = {0: "person", 1: "car"}
        with self.assertRaises(ValueError):
            FireSmokeDetector("unused.pt", model=model)


if __name__ == "__main__":
    unittest.main()
