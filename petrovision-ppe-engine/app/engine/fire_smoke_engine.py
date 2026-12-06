"""Fire & smoke detection (YOLO26s trained in petrovision-fire-smoke-detection, classes: fire, smoke).

Runs in its own thread on the same camera frames as the PPE engine, about twice per second: fire and smoke
change slowly, so analysing every frame would only cost GPU/CPU.

A box counts only at or above the camera's "Alert from" confidence set in the dashboard (min_conf), the same
threshold the API applies, so every confirmed event is one the API accepts.

An event is raised only when the hazard is confirmed over time (a single frame never alerts):
  * Fire : present in >= FIRE_SMOKE_RATIO of the samples of the last FIRE_HOLD_SEC  (default 2 s)
  * Smoke: present in >= FIRE_SMOKE_RATIO of the samples of the last SMOKE_HOLD_SEC (default 5 s)
    (longer: on the validation set most false positives on background were "smoke" - steam, dust, fog)
Fire waits for the hazard to clear before another report. Confirmed smoke is reported periodically so the API
can raise a fresh warning after an operator acknowledges the previous one. Reports respect FIRE_SMOKE_COOLDOWN_SEC.

In the backend, Fire creates an incident and Smoke a High alert.
"""
import os
import threading
import time
from collections import deque
from typing import Callable, Iterable, Optional

import cv2

CLASS_TO_TYPE = {"fire": "Fire", "smoke": "Smoke"}
COLORS = {"Fire": (0, 69, 255), "Smoke": (170, 170, 170)}      # BGR: orange-red, grey


class FireSmokeDetector:
    def __init__(self, weights: str, device: Optional[str] = None, conf: float = 0.35, imgsz: int = 640,
                 fire_hold: float = 2.0, smoke_hold: float = 5.0, ratio: float = 0.7, cooldown: float = 60.0,
                 min_samples: int = 3, model=None, model_lock: Optional[threading.Lock] = None):
        if model is None:
            from ultralytics import YOLO          # YOLO26 needs ultralytics >= 8.4
            model = YOLO(weights)
        self.model = model
        self.weights = weights
        # One model, many cameras: ultralytics predictors are not thread-safe, so calls take turns.
        self._model_lock = model_lock or threading.Lock()
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.hold = {"Fire": fire_hold, "Smoke": smoke_hold}
        self.ratio = ratio
        self.cooldown = cooldown
        self.min_samples = min_samples

        names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        self.class_types = {int(i): CLASS_TO_TYPE[n.lower()] for i, n in names.items() if n.lower() in CLASS_TO_TYPE}
        if not self.class_types:
            raise ValueError(f"The model has no 'fire' or 'smoke' class (classes: {list(names.values())})")

        self._history = {t: deque() for t in CLASS_TO_TYPE.values()}   # (time, present, max_conf)
        self._active = {t: False for t in CLASS_TO_TYPE.values()}
        self._last_event = {t: float("-inf") for t in CLASS_TO_TYPE.values()}
        self._lock = threading.Lock()
        self._boxes = []            # [(type, conf, (x1, y1, x2, y2))] from the last run
        self._boxes_time = 0.0
        self.last_run_ms = 0.0

    # ------------------------------------------------------------------ detection
    def detect(self, frame, now: Optional[float] = None, enabled: Iterable[str] = ("Fire", "Smoke"),
               min_conf: Optional[dict] = None) -> list:
        """Runs the model on one frame and returns the CONFIRMED new events:
        [{"type": "Fire"|"Smoke", "confidence": 0..1, "boxes": [(conf, (x1, y1, x2, y2)), ...]}]
        min_conf: {"Fire": 0.45, ...} boxes below it are ignored (default: the model's own conf)."""
        now = time.monotonic() if now is None else now
        enabled = set(enabled)
        min_conf = min_conf or {}
        t0 = time.perf_counter()
        with self._model_lock:
            result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        self.last_run_ms = (time.perf_counter() - t0) * 1000

        found = {t: [] for t in CLASS_TO_TYPE.values()}
        if result.boxes is not None and len(result.boxes):
            for cls, conf, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
                hazard = self.class_types.get(int(cls))
                if hazard in enabled and conf >= min_conf.get(hazard, 0.0):
                    found[hazard].append((float(conf), tuple(int(v) for v in box)))

        with self._lock:
            self._boxes = [(t, c, b) for t, items in found.items() for c, b in items]
            self._boxes_time = now

        events = []
        for hazard, items in found.items():
            history = self._history[hazard]
            history.append((now, bool(items), max((c for c, _ in items), default=0.0)))
            while history and now - history[0][0] > self.hold[hazard]:
                history.popleft()
            if hazard not in enabled:
                history.clear()
                self._active[hazard] = False
                continue

            present = [h for h in history if h[1]]
            share = len(present) / len(history)
            spans_window = now - history[0][0] >= self.hold[hazard] * 0.75
            confirmed = len(history) >= self.min_samples and spans_window and share >= self.ratio

            repeat_smoke = hazard == "Smoke" and bool(items)
            report_due = now - self._last_event[hazard] >= self.cooldown
            if confirmed and report_due and (repeat_smoke or (hazard == "Fire" and not self._active[hazard])):
                self._active[hazard] = True
                self._last_event[hazard] = now
                events.append({
                    "type": hazard,
                    "confidence": round(sum(h[2] for h in present) / len(present), 3),
                    "boxes": items,
                })
            elif self._active[hazard] and share < 0.3:
                self._active[hazard] = False       # cleared: the next confirmed occurrence is a new event
        return events

    # ------------------------------------------------------------------ overlay
    def draw(self, frame, max_age: float = 1.5, now: Optional[float] = None):
        """Draws the latest fire/smoke boxes on a frame (in place). Boxes older than max_age seconds are skipped."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if now - self._boxes_time > max_age:
                return frame
            boxes = list(self._boxes)
        h, w = frame.shape[:2]
        scale = max(0.5, min(w, h) / 720)
        for hazard, conf, (x1, y1, x2, y2) in boxes:
            color = COLORS[hazard]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(3 * scale)))
            label = f"{hazard.upper()} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), 2,
                        cv2.LINE_AA)
        return frame

    def for_camera(self) -> "FireSmokeDetector":
        """A detector for another camera: same model (loaded once), its own confirmation history."""
        return FireSmokeDetector(self.weights, device=self.device, conf=self.conf, imgsz=self.imgsz,
                                 fire_hold=self.hold["Fire"], smoke_hold=self.hold["Smoke"], ratio=self.ratio,
                                 cooldown=self.cooldown, min_samples=self.min_samples, model=self.model,
                                 model_lock=self._model_lock)

    def status(self) -> dict:
        return {"classes": sorted(set(self.class_types.values())), "active": dict(self._active),
                "last_run_ms": round(self.last_run_ms, 1)}


class FireSmokeWorker:
    """Background thread: takes the newest camera frame every `interval` seconds, runs the detector and
    hands confirmed events to `on_event(event, frame_with_boxes)`. Never blocks the PPE worker."""

    def __init__(self, detector: FireSmokeDetector, read_frame: Callable, on_event: Callable,
                 enabled_types: Callable[[], Iterable[str]], interval: float = 0.5,
                 min_conf: Optional[Callable[[], dict]] = None):
        self.detector = detector
        self.read_frame = read_frame
        self.on_event = on_event
        self.enabled_types = enabled_types
        self.min_conf = min_conf or (lambda: {})
        self.interval = interval
        self.running = True
        self.errors = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        last_frame = None
        while self.running:
            started = time.monotonic()
            try:
                enabled = [t for t in self.enabled_types() if t in self.detector.class_types.values()]
                ok, frame = self.read_frame()
                if enabled and ok and frame is not None and frame is not last_frame:
                    last_frame = frame
                    for event in self.detector.detect(frame, enabled=enabled, min_conf=self.min_conf()):
                        evidence = self.detector.draw(frame.copy(), max_age=float("inf"))
                        self.on_event(event, evidence)
            except Exception as e:          # a bad frame or a driver hiccup must not kill the thread
                self.errors += 1
                print(f"Fire/smoke worker error: {e}")
            time.sleep(max(0.0, self.interval - (time.monotonic() - started)))

    def stop(self):
        self.running = False


def load_from_env(base_dir) -> Optional[FireSmokeDetector]:
    """Builds the detector from FIRE_SMOKE_* settings. Returns None (feature off) when disabled or the
    weights file is missing, so the PPE engine keeps working without it."""
    mode = os.getenv("FIRE_SMOKE_ENABLED", "auto").lower()
    if mode in ("0", "false", "no", "off"):
        return None
    weights = os.getenv("FIRE_SMOKE_WEIGHTS", str(base_dir / "models" / "weights" / "fire_smoke.pt"))
    if not os.path.isfile(weights):
        msg = f"Fire/smoke weights not found at {weights}"
        if mode in ("1", "true", "yes", "on"):
            raise FileNotFoundError(msg)
        print(f"{msg} - fire/smoke detection is off (set FIRE_SMOKE_WEIGHTS)")
        return None
    detector = FireSmokeDetector(
        weights,
        device=os.getenv("FIRE_SMOKE_DEVICE") or None,
        conf=float(os.getenv("FIRE_SMOKE_CONF", "0.35")),
        imgsz=int(os.getenv("FIRE_SMOKE_IMGSZ", "640")),
        fire_hold=float(os.getenv("FIRE_HOLD_SEC", "2.0")),
        smoke_hold=float(os.getenv("SMOKE_HOLD_SEC", "5.0")),
        ratio=float(os.getenv("FIRE_SMOKE_RATIO", "0.7")),
        cooldown=float(os.getenv("FIRE_SMOKE_COOLDOWN_SEC", "60")),
    )
    print(f"Fire/smoke detector loaded ({weights}) - classes: {sorted(set(detector.class_types.values()))}")
    return detector
