import os
import copy
import time
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import torch
import numpy as np
import uuid
import warnings
from tqdm import tqdm
from PIL import Image
from ultralytics import YOLO, RTDETR
from transformers import CLIPProcessor, CLIPModel

warnings.filterwarnings("ignore")

# HuggingFace (CLIP) cache: keep HF_HOME if it is already set (the Dockerfile sets /models/hf),
# otherwise use a folder next to the project instead of a hard-coded Windows drive.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / "cache" / "huggingface"))
os.makedirs(os.environ["HF_HOME"], exist_ok=True)


class PetroVisionUltimateEngine:
    @staticmethod
    def _resolve_weights_path(weights_path):
        path = Path(weights_path)
        candidates = [
            path,
            Path.cwd() / path,
            Path(__file__).resolve().parents[2] / path,
            Path(__file__).resolve().parents[2] / "app" / "models" / "weights" / path.name,
            Path(__file__).resolve().parents[2] / "app" / "models" / "weights" / path,
        ]

        for candidate in candidates:
            if candidate.exists():
                return str(candidate)

        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    def __init__(self, ppe_weights):
        resolved_weight_path = self._resolve_weights_path(ppe_weights)

        print("Booting LEVEL 5 Unified Engine (Dual-Core: Tracker + PPE)...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 7

        print("Loading Nano Person Tracker...")
        self.person_model, person_is_pt = self._load_detection_model(YOLO, "yolov8n.pt")
        # Same letterbox the PyTorch path uses for 16:9 frames (rect 384x640), so accuracy is identical
        self.person_imgsz = 640 if person_is_pt else (384, 640)

        print("Loading RT-DETR PPE Detector...")
        self.ppe_model, ppe_is_pt = self._load_detection_model(RTDETR, resolved_weight_path)

        # Optional per-model device, e.g. PETRO_PPE_DEVICE=intel:gpu (OpenVINO exports only)
        def _pick(env_name, is_pt):
            dev = os.getenv(env_name)
            if dev and dev.startswith("intel") and is_pt:
                print(f"  -> {env_name}={dev} ignored (model is running on PyTorch)")
                dev = None
            return dev or self.device
        self.person_device = _pick("PETRO_PERSON_DEVICE", person_is_pt)
        self.ppe_device = _pick("PETRO_PPE_DEVICE", ppe_is_pt)
        print(f"  -> devices: person={self.person_device}, ppe={self.ppe_device}")

        print("Loading CLIP Foundation Model...")
        clip_dtype = torch.float16 if self.use_half else torch.float32
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=clip_dtype).to(self.device)
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

        # Strict binary prompts to prevent false positives on normal indoor clothing
        self.prompts = [
            "a highly reflective safety vest with bright colors and reflective strips",
            "a casual plain shirt, t-shirt, jacket, or normal clothing without reflective safety lines"
        ]

        self.CLIP_GLOBAL_INTERVAL = 20
        self.vest_cache = {}
        self.vest_check_counts = {}
        self._live_frame_counter = 0

        self.ui_scale = 0.9
        self.ui_thick = 3
        self.track_history = {}
        self.smooth_factor = 0.60
        self.CONF_PERSON = 0.45
        _base = os.getenv("PETRO_CONF_PPE")  # sets both if given
        self.CONF_HELMET = float(os.getenv("PETRO_CONF_HELMET", _base or "0.45"))
        self.CONF_VEST = float(os.getenv("PETRO_CONF_VEST", _base or "0.30"))
        # Ignore "persons" that are far wider than tall (arm / sofa / torso edge); real standing workers are tall
        self.MAX_PERSON_ASPECT = float(os.getenv("PETRO_MAX_ASPECT", "2.0"))
        self.CLIP_STRICT_THRESH = 0.65

        # The two prompts never change -> encode the text side ONCE instead of on every call
        with torch.inference_mode():
            txt = self.clip_processor(text=self.prompts, return_tensors="pt", padding=True).to(self.device)
            tf = self._as_tensor(self.clip_model.get_text_features(**txt))
            self.clip_text_feats = tf / tf.norm(dim=-1, keepdim=True)
            self.clip_logit_scale = self.clip_model.logit_scale.exp()

            # Helmet verification (same idea as vest): reject hair / caps / faces that RT-DETR mistakes for a helmet
            self.helmet_prompts = [
                "a person wearing a hard hat or industrial safety helmet on their head",
                "a bare head with hair, a face, or a cap, with no safety helmet",
            ]
            htxt = self.clip_processor(text=self.helmet_prompts, return_tensors="pt", padding=True).to(self.device)
            hf = self._as_tensor(self.clip_model.get_text_features(**htxt))
            self.helmet_text_feats = hf / hf.norm(dim=-1, keepdim=True)

        self.HELMET_CLIP_THRESH = float(os.getenv("PETRO_HELMET_CLIP", "0.60"))
        self.helmet_cache = {}
        self.helmet_check_counts = {}
        self.vest_last = {}
        self.helmet_last = {}
        # PETRO_PPE_EVERY=N -> run RT-DETR every N frames and reuse its last detections in between
        self.PPE_EVERY = max(1, int(os.getenv("PETRO_PPE_EVERY", "1")))
        self._last_ppe = None
        self._last_violation_set = set()
        self._assign_conf = {}
        self._ppe_lock = threading.Lock()    # RT-DETR / CLIP are shared by the live stream and uploaded videos
        self._clip_lock = threading.Lock()
        self.last_frame_tracks = {}
        self.last_instant = {"pass_ids": [], "violation_details": [], "pending": []}
        # Structured copy of the alerts that fired in the last processed frame (for the backend client):
        # [{"track_id", "missing": ["Helmet", "Vest"], "box": (x1, y1, x2, y2), "confidence"}]
        self.last_new_alerts = []
        # CLIP "second opinion" on the head area when the detector found NO helmet (e.g. blue helmets it was never trained on).
        # Deliberately strict: bare heads / hair score ~0.01-0.10, so only a very clear helmet passes. 0 disables.
        self.HEAD_CLIP = float(os.getenv("PETRO_HEAD_CLIP", "0.80"))
        self.head_cache, self.head_counts, self.head_last = {}, {}, {}
        # A violation is only REPORTED (stats / snapshot to the backend) after it has lasted this many seconds
        self.ALERT_HOLD = float(os.getenv("PETRO_ALERT_HOLD", "3.0"))      # seconds the violation must be observed
        self.ALERT_RATIO = float(os.getenv("PETRO_ALERT_RATIO", "0.90"))   # share of frames in that window that must agree
        self.ALERT_MIN_SAMPLES = 6
        # people whose boxes overlap another person by more than this fraction are "occluded": no alert while that lasts
        self.OCCLUSION = float(os.getenv("PETRO_OCCLUSION", "0.35"))
        self.OCCLUSION_TOLERANCE = 0.20          # up to 20% of the confirmation window may be occluded
        # two "persons" that are really the same one (nested / near-identical boxes) are merged; 0 disables
        self.PERSON_DEDUP = float(os.getenv("PETRO_PERSON_DEDUP", "0.45"))
        # Once a violation is confirmed it stays "active" until the item has been present for RELEASE_SEC, and the same
        # person/spot is not alerted again for ALERT_COOLDOWN seconds (stops confirm/un-confirm flapping from spamming events)
        self.ALERT_COOLDOWN = float(os.getenv("PETRO_ALERT_COOLDOWN", "60"))
        self.RELEASE_SEC = float(os.getenv("PETRO_RELEASE_SEC", "2.0"))
        # a confirmed violator who briefly leaves the frame stays in the reported state this long (no 2 -> 0 -> 2 flapping)
        self.CLEAR_HOLD = float(os.getenv("PETRO_CLEAR_HOLD", "4.0"))
        self._latch, self._alert_spots = {}, []
        # The tracker gives a person a NEW id whenever it loses them (leaves the frame, occlusion, low FPS).
        # A new id that appears where a recently lost person was is mapped back to that person's stable id.
        self.ID_RELINK_SEC = float(os.getenv("PETRO_ID_RELINK_SEC", "10"))    # 0 disables
        self.ID_MEMORY_SEC = self.ID_RELINK_SEC + 2.0
        self._id_map, self._id_last, self._next_sid, self._last_seen = {}, {}, 1, {}
        self._viol_since = {}
        self._raw_log = {}
        # Detector confidence at/above which a helmet is accepted WITHOUT the CLIP double-check
        self.HELMET_TRUST = float(os.getenv("PETRO_HELMET_TRUST", "0.65"))
        # A confident "helmet" whose centre is very dark is almost always dark HAIR seen from above -> send it to CLIP instead
        self.HELMET_MIN_V = float(os.getenv("PETRO_HELMET_MIN_V", "85"))
        # CLIP is unreliable on tiny crops (< ~75px) but reliable on bigger ones. Trust the detector only for tiny helmets;
        # for bigger helmet crops CLIP always gets a say (this is what rejects hair at normal distance).
        self.CLIP_RELIABLE_PX = float(os.getenv("PETRO_CLIP_RELIABLE_PX", "75"))

        self._prof = {"person": 0.0, "ppe": 0.0, "clip": 0.0, "n": 0}
        self._profile = os.getenv("PETRO_PROFILE", "0") == "1"
        self._debug = os.getenv("PETRO_DEBUG", "0") == "1"
        # PETRO_PARALLEL=1 -> run person tracker and RT-DETR at the same time (two threads)
        self._pool = ThreadPoolExecutor(max_workers=1) if os.getenv("PETRO_PARALLEL", "0") == "1" else None
        self._warmup()

    def _warmup(self):
        """Pay the one-time first-inference cost at startup instead of on the first live frame."""
        try:
            dummy = np.zeros((360, 640, 3), dtype=np.uint8)
            for _ in range(2):
                self.person_model.track(dummy, persist=True, tracker="bytetrack.yaml", classes=[0],
                                        conf=self.CONF_PERSON, imgsz=self.person_imgsz,
                                        device=self.person_device, verbose=False)
                self.ppe_model.predict(dummy, conf=0.45, imgsz=480, device=self.ppe_device, verbose=False)
            crop = np.full((120, 120, 3), 128, dtype=np.uint8)
            self._verify_vests_batch([crop])
        except Exception as e:
            print(f"Warmup skipped: {e}")

    def _load_detection_model(self, model_class, weights_path):
        """Returns (model, is_pytorch). On CPU prefers an OpenVINO export (same weights, much faster)."""
        base, _ = os.path.splitext(str(weights_path))
        if self.device == "cpu":
            ov_dir = base + "_openvino_model"
            if os.path.isdir(ov_dir):
                try:
                    model = model_class(ov_dir)
                    print(f"  -> using OpenVINO export: {ov_dir}")
                    return model, False
                except Exception as e:
                    print(f"  -> OpenVINO load failed ({e}); falling back to PyTorch")
        else:
            engine = base + ".engine"
            if os.path.exists(engine):
                return model_class(engine), False
        model = model_class(str(weights_path))
        model.to(self.device)
        return model, True

    @staticmethod
    def _as_tensor(x):
        return x if isinstance(x, torch.Tensor) else x.pooler_output

    def _helmet_bright_enough(self, frame, box, track_id=None):
        """Median brightness (HSV V = max(B,G,R)) of the helmet box centre. Hair ~20-70, yellow/orange/white helmets 130+."""
        if self.HELMET_MIN_V <= 0:
            return True
        x1, y1, x2, y2 = map(int, box)
        w, h = x2 - x1, y2 - y1
        c = frame[max(0, y1 + int(0.2 * h)):max(0, y1 + int(0.8 * h)), max(0, x1 + int(0.25 * w)):max(0, x1 + int(0.75 * w))]
        if c.size == 0:
            return True
        v = float(np.median(c.max(axis=2)))
        if self._debug and v < self.HELMET_MIN_V:
            print(f"[DBG] id={track_id} helmet box rejected as dark (median V={v:.0f} < {self.HELMET_MIN_V:.0f}) -> CLIP decides")
        return v >= self.HELMET_MIN_V

    def _dedupe_persons(self, boxes, ids, confs):
        """Drops phantom duplicates of the same person (e.g. a second, bigger box around the same body).
        Keeps the OLDER track (stable id), then the more confident one."""
        n = len(ids)
        if n < 2 or self.PERSON_DEDUP <= 0:
            return boxes, ids
        hist = getattr(self, "state_history", {})
        order = sorted(range(n), key=lambda i: (len(hist.get(self._id_map.get(ids[i], ids[i]), {}).get("helmet", [])), float(confs[i]) if len(confs) > i else 0.0),
                       reverse=True)
        kept = []
        for i in order:
            bi = boxes[i]
            ai = max(1.0, (bi[2] - bi[0]) * (bi[3] - bi[1]))
            dup = False
            for j in kept:
                bj = boxes[j]
                aj = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
                iw, ih = min(bi[2], bj[2]) - max(bi[0], bj[0]), min(bi[3], bj[3]) - max(bi[1], bj[1])
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                iou = inter / (ai + aj - inter)
                if iou >= self.PERSON_DEDUP or (inter / min(ai, aj) >= 0.85 and min(ai, aj) / max(ai, aj) >= 0.35):
                    dup = True
                    break
            if not dup:
                kept.append(i)
        if len(kept) == n:
            return boxes, ids
        kept.sort()
        return boxes[kept], [ids[i] for i in kept]

    def _stabilize_ids(self, boxes, raw_ids, now):
        """Raw tracker ids -> stable worker ids (see ID_RELINK_SEC)."""
        if self.ID_RELINK_SEC <= 0:
            return raw_ids
        out = [self._id_map.get(rid) for rid in raw_ids]
        taken = {sid for sid in out if sid is not None}
        for k, rid in enumerate(raw_ids):
            if out[k] is not None:
                continue
            b = boxes[k]
            bw, bh = b[2] - b[0], b[3] - b[1]
            bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            best, best_score = None, 0.25
            for sid, (lb, lt) in self._id_last.items():
                if sid in taken or now - lt > self.ID_RELINK_SEC:
                    continue
                dist = ((bcx - (lb[0] + lb[2]) / 2) ** 2 + (bcy - (lb[1] + lb[3]) / 2) ** 2) ** 0.5
                near = dist <= 0.35 * max(bw, bh, lb[2] - lb[0], lb[3] - lb[1])
                score = self._iou(b, lb) + (0.3 if near else 0.0)
                if score >= best_score:
                    best, best_score = sid, score
            if best is None:
                best = self._next_sid
                self._next_sid += 1
            self._id_map[rid] = best
            out[k] = best
            taken.add(best)
        for k, sid in enumerate(out):
            self._id_last[sid] = (tuple(float(v) for v in boxes[k]), now)
            self._last_seen[sid] = now
        for sid in [x for x, (_, t) in self._id_last.items() if now - t > self.ID_MEMORY_SEC]:
            del self._id_last[sid]
        live = set(self._id_last)
        for rid in [r for r, x in self._id_map.items() if x not in live]:
            del self._id_map[rid]
        return out

    @staticmethod
    def _iou(a, b):
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        inter = iw * ih
        return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

    def _alert_due(self, tid, lat, box, active, now):
        """True only for a genuinely NEW alert: not the same person within the cooldown, and not the same spot
        re-appearing under a different track id."""
        items = frozenset(active)
        prev = lat["alerted"]
        items_all = items
        if prev is not None and now - prev[0] < self.ALERT_COOLDOWN:
            if items <= prev[1]:
                return False
            items_all = items | prev[1]
        for t0, b0, it0 in self._alert_spots:
            if now - t0 < self.ALERT_COOLDOWN and items <= it0 and self._iou(box, b0) >= 0.30:
                lat["alerted"] = (now, items_all)
                return False
        lat["alerted"] = (now, items_all)
        self._alert_spots.append((now, tuple(box), items_all))
        return True

    def _confirmed_missing(self, tid, now, h_missing, v_missing):
        """Items that are missing in (almost) EVERY frame of the last ALERT_HOLD seconds, with no occlusion in that window."""
        log = self._raw_log.get(tid)
        if not log or now - log[0][0] < self.ALERT_HOLD:
            return []
        window = [e for e in log if now - e[0] <= self.ALERT_HOLD]
        if len(window) < self.ALERT_MIN_SAMPLES or sum(1 for e in window if e[3]) / len(window) > self.OCCLUSION_TOLERANCE:
            return []
        n = len(window)
        out = []
        if h_missing and sum(1 for e in window if not e[1]) / n >= self.ALERT_RATIO:
            out.append("Helmet")
        if v_missing and sum(1 for e in window if not e[2]) / n >= self.ALERT_RATIO:
            out.append("Vest")
        return out

    def _violation_confidence(self, tid, now, items):
        """Share of frames in the last ALERT_HOLD seconds in which every reported item was really missing
        (0..1). It is the confirmation strength sent to the backend as the alert confidence."""
        log = self._raw_log.get(tid)
        window = [e for e in log if now - e[0] <= self.ALERT_HOLD] if log else []
        if not window:
            return round(self.ALERT_RATIO, 3)
        ratios = []
        if "Helmet" in items:
            ratios.append(sum(1 for e in window if not e[1]) / len(window))
        if "Vest" in items:
            ratios.append(sum(1 for e in window if not e[2]) / len(window))
        return round(min(ratios), 3) if ratios else round(self.ALERT_RATIO, 3)

    def _pending_reason(self, tid, now, h_missing, v_missing):
        """Why a violation that is visible on screen has NOT been reported to the backend (yet)."""
        log = self._raw_log.get(tid)
        if not log:
            return "no history yet"
        age = now - log[0][0]
        if age < self.ALERT_HOLD:
            return f"observing {age:.1f}/{self.ALERT_HOLD:.0f}s"
        window = [e for e in log if now - e[0] <= self.ALERT_HOLD]
        if len(window) < self.ALERT_MIN_SAMPLES:
            return "too few frames in the window"
        occ = sum(1 for e in window if e[3]) / len(window)
        if occ > self.OCCLUSION_TOLERANCE:
            return f"occluded by another person ({occ:.0%} of the window)"
        n = len(window)
        ratios = []
        if h_missing: ratios.append(sum(1 for e in window if not e[1]) / n)
        if v_missing: ratios.append(sum(1 for e in window if not e[2]) / n)
        return f"detection unstable ({min(ratios):.0%} of frames agree, need {self.ALERT_RATIO:.0%})" if ratios else "unstable"

    @staticmethod
    def _needs_check(cache, counts, last, tid, now):
        """Time-based re-verification: confirmed 'wearing' is re-checked every 3s, 'not wearing' every 0.5s,
        so one bad CLIP read (motion blur, odd angle) is corrected quickly even at low FPS."""
        cached = cache.get(tid)
        if cached is None or counts.get(tid, 0) < 2:
            return True
        return (now - last.get(tid, 0.0)) >= (3.0 if cached else 0.5)

    def _ppe_predict(self, frame):
        with self._ppe_lock:
            return self.ppe_model.predict(
                frame, conf=min(self.CONF_HELMET, self.CONF_VEST),
                imgsz=480, device=self.ppe_device, verbose=False
            )

    def _new_session(self):
        """Independent per-stream state (own person tracker, caches, histories) that SHARES the heavy models.
        Without this, an uploaded video and the live camera fed the same ByteTrack instance -> IDs fragmented."""
        s = copy.copy(self)
        s.state_history, s.last_reported_state = {}, {"pass": [], "violations": []}
        s.track_history = {}
        s.vest_cache, s.vest_check_counts, s.vest_last = {}, {}, {}
        s.helmet_cache, s.helmet_check_counts, s.helmet_last = {}, {}, {}
        s.head_cache, s.head_counts, s.head_last = {}, {}, {}
        s._viol_since, s._raw_log = {}, {}
        s._latch, s._alert_spots = {}, []
        s._id_map, s._id_last, s._next_sid, s._last_seen = {}, {}, 1, {}
        s._last_ppe, s._last_violation_set, s._assign_conf = None, set(), {}
        s._live_frame_counter = 0
        s._prof = {"person": 0.0, "ppe": 0.0, "clip": 0.0, "n": 0}
        s.last_frame_tracks = {}
        s.last_instant = {"pass_ids": [], "violation_details": [], "pending": []}
        s.person_model, _ = self._load_detection_model(YOLO, "yolov8n.pt")
        return s

    def _verify_vests_batch(self, crops):
        return self._verify_crops(crops, self.clip_text_feats, self.CLIP_STRICT_THRESH, "vest")

    def _verify_helmets_batch(self, crops):
        return self._verify_crops(crops, self.helmet_text_feats, self.HELMET_CLIP_THRESH, "helmet")

    def _verify_crops(self, crops, text_feats, thresh, tag):
        results = [False] * len(crops)
        valid_idx, valid_imgs = [], []
        for i, crop in enumerate(crops):
            if crop is not None and crop.size != 0 and crop.shape[0] >= 15 and crop.shape[1] >= 15:
                valid_idx.append(i)
                valid_imgs.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

        if not valid_imgs:
            return results

        # Same image preprocessing as before (identical pixel_values), but no tokenizer / text tower per call
        pixel_values = self.clip_processor.image_processor(images=valid_imgs, return_tensors="pt")["pixel_values"].to(self.device)
        if self.use_half:
            pixel_values = pixel_values.to(torch.float16)

        with self._clip_lock, torch.inference_mode():
            img_f = self._as_tensor(self.clip_model.get_image_features(pixel_values=pixel_values))
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            probs = (self.clip_logit_scale * img_f @ text_feats.T).softmax(dim=1).float().cpu().numpy()

        for local_i, global_i in enumerate(valid_idx):
            p = float(probs[local_i][0])
            if self._debug:
                ch, cw = crops[global_i].shape[:2]
                print(f"[CLIP {tag}] prob={p:.2f} (thr {thresh:.2f}) crop={cw}x{ch}px")
            results[global_i] = p >= thresh
        return results

    def _get_worker_zones(self, p_box):
        x1, y1, x2, y2 = map(int, p_box)
        h, w = max(1, y2 - y1), max(1, x2 - x1)
        return {
            'head_top': y1 - (h * 0.12),
            'head_bottom': y1 + (h * 0.38),
            'torso_top': y1 + (h * 0.18),
            'torso_bottom': y1 + (h * 0.88),
            'x_min': x1 - (w * 0.10),
            'x_max': x2 + (w * 0.10),
            'w': w,
            'h': h
        }

    def _match_ppe_exclusively(self, person_boxes, track_ids, ppe_boxes_list, ppe_classes_list, ppe_confs_list):
        """
        Match PPE items to workers using 1-to-1 exclusive assignment (smallest person box first)
        and relative scale validation so tiny PPE on a held phone screen is never assigned to the real user.
        """
        assignments = {tid: (None, None) for tid in track_ids}
        self._assign_conf = {}
        if len(person_boxes) == 0 or len(ppe_boxes_list) == 0:
            return assignments

        # Sort workers from smallest area to largest area (phone screen person gets matched before background user)
        worker_indices = list(range(len(person_boxes)))
        worker_indices.sort(key=lambda idx: (person_boxes[idx][2] - person_boxes[idx][0]) * (person_boxes[idx][3] - person_boxes[idx][1]))

        used_ppe = set()

        for idx in worker_indices:
            p_box = person_boxes[idx]
            tid = track_ids[idx]
            zones = self._get_worker_zones(p_box)
            pw, ph = zones['w'], zones['h']

            best_h_box, best_h_conf, best_h_idx = None, 0.0, -1
            best_v_box, best_v_conf, best_v_idx = None, 0.0, -1

            for ppe_i, (ppe_box, ppe_cls, conf) in enumerate(zip(ppe_boxes_list, ppe_classes_list, ppe_confs_list)):
                if ppe_i in used_ppe:
                    continue

                class_name = self.ppe_model.names[int(ppe_cls)]
                px1, py1, px2, py2 = map(int, ppe_box)
                ppe_w, ppe_h = max(1, px2 - px1), max(1, py2 - py1)
                cy, cx = (py1 + py2) / 2.0, (px1 + px2) / 2.0

                if not (zones['x_min'] <= cx <= zones['x_max']):
                    continue

                # Helmet check with relative scale filter (must be at least 14% of person width)
                if class_name == 'helmet' and conf >= self.CONF_HELMET:
                    if zones['head_top'] <= cy <= zones['head_bottom']:
                        if (0.14 * pw) <= ppe_w <= (0.90 * pw) and ppe_h <= (0.55 * ph):
                            if conf > best_h_conf:
                                best_h_conf = float(conf)
                                best_h_box = ppe_box
                                best_h_idx = ppe_i

                # Vest check with relative scale filter (must be at least 26% of person width and 16% of height)
                elif class_name == 'hi_vis' and conf >= self.CONF_VEST:
                    if zones['torso_top'] <= cy <= zones['torso_bottom']:
                        if (0.26 * pw) <= ppe_w <= (1.05 * pw) and (0.16 * ph) <= ppe_h <= (0.85 * ph):
                            if conf > best_v_conf:
                                best_v_conf = float(conf)
                                best_v_box = ppe_box
                                best_v_idx = ppe_i

            if best_h_idx != -1:
                used_ppe.add(best_h_idx)
            if best_v_idx != -1:
                used_ppe.add(best_v_idx)

            assignments[tid] = (best_h_box, best_v_box)
            self._assign_conf[tid] = (best_h_conf, best_v_conf)

        return assignments

    def _draw_hud(self, img, text_canvas, pass_ids, violation_ids):
        hud_w, hud_h = 800, 140
        x, y = 20, 20

        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + hud_w, y + hud_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
        cv2.rectangle(img, (x, y), (x + hud_w, y + hud_h), (255, 255, 255), 1)

        pass_count = len(pass_ids)
        violation_count = len(violation_ids)
        total = pass_count + violation_count

        pass_str = f"[{', '.join(pass_ids)}]" if pass_ids else "None"
        viol_str = f"{', '.join(violation_ids)}" if violation_ids else "None"

        cv2.putText(text_canvas, "LIVE SYSTEM STATS", (x + 15, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"Total Workers: {total}", (x + 15, y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(text_canvas, f"PASS ({pass_count}): IDs {pass_str}", (x + 15, y + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"VIOLATION ({violation_count}): {viol_str}", (x + 15, y + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)

    def _draw_premium_ui(self, img, text_canvas, p_box, track_id, has_helmet, has_vest, helmet_box, vest_box):
        x1, y1, x2, y2 = map(int, p_box)

        if has_helmet and has_vest:
            status_color, text_color = (0, 255, 0), (255, 255, 255)
            label = f"ID:{track_id} | PASS"
        else:
            status_color, text_color = (0, 0, 255), (255, 255, 255)
            missing = []
            if not has_helmet: missing.append("Helmet")
            if not has_vest: missing.append("Vest")
            label = f"ID:{track_id} | VIOLATION (No {' & '.join(missing)})"

        overlay = img.copy()

        if has_helmet and helmet_box is not None:
            hx1, hy1, hx2, hy2 = map(int, helmet_box)
            cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (0, 255, 255), 3)

        if has_vest and vest_box is not None:
            vx1, vy1, vx2, vy2 = map(int, vest_box)
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), (0, 140, 255), 3)

        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        banner_y1, banner_y2, text_y = y1 - h - 12, y1, y1 - 6

        if banner_y1 < 0:
            banner_y1, banner_y2, text_y = y2 + 5, y2 + h + 15, y2 + h + 10

        cv2.rectangle(overlay, (x1, banner_y1), (x1 + w + 10, banner_y2), status_color, -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), status_color, 2)
        cv2.putText(text_canvas, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)

    def process_video(self, input_path, output_path, progress_cb=None, snapshot_dir=None,
                      snapshot_prefix="video", snapshot_url_prefix="/temp_videos/snapshots", should_cancel=None):
        """Runs the SAME pipeline as the live stream (process_frame) on an uploaded file, in its own session.
        Video time (frame/fps) drives the alert rules, so the result does not depend on processing speed."""
        t_start = time.perf_counter()
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        if fps <= 1 or fps > 240:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        max_w = int(os.getenv("PETRO_VIDEO_MAX_WIDTH", "1280"))      # 4K -> 1280 wide (same scale the thresholds were tuned on); 0 = keep original
        scale = max_w / src_w if (max_w > 0 and src_w > max_w) else 1.0
        out_w, out_h = int(src_w * scale) // 2 * 2, int(src_h * scale) // 2 * 2

        out = None
        for codec in ("avc1", "H264", "mp4v"):
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*codec), fps, (out_w, out_h))
            if out.isOpened():
                break
            out.release(); out = None
        if out is None:
            cap.release()
            raise RuntimeError("No usable video encoder (avc1/H264/mp4v) in this OpenCV build")

        session = self._new_session()
        tracks, frame_idx = {}, 0
        try:
            while True:
                ret, raw = cap.read()
                if not ret:
                    break
                if scale != 1.0:
                    raw = cv2.resize(raw, (out_w, out_h), interpolation=cv2.INTER_AREA)
                t_video = frame_idx / fps
                processed, _ = session.process_frame(raw, now=t_video)
                out.write(processed)

                for tid, confirmed in session.last_frame_tracks.items():
                    tr = tracks.setdefault(tid, {"frames": 0, "first": t_video, "missing": {}, "confirmed_at": None, "snapshot": None})
                    tr["frames"] += 1
                    for item in confirmed:
                        tr["missing"][item] = tr["missing"].get(item, 0) + 1
                    if confirmed and tr["confirmed_at"] is None:
                        tr["confirmed_at"] = t_video
                        if snapshot_dir:
                            fname = f"{snapshot_prefix}_id{tid}_{int(t_video * 1000)}.jpg"
                            cv2.imwrite(os.path.join(snapshot_dir, fname), processed, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                            tr["snapshot"] = f"{snapshot_url_prefix}/{fname}"

                frame_idx += 1
                if progress_cb and frame_idx % 10 == 0:
                    progress_cb(frame_idx, total_frames)
                if should_cancel and should_cancel():
                    break
        finally:
            cap.release()
            out.release()

        min_frames = max(5, int(fps * float(os.getenv("PETRO_VIDEO_MIN_TRACK_SEC", "1.0"))))
        pass_ids, violations, ignored = [], [], 0
        for tid, tr in sorted(tracks.items()):
            if tr["frames"] < min_frames:
                ignored += 1
                continue
            if tr["missing"]:
                violations.append({
                    "id": tid,
                    "missing": [m for m in ("Helmet", "Vest") if m in tr["missing"]],
                    "first_seen_sec": round(tr["first"], 2),
                    "confirmed_at_sec": round(tr["confirmed_at"], 2),
                    "snapshot_url": tr["snapshot"],
                })
            else:
                pass_ids.append(tid)

        return {
            "video": {
                "width": out_w, "height": out_h, "source_width": src_w, "source_height": src_h,
                "fps": round(fps, 2), "frames_processed": frame_idx,
                "duration_sec": round(frame_idx / fps, 2),
                "processing_seconds": round(time.perf_counter() - t_start, 1),
            },
            "statistics": {
                "total_workers": len(pass_ids) + len(violations),
                "pass_count": len(pass_ids),
                "violation_count": len(violations),
                "pass_ids": pass_ids,
                "violations_details": violations,
                "ignored_tracks": ignored,     # people seen for less than PETRO_VIDEO_MIN_TRACK_SEC
            },
        }

    def process_frame(self, frame, now=None):
        if not hasattr(self, 'state_history'):
            self.state_history = {}
        if not hasattr(self, 'last_reported_state'):
            self.last_reported_state = {"pass": [], "violations": []}

        t_a = time.perf_counter()
        if now is None:
            now = time.monotonic()
        frame_idx = self._live_frame_counter
        self._live_frame_counter += 1
        run_ppe = (frame_idx % self.PPE_EVERY == 0) or self._last_ppe is None
        text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

        ppe_future = None
        if run_ppe and self._pool is not None:
            ppe_future = self._pool.submit(self._ppe_predict, frame)

        person_res = self.person_model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            classes=[0], conf=self.CONF_PERSON, imgsz=self.person_imgsz, device=self.person_device, verbose=False
        )[0]

        t_b = time.perf_counter()
        person_boxes, track_ids, person_confs = [], [], []
        if person_res.boxes is not None and person_res.boxes.id is not None:
            person_boxes = person_res.boxes.xyxy.cpu().numpy()
            track_ids = person_res.boxes.id.int().cpu().tolist()
            person_confs = person_res.boxes.conf.cpu().numpy()

        if len(track_ids):
            keep = [i for i, b in enumerate(person_boxes)
                    if (b[2] - b[0]) <= self.MAX_PERSON_ASPECT * max(1.0, (b[3] - b[1]))]
            if len(keep) != len(track_ids):
                person_boxes = person_boxes[keep]
                person_confs = person_confs[keep]
                track_ids = [track_ids[i] for i in keep]
            if self._debug and len(track_ids) > 1:
                before = len(track_ids)
                person_boxes, track_ids = self._dedupe_persons(person_boxes, track_ids, person_confs)
                if len(track_ids) != before:
                    print(f"[DBG] merged {before - len(track_ids)} duplicate person box(es)")
            else:
                person_boxes, track_ids = self._dedupe_persons(person_boxes, track_ids, person_confs)

        track_ids = self._stabilize_ids(person_boxes, list(track_ids), now) if len(track_ids) else (
            self._stabilize_ids([], [], now) or [])
        active_ids = set(track_ids)
        for tid in list(self.state_history.keys()):
            if tid not in active_ids and (self.ID_RELINK_SEC <= 0 or now - self._last_seen.get(tid, -1e9) > self.ID_MEMORY_SEC):
                self._last_seen.pop(tid, None)
                del self.state_history[tid]
                self.vest_cache.pop(tid, None)
                self.vest_check_counts.pop(tid, None)
                self.helmet_cache.pop(tid, None)
                self.helmet_check_counts.pop(tid, None)
                self.vest_last.pop(tid, None)
                self.helmet_last.pop(tid, None)
                self.head_cache.pop(tid, None)
                self.head_counts.pop(tid, None)
                self.head_last.pop(tid, None)
                self._viol_since.pop(tid, None)
                self._raw_log.pop(tid, None)

        if run_ppe:
            if ppe_future is not None:
                ppe_res = ppe_future.result()[0]
            else:
                ppe_res = self._ppe_predict(frame)[0]
            t_c = time.perf_counter()
            ppe_boxes_list, ppe_classes_list, ppe_confs_list = [], [], []
            if ppe_res.boxes is not None:
                ppe_boxes_list = ppe_res.boxes.xyxy.cpu().numpy()
                ppe_classes_list = ppe_res.boxes.cls.cpu().numpy()
                ppe_confs_list = ppe_res.boxes.conf.cpu().numpy()
            self._last_ppe = (ppe_boxes_list, ppe_classes_list, ppe_confs_list)
        else:
            t_c = time.perf_counter()
            ppe_boxes_list, ppe_classes_list, ppe_confs_list = self._last_ppe

        if self._debug and run_ppe:
            dets = ", ".join(
                f"{self.ppe_model.names[int(c)]}:{cf:.2f}@{int(bx[0])},{int(bx[1])},{int(bx[2])},{int(bx[3])}"
                for c, cf, bx in zip(ppe_classes_list, ppe_confs_list, ppe_boxes_list))
            print(f"[DBG] persons={len(person_boxes)} ppe_dets=[{dets}]")

        persons_meta = []
        run_clip_now = (frame_idx % self.CLIP_GLOBAL_INTERVAL == 0)
        vest_crops_to_check, meta_needing_check = [], []
        helmet_crops, helmet_meta = [], []
        head_crops, head_meta = [], []

        # Exclusive 1-to-1 PPE assignment with relative size filtering
        ppe_assignments = self._match_ppe_exclusively(
            person_boxes, track_ids, ppe_boxes_list, ppe_classes_list, ppe_confs_list
        )

        for p_box, track_id in zip(person_boxes, track_ids):
            x1, y1, x2, y2 = map(int, p_box)
            if track_id in self.track_history:
                px1, py1, px2, py2 = self.track_history[track_id]
                x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))
            self.track_history[track_id] = (x1, y1, x2, y2)

            worker_helmet_box, candidate_vest_box = ppe_assignments.get(track_id, (None, None))
            has_helmet = worker_helmet_box is not None
            if self._debug:
                hc = self._assign_conf.get(track_id, (0.0, 0.0))
                hsz = f"{int(worker_helmet_box[2]-worker_helmet_box[0])}x{int(worker_helmet_box[3]-worker_helmet_box[1])}" if has_helmet else "-"
                print(f"[DBG] id={track_id} person={x2-x1}x{y2-y1}px@{x1},{y1} helmet_cand={has_helmet}(conf={hc[0]:.2f},size={hsz}) vest_cand={candidate_vest_box is not None}(conf={hc[1]:.2f})")

            meta = {
                "track_id": track_id, "box": (x1, y1, x2, y2),
                "has_helmet": has_helmet, "helmet_box": worker_helmet_box,
                "vest_box": candidate_vest_box, "has_vest": False,
            }
            persons_meta.append(meta)

            trusted_helmet = False
            if (worker_helmet_box is not None and self._assign_conf.get(track_id, (0.0, 0.0))[0] >= self.HELMET_TRUST
                    and self._helmet_bright_enough(frame, worker_helmet_box, track_id)):
                _hw = worker_helmet_box[2] - worker_helmet_box[0]
                _hh = worker_helmet_box[3] - worker_helmet_box[1]
                trusted_helmet = min(_hw, _hh) * 1.3 < self.CLIP_RELIABLE_PX  # 1.3 ~ crop with padding
            if trusted_helmet:
                pass  # confident detection AND tiny crop -> accept (CLIP wrongly rejects small/blurry real helmets)
            elif worker_helmet_box is not None:
                cached = self.helmet_cache.get(track_id)
                if self._needs_check(self.helmet_cache, self.helmet_check_counts, self.helmet_last, track_id, now):
                    hx1, hy1, hx2, hy2 = map(int, worker_helmet_box)
                    padx, pady = int((hx2 - hx1) * 0.15), int((hy2 - hy1) * 0.15)
                    helmet_crops.append(frame[max(0, hy1 - pady):max(0, hy2 + pady), max(0, hx1 - padx):max(0, hx2 + padx)])
                    helmet_meta.append(meta)
                else:
                    meta["has_helmet"] = bool(cached)
                    if not cached:
                        meta["helmet_box"] = None
            elif self.HEAD_CLIP > 0:
                # detector saw no helmet on this worker -> ask CLIP about the head area
                pw, ph = x2 - x1, y2 - y1
                head_box = (x1 + int(0.10 * pw), y1, x2 - int(0.10 * pw), y1 + int(0.30 * ph))
                if self._needs_check(self.head_cache, self.head_counts, self.head_last, track_id, now):
                    hx1, hy1, hx2, hy2 = (max(0, v) for v in head_box)
                    head_crops.append(frame[hy1:hy2, hx1:hx2])
                    head_meta.append((meta, head_box))
                elif self.head_cache.get(track_id):
                    meta["has_helmet"] = True
                    meta["helmet_box"] = head_box

            if candidate_vest_box is not None:
                if self._needs_check(self.vest_cache, self.vest_check_counts, self.vest_last, track_id, now):
                    vx1, vy1, vx2, vy2 = map(int, candidate_vest_box)
                    crop = frame[max(0, vy1):max(0, vy2), max(0, vx1):max(0, vx2)]
                    vest_crops_to_check.append(crop)
                    meta_needing_check.append(meta)
                else:
                    meta["has_vest"] = self.vest_cache.get(track_id, False)

        t_d = time.perf_counter()
        if vest_crops_to_check:
            batch_results = self._verify_vests_batch(vest_crops_to_check)
            for meta, result in zip(meta_needing_check, batch_results):
                tid = meta["track_id"]
                meta["has_vest"] = result
                self.vest_cache[tid] = result
                self.vest_check_counts[tid] = self.vest_check_counts.get(tid, 0) + 1
                self.vest_last[tid] = now
        if helmet_crops:
            for meta, result in zip(helmet_meta, self._verify_helmets_batch(helmet_crops)):
                tid = meta["track_id"]
                meta["has_helmet"] = result
                if not result:
                    meta["helmet_box"] = None
                self.helmet_cache[tid] = result
                self.helmet_check_counts[tid] = self.helmet_check_counts.get(tid, 0) + 1
                self.helmet_last[tid] = now
        if head_crops:
            for (meta, head_box), ok in zip(head_meta, self._verify_crops(head_crops, self.helmet_text_feats, self.HEAD_CLIP, "head")):
                tid = meta["track_id"]
                self.head_cache[tid] = ok
                self.head_counts[tid] = self.head_counts.get(tid, 0) + 1
                self.head_last[tid] = now
                if ok:
                    meta["has_helmet"] = True
                    meta["helmet_box"] = head_box
        t_e = time.perf_counter()

        if self._profile:
            P = self._prof
            P["person"] += t_b - t_a; P["ppe"] += t_c - t_b; P["clip"] += t_e - t_d; P["n"] += 1
            if P["n"] == 60:
                n = P["n"]
                print(f"[PROFILE ms/frame] person={P['person']/n*1000:.0f}  ppe={P['ppe']/n*1000:.0f}  clip={P['clip']/n*1000:.0f}")
                P.update(person=0.0, ppe=0.0, clip=0.0, n=0)

        occluded = set()
        if self.OCCLUSION > 0 and len(persons_meta) > 1:
            for i in range(len(persons_meta)):
                ax1, ay1, ax2, ay2 = persons_meta[i]["box"]
                for j in range(i + 1, len(persons_meta)):
                    bx1, by1, bx2, by2 = persons_meta[j]["box"]
                    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
                    if iw > 0 and ih > 0:
                        small = max(1, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
                        if iw * ih / small > self.OCCLUSION:
                            occluded.add(persons_meta[i]["track_id"])
                            occluded.add(persons_meta[j]["track_id"])

        current_pass_ids, current_violation_ids = [], []
        violation_items = []
        report_pass_ids = []
        alert_fired = False
        new_alerts = []
        frame_tracks = {}
        pending = []

        for meta in persons_meta:
            track_id = meta["track_id"]
            raw_helmet, raw_vest = meta["has_helmet"], meta["has_vest"]

            if track_id not in self.state_history:
                self.state_history[track_id] = {'helmet': [], 'vest': []}

            self.state_history[track_id]['helmet'].append(raw_helmet)
            self.state_history[track_id]['vest'].append(raw_vest)

            if len(self.state_history[track_id]['helmet']) > 12:
                self.state_history[track_id]['helmet'].pop(0)
                self.state_history[track_id]['vest'].pop(0)

            history_length = len(self.state_history[track_id]['helmet'])
            required_frames = max(1, int(history_length * 0.65))

            smooth_helmet = sum(self.state_history[track_id]['helmet']) >= required_frames
            smooth_vest = sum(self.state_history[track_id]['vest']) >= required_frames

            meta["has_helmet"], meta["has_vest"] = smooth_helmet, smooth_vest

            log = self._raw_log.setdefault(track_id, deque())
            log.append((now, raw_helmet, raw_vest, track_id in occluded))
            while log and now - log[0][0] > self.ALERT_HOLD * 1.5 + 1.0:
                log.popleft()

            lat = self._latch.setdefault(track_id, {"items": set(), "ok": {}, "alerted": None, "seen": now})
            lat["seen"] = now

            # Grace period for new tracks: suppress false violation alerts during the first 3 frames of entry
            # (not for a track that is already inside a confirmed violation)
            if not (smooth_helmet and smooth_vest) and history_length < 4 and not lat["items"]:
                continue

            instant_missing = [n for n, ok in (("Helmet", smooth_helmet), ("Vest", smooth_vest)) if not ok]
            confirmed = self._confirmed_missing(track_id, now, not smooth_helmet, not smooth_vest) if instant_missing else []
            lat["items"].update(confirmed)
            for name, ok in (("Helmet", smooth_helmet), ("Vest", smooth_vest)):
                if ok:
                    if now - lat["ok"].setdefault(name, now) >= self.RELEASE_SEC:
                        lat["items"].discard(name)
                else:
                    lat["ok"].pop(name, None)
            active = [n for n in ("Helmet", "Vest") if n in lat["items"]]
            frame_tracks[track_id] = list(active)

            if not instant_missing:
                current_pass_ids.append(str(track_id))          # instant (video HUD)
            else:
                v_txt = f"ID:{track_id} (No {' & '.join(instant_missing)})"
                current_violation_ids.append(v_txt)             # instant (video HUD)
                if not active:
                    pending.append({"id": track_id, "text": v_txt,
                                    "reason": self._pending_reason(track_id, now, not smooth_helmet, not smooth_vest)})

            if active:                                          # what the backend gets
                violation_items.append((track_id, f"ID:{track_id} (No {' & '.join(active)})"))
                if self._alert_due(track_id, lat, meta["box"], active, now):
                    alert_fired = True
                    new_alerts.append({
                        "track_id": int(track_id),
                        "missing": list(active),
                        "box": tuple(int(v) for v in meta["box"]),
                        "confidence": self._violation_confidence(track_id, now, active),
                    })
            elif not instant_missing:
                report_pass_ids.append(str(track_id))

            self._draw_premium_ui(frame, text_canvas, meta["box"], track_id, smooth_helmet, smooth_vest, meta["helmet_box"], meta["vest_box"])

        self._draw_hud(frame, text_canvas, current_pass_ids, current_violation_ids)
        mask = text_canvas != 0
        frame[mask] = text_canvas[mask]

        # The HUD / boxes in the video stay instant; the stats + snapshot sent to the backend only include
        # violations that have lasted ALERT_HOLD seconds (filters one-off misreads)
        self.last_frame_tracks = frame_tracks
        self.last_new_alerts = new_alerts
        self.last_instant = {"pass_ids": list(current_pass_ids), "violation_details": list(current_violation_ids), "pending": pending}
        seen_now = {t for t, _ in violation_items}
        for _tid, _lat in self._latch.items():
            if _tid not in active_ids and _tid not in seen_now and _lat["items"] and now - _lat["seen"] <= self.CLEAR_HOLD:
                violation_items.append((_tid, f"ID:{_tid} (No {' & '.join(n for n in ('Helmet', 'Vest') if n in _lat['items'])})"))
        confirmed_violation_ids = [txt for _tid, txt in sorted(violation_items, key=lambda x: x[0])]

        for _t in [t for t, l in self._latch.items() if now - l["seen"] > self.ALERT_COOLDOWN]:
            del self._latch[_t]
        self._alert_spots = [x for x in self._alert_spots if now - x[0] <= self.ALERT_COOLDOWN]

        current_state_signature = {
            "pass": sorted(report_pass_ids),
            "violations": sorted(confirmed_violation_ids)
        }

        if current_state_signature == self.last_reported_state and not alert_fired:
            stats_to_send = {}
        else:
            stats_to_send = {
                "total_workers_in_frame": len(report_pass_ids) + len(confirmed_violation_ids),
                "pass_count": len(report_pass_ids),
                "violation_count": len(confirmed_violation_ids),
                "pass_ids": report_pass_ids,
                "violation_details": confirmed_violation_ids,
                # True only for a genuinely NEW alert (see _alert_due): flapping / re-appearing people do not re-alert
                "new_violation": alert_fired,
            }
            self.last_reported_state = current_state_signature

        return frame, stats_to_send