import os
import cv2
import torch
import numpy as np
import math
import uuid
from tqdm import tqdm
from PIL import Image
from collections import deque
from ultralytics import YOLO, RTDETR
from transformers import CLIPProcessor, CLIPModel

class PetroVisionUltimateEngine:
    def __init__(self, ppe_weights):
        print("Booting LEVEL 5 Unified Engine (PPE + Fall Detection)...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device == "cuda"  # FP16 inference only makes sense on CUDA

        self.pose_model = self._load_detection_model(YOLO, "yolov8n-pose.pt")
        self.ppe_model = self._load_detection_model(RTDETR, ppe_weights)

        print("Loading CLIP Foundation Model...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        if self.use_half:
            self.clip_model = self.clip_model.half()
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.prompts = [
            "a highly reflective safety vest with bright colors and reflective strips",
            "a casual plain white or yellow t-shirt without any reflective safety lines"
        ]

        # --- Speed Optimization Config ---
        # RTDETR (PPE) is the most expensive per-frame cost after CLIP. Since helmets/vests
        # don't relocate meaningfully in ~100-150ms, we only run it every PPE_STRIDE frames
        # and reuse the last known boxes on the skipped frames (pose tracking still runs
        # every frame so fall detection and box smoothing stay real-time).
        self.PPE_STRIDE = 4
        self._ppe_cache = {
            "boxes": np.empty((0, 4)),
            "classes": np.empty((0,)),
            "confs": np.empty((0,)),
        }
        # CLIP is the single biggest cost per candidate box. We only re-verify a given
        # tracked worker's vest every CLIP_RECHECK_INTERVAL frames instead of every frame,
        # and when we do run it, all candidates in the frame go through in ONE batched
        # forward pass instead of one-by-one.
        self.CLIP_RECHECK_INTERVAL = 20
        self.vest_cache = {}  # track_id -> {"result": bool, "last_checked": int}
        self._live_frame_counter = 0  # frame index for process_frame() (live stream mode)
        
        # --- PPE Config ---
        self.ui_scale = 0.9
        self.ui_thick = 3
        self.track_history = {}  
        self.smooth_factor = 0.6 
        self.CONF_HELMET = 0.40
        self.CONF_VEST = 0.40  

        # --- Fall Detection Config ---
        self.TORSO_ANGLE_FALL_DEG = 60.0
        self.TORSO_ANGLE_UPRIGHT_DEG = 30.0
        self.HEIGHT_RATIO_FALL = 0.55
        self.SEVERE_HEIGHT_RATIO_FALL = 0.35
        self.LEG_COLLAPSE_RATIO = 0.15
        self.DROP_SPEED_FAST_PCT = 2.0
        self.ASPECT_RATIO_WIDE = 1.15
        self.FALL_THRESH_FRAMES = 30  
        
        self.worker_history = {} 
        self.baseline_heights = {}
        self.incident_reports = []

    @staticmethod
    def _load_detection_model(model_class, weights_path):
        """
        Prefers a pre-exported TensorRT engine (2-5x faster on NVIDIA GPUs) or ONNX model
        if one exists next to the .pt weights, otherwise falls back to the raw checkpoint.

        Export once per deployment target (do this in your Docker build / CI, not per-request):
            YOLO("yolov8n-pose.pt").export(format="engine", half=True, imgsz=640)
            RTDETR(ppe_weights).export(format="engine", half=True, imgsz=640)
        This produces a "*.engine" file next to the weights that Ultralytics will load
        transparently through the same YOLO()/RTDETR() constructor.
        """
        base, _ = os.path.splitext(weights_path)
        for ext in (".engine", ".onnx"):
            candidate = base + ext
            if os.path.exists(candidate):
                print(f"[Engine] Found optimized weights, loading: {candidate}")
                return model_class(candidate)
        return model_class(weights_path)

    def _angle_from_vertical(self, top_point, bottom_point):
        dx = abs(float(bottom_point[0]) - float(top_point[0]))
        dy = abs(float(bottom_point[1]) - float(top_point[1]))
        if dx == 0.0 and dy == 0.0: return 0.0
        return math.degrees(math.atan2(dx, dy))

    def _classify_posture(self, keypoints, box, frame_height, drop_speed, baseline_height):
        if len(keypoints) < 13 or not np.all(keypoints[[5, 6, 11, 12], 0] > 0):
            return "Unknown", 0.0
            
        left_shoulder, right_shoulder = keypoints[5], keypoints[6]
        left_hip, right_hip = keypoints[11], keypoints[12]
        
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        hip_center = (left_hip + right_hip) / 2.0
        torso_angle = self._angle_from_vertical(shoulder_center, hip_center)

        x1, y1, x2, y2 = map(int, box)
        box_width, box_height = max(1, x2 - x1), max(1, y2 - y1)
        aspect_ratio = box_width / box_height
        normalized_drop_speed = (drop_speed / frame_height) * 100

        reference_height = baseline_height or (frame_height * 0.5)
        height_ratio = box_height / reference_height

        leg_gap_ratio = None
        if len(keypoints) > 16 and np.all(keypoints[[13, 14, 15, 16], 0] > 0):
            knee_y = (keypoints[13][1] + keypoints[14][1]) / 2.0
            ankle_y = (keypoints[15][1] + keypoints[16][1]) / 2.0
            leg_gap_ratio = (ankle_y - knee_y) / reference_height

        is_horizontal = torso_angle >= self.TORSO_ANGLE_FALL_DEG
        is_compressed = height_ratio < self.HEIGHT_RATIO_FALL
        is_severely_compressed = height_ratio < self.SEVERE_HEIGHT_RATIO_FALL
        legs_collapsed = leg_gap_ratio is not None and leg_gap_ratio < self.LEG_COLLAPSE_RATIO
        sudden_drop = normalized_drop_speed > self.DROP_SPEED_FAST_PCT
        camera_facing_fall = sudden_drop and is_severely_compressed

        if (is_horizontal and (is_compressed or legs_collapsed)) or (sudden_drop and (is_horizontal or aspect_ratio > self.ASPECT_RATIO_WIDE)) or camera_facing_fall:
            return "Falling", box_height
        elif is_compressed or torso_angle >= self.TORSO_ANGLE_UPRIGHT_DEG or aspect_ratio > self.ASPECT_RATIO_WIDE:
            return "Sitting", box_height
        else:
            return "Standing", box_height

    def _verify_vests_batch(self, crops):
        """
        Runs CLIP ONCE for every candidate vest crop in the current frame, instead of
        one HTTP-of-a-forward-pass per person. This is the single highest-leverage
        change for FPS when there are multiple workers in frame, since a transformer
        forward pass has near-fixed overhead regardless of batch size up to a point.
        Returns a list[bool] aligned with the input `crops` list.
        """
        results = [False] * len(crops)
        valid_idx, valid_imgs = [], []
        for i, crop in enumerate(crops):
            if crop is not None and crop.size != 0 and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                valid_idx.append(i)
                valid_imgs.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

        if not valid_imgs:
            return results

        inputs = self.clip_processor(
            text=self.prompts, images=valid_imgs, return_tensors="pt", padding=True
        ).to(self.device)
        if self.use_half:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        with torch.no_grad():
            probs = self.clip_model(**inputs).logits_per_image.softmax(dim=1).float().cpu().numpy()

        for local_i, global_i in enumerate(valid_idx):
            results[global_i] = bool(probs[local_i][0] > probs[local_i][1])
        return results

    def _get_cached_vest_result(self, track_id, frame_idx):
        """Returns (needs_recheck: bool, cached_value: bool|None) for a tracked worker."""
        entry = self.vest_cache.get(track_id)
        if entry is None or (frame_idx - entry["last_checked"]) >= self.CLIP_RECHECK_INTERVAL:
            return True, (entry["result"] if entry else False)
        return False, entry["result"]

    def _enhance_lighting(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

    def _get_worker_zones(self, p_box):
        x1, y1, x2, y2 = map(int, p_box)
        h, w = y2 - y1, x2 - x1
        return {
            'head_bottom': y1 + (h * 0.35), 'torso_top': y1 + (h * 0.20),
            'torso_bottom': y1 + (h * 0.85), 'x_min': x1 - (w * 0.25), 'x_max': x2 + (w * 0.25)
        }
        
    def _draw_hud(self, img, text_canvas, pass_count, violation_count, fall_count):
        hud_w, hud_h = 520, 175  
        x, y = 30, 30
        
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + hud_w, y + hud_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x, y), (x + hud_w, y + hud_h), (200, 200, 200), 2)
        
        total = pass_count + violation_count
        cv2.putText(text_canvas, "LIVE SYSTEM STATS", (x + 15, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"Total Workers: {total}", (x + 15, y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"PASS: {pass_count} | VIOLATIONS: {violation_count}", (x + 15, y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 0), 2, cv2.LINE_AA)
        
        if fall_count > 0:
            cv2.putText(text_canvas, f"CRITICAL: {fall_count} FALLS DETECTED!", (x + 15, y + 155), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

    def _draw_premium_ui(self, img, text_canvas, p_box, track_id, has_helmet, has_vest, helmet_box, vest_box, posture):
        x1, y1, x2, y2 = map(int, p_box)
        
        if posture == "Falling":
            status_color, text_color = (0, 0, 255), (255, 255, 255)
            label = f"ID:{track_id} | CRITICAL: FALLING!"
        elif has_helmet and has_vest:
            status_color, text_color = (0, 200, 0), (255, 255, 255)
            label = f"ID:{track_id} | PASS"
        else:
            status_color, text_color = (0, 165, 255), (255, 255, 255)
            missing = []
            if not has_helmet: missing.append("Helmet")
            if not has_vest: missing.append("Vest")
            label = f"ID:{track_id} | No {' & '.join(missing)}"

        overlay = img.copy()
        if helmet_box and posture != "Falling":
            hx1, hy1, hx2, hy2 = map(int, helmet_box)
            cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (0, 255, 255), -1)
            cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (0, 200, 200), 1)
        if vest_box and posture != "Falling":
            vx1, vy1, vx2, vy2 = map(int, vest_box)
            cv2.rectangle(overlay, (vx1, vy1), (vx2, vy2), (0, 165, 255), -1)
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), (0, 140, 255), 1)

        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.ui_scale, self.ui_thick)
        banner_y1, banner_y2, text_y = y1 - h - 15, y1, y1 - 7
        
        if banner_y1 < 0: 
            banner_y1, banner_y2, text_y = y2 + 5, y2 + h + 20, y2 + h + 13

        cv2.rectangle(overlay, (x1, banner_y1), (x1 + w + 45, banner_y2), status_color, -1)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img) 
        cv2.rectangle(img, (x1, y1), (x2, y2), status_color, self.ui_thick)
        cv2.putText(text_canvas, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, self.ui_scale, text_color, self.ui_thick, cv2.LINE_AA)

    def process_video(self, input_path, output_path):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened(): raise ValueError(f"Cannot open video: {input_path}")

        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

        # A smart log for collecting statistics on each worker throughout the entire video.
        tracking_stats = {}
        self.incident_reports = []

        for frame_idx in tqdm(range(total_frames), desc="Backend Processing"):
            ret, raw_frame = cap.read()
            if not ret: break
            
            frame = np.array(raw_frame, copy=True)
            text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

            # --- Stride: only re-run RTDETR (+ the CLAHE pre-pass it needs) every Nth
            # frame. Pose/tracking still runs every frame so tracking IDs and fall
            # detection remain frame-accurate; PPE boxes are simply reused between
            # heavy frames since helmets/vests don't jump around in ~100ms.
            run_ppe_this_frame = (frame_idx % self.PPE_STRIDE == 0)

            pose_res = self.pose_model.track(
                frame, persist=True, tracker="botsort.yaml", conf=0.30,
                quantize=self.use_half, verbose=False
            )[0]

            if run_ppe_this_frame:
                optimized_frame = self._enhance_lighting(frame)
                ppe_res = self.ppe_model(
                    optimized_frame, conf=min(self.CONF_HELMET, self.CONF_VEST),
                    quantize=self.use_half, verbose=False
                )[0]
                self._ppe_cache["boxes"] = ppe_res.boxes.xyxy.cpu().numpy()
                self._ppe_cache["classes"] = ppe_res.boxes.cls.cpu().numpy()
                self._ppe_cache["confs"] = ppe_res.boxes.conf.cpu().numpy()

            ppe_boxes = self._ppe_cache["boxes"]
            ppe_classes = self._ppe_cache["classes"]
            ppe_confs = self._ppe_cache["confs"]

            current_pass, current_violations, current_falls = 0, 0, 0

            if pose_res.boxes is not None and pose_res.boxes.id is not None:
                person_boxes = pose_res.boxes.xyxy.cpu().numpy()
                track_ids = pose_res.boxes.id.int().cpu().tolist()
                keypoints_data = pose_res.keypoints.xy.cpu().numpy()

                # ---- Pass 1: geometry only (cheap) -> collect candidate vest crops ----
                persons_meta = []
                vest_crops_to_check, meta_needing_check = [], []

                for index, (p_box, track_id) in enumerate(zip(person_boxes, track_ids)):
                    x1, y1, x2, y2 = map(int, p_box)
                    if track_id in self.track_history:
                        px1, py1, px2, py2 = self.track_history[track_id]
                        x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                        y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                        x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                        y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))

                    self.track_history[track_id] = (x1, y1, x2, y2)
                    smoothed_box = (x1, y1, x2, y2)

                    # --- Fall Detection Logic ---
                    keypoints = keypoints_data[index]
                    posture = "Unknown"
                    if len(keypoints) >= 13 and np.all(keypoints[[5, 6, 11, 12], 0] > 0):
                        history = self.worker_history.setdefault(track_id, deque(maxlen=5))
                        history.append((keypoints[11][1] + keypoints[12][1]) / 2.0)
                        drop_speed = history[-1] - history[0] if len(history) >= 2 else 0.0

                        posture, box_height = self._classify_posture(keypoints, p_box, height, drop_speed, self.baseline_heights.get(track_id))
                        if posture == "Standing":
                            self.baseline_heights[track_id] = max(self.baseline_heights.get(track_id, 0), box_height)

                    # --- PPE geometry matching (cheap: no CLIP here yet) ---
                    has_helmet = False
                    worker_helmet_box, candidate_vest_box = None, None
                    zones = self._get_worker_zones(smoothed_box)

                    for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                        class_name = self.ppe_model.names[int(ppe_cls)]
                        px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                        cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2

                        if zones['x_min'] <= cx <= zones['x_max']:
                            if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                                has_helmet = True; worker_helmet_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)
                            elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                                candidate_vest_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)

                    meta = {
                        "track_id": track_id, "smoothed_box": smoothed_box, "posture": posture,
                        "has_helmet": has_helmet, "helmet_box": worker_helmet_box,
                        "vest_box": candidate_vest_box, "has_vest": False,
                    }
                    persons_meta.append(meta)

                    if candidate_vest_box is not None:
                        needs_check, cached_val = self._get_cached_vest_result(track_id, frame_idx)
                        meta["has_vest"] = cached_val
                        if needs_check:
                            vx1, vy1, vx2, vy2 = candidate_vest_box
                            crop = frame[max(0, vy1):max(0, vy2), max(0, vx1):max(0, vx2)]
                            vest_crops_to_check.append(crop)
                            meta_needing_check.append(meta)

                # ---- One batched CLIP call for every worker that needs re-verification ----
                if vest_crops_to_check:
                    batch_results = self._verify_vests_batch(vest_crops_to_check)
                    for meta, result in zip(meta_needing_check, batch_results):
                        meta["has_vest"] = result
                        self.vest_cache[meta["track_id"]] = {"result": result, "last_checked": frame_idx}

                # ---- Pass 2: stats + drawing ----
                for meta in persons_meta:
                    track_id, posture = meta["track_id"], meta["posture"]
                    has_helmet, has_vest = meta["has_helmet"], meta["has_vest"]
                    smoothed_box = meta["smoothed_box"]

                    if track_id not in tracking_stats:
                        tracking_stats[track_id] = {'total': 0, 'helmet': 0, 'vest': 0, 'fall_frames': 0, 'screenshot_taken': False}

                    tracking_stats[track_id]['total'] += 1
                    if has_helmet: tracking_stats[track_id]['helmet'] += 1
                    if has_vest: tracking_stats[track_id]['vest'] += 1

                    if posture == "Falling":
                        tracking_stats[track_id]['fall_frames'] += 1
                        current_falls += 1
                        # Take a photo of the incident if the fall continues.
                        if tracking_stats[track_id]['fall_frames'] == self.FALL_THRESH_FRAMES and not tracking_stats[track_id]['screenshot_taken']:
                            os.makedirs("outputs", exist_ok=True)
                            screenshot_name = f"outputs/fall_incident_{uuid.uuid4().hex[:6]}.jpg"
                            cv2.imwrite(screenshot_name, frame)
                            self.incident_reports.append({
                                "track_id": track_id,
                                "timestamp_sec": round(frame_idx / fps, 2),
                                "screenshot_url": f"/{screenshot_name}"
                            })
                            tracking_stats[track_id]['screenshot_taken'] = True
                    else:
                        tracking_stats[track_id]['fall_frames'] = 0

                    if has_helmet and has_vest: current_pass += 1
                    else: current_violations += 1

                    self._draw_premium_ui(frame, text_canvas, smoothed_box, track_id, has_helmet, has_vest, meta["helmet_box"], meta["vest_box"], posture)

            self._draw_hud(frame, text_canvas, current_pass, current_violations, current_falls)
            mask = text_canvas != 0
            frame[mask] = text_canvas[mask]
            out.write(frame)
        
        cap.release()
        out.release()
        
        # --- Generating the detailed final report ---
        final_pass_ids = []
        detailed_violations = []
        MIN_FRAMES_THRESHOLD = 15  

        for tid, stats in tracking_stats.items():
            if stats['total'] < MIN_FRAMES_THRESHOLD: continue 

            missing_ppe = []
       
            if stats['helmet'] < (stats['total'] / 2): missing_ppe.append("Helmet")
            if stats['vest'] < (stats['total'] / 2): missing_ppe.append("Vest")

            if not missing_ppe:
                final_pass_ids.append(tid)
            else:
                detailed_violations.append({
                    "id": tid,
                    "missing": missing_ppe
                })

        return {
            "total_workers": len(final_pass_ids) + len(detailed_violations),
            "pass_count": len(final_pass_ids),
            "violation_count": len(detailed_violations),
            "pass_ids": final_pass_ids,
            "violations_details": detailed_violations,
            "incident_reports": self.incident_reports
        }

    def process_frame(self, frame):
        """Processes a single frame for Live Stream Mode."""
        frame_idx = self._live_frame_counter
        self._live_frame_counter += 1

        text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        run_ppe_this_frame = (frame_idx % self.PPE_STRIDE == 0)

        pose_res = self.pose_model.track(
            frame, persist=True, tracker="botsort.yaml", conf=0.30,
            half=self.use_half, verbose=False
        )[0]

        if run_ppe_this_frame:
            optimized_frame = self._enhance_lighting(frame)
            ppe_res = self.ppe_model(
                optimized_frame, conf=min(self.CONF_HELMET, self.CONF_VEST),
                half=self.use_half, verbose=False
            )[0]
            self._ppe_cache["boxes"] = ppe_res.boxes.xyxy.cpu().numpy()
            self._ppe_cache["classes"] = ppe_res.boxes.cls.cpu().numpy()
            self._ppe_cache["confs"] = ppe_res.boxes.conf.cpu().numpy()

        ppe_boxes = self._ppe_cache["boxes"]
        ppe_classes = self._ppe_cache["classes"]
        ppe_confs = self._ppe_cache["confs"]
        current_pass, current_violations, current_falls = 0, 0, 0

        if pose_res.boxes is not None and pose_res.boxes.id is not None:
            person_boxes = pose_res.boxes.xyxy.cpu().numpy()
            track_ids = pose_res.boxes.id.int().cpu().tolist()
            keypoints_data = pose_res.keypoints.xy.cpu().numpy()

            # ---- Pass 1: geometry only -> collect candidate vest crops ----
            persons_meta = []
            vest_crops_to_check, meta_needing_check = [], []

            for index, (p_box, track_id) in enumerate(zip(person_boxes, track_ids)):
                x1, y1, x2, y2 = map(int, p_box)
                if track_id in self.track_history:
                    px1, py1, px2, py2 = self.track_history[track_id]
                    x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                    y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                    x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                    y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))
                self.track_history[track_id] = (x1, y1, x2, y2)

                keypoints, posture = keypoints_data[index], "Unknown"
                if len(keypoints) >= 13 and np.all(keypoints[[5, 6, 11, 12], 0] > 0):
                    history = self.worker_history.setdefault(track_id, deque(maxlen=5))
                    history.append((keypoints[11][1] + keypoints[12][1]) / 2.0)
                    drop_speed = history[-1] - history[0] if len(history) >= 2 else 0.0
                    posture, box_height = self._classify_posture(keypoints, p_box, frame.shape[0], drop_speed, self.baseline_heights.get(track_id))
                    if posture == "Standing": self.baseline_heights[track_id] = max(self.baseline_heights.get(track_id, 0), box_height)

                has_helmet = False
                worker_helmet_box, candidate_vest_box = None, None
                zones = self._get_worker_zones((x1, y1, x2, y2))

                for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                    class_name, cy, cx = self.ppe_model.names[int(ppe_cls)], (ppe_box[1] + ppe_box[3]) / 2, (ppe_box[0] + ppe_box[2]) / 2
                    if zones['x_min'] <= cx <= zones['x_max']:
                        if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                            has_helmet = True; worker_helmet_box = ppe_box
                        elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                            candidate_vest_box = ppe_box

                meta = {
                    "track_id": track_id, "box": (x1, y1, x2, y2), "posture": posture,
                    "has_helmet": has_helmet, "helmet_box": worker_helmet_box,
                    "vest_box": candidate_vest_box, "has_vest": False,
                }
                persons_meta.append(meta)

                if candidate_vest_box is not None:
                    needs_check, cached_val = self._get_cached_vest_result(track_id, frame_idx)
                    meta["has_vest"] = cached_val
                    if needs_check:
                        vx1, vy1, vx2, vy2 = map(int, candidate_vest_box)
                        crop = frame[max(0, vy1):max(0, vy2), max(0, vx1):max(0, vx2)]
                        vest_crops_to_check.append(crop)
                        meta_needing_check.append(meta)

            # ---- One batched CLIP call for every worker needing re-verification ----
            if vest_crops_to_check:
                batch_results = self._verify_vests_batch(vest_crops_to_check)
                for meta, result in zip(meta_needing_check, batch_results):
                    meta["has_vest"] = result
                    self.vest_cache[meta["track_id"]] = {"result": result, "last_checked": frame_idx}

            # ---- Pass 2: stats + drawing ----
            for meta in persons_meta:
                posture, has_helmet, has_vest = meta["posture"], meta["has_helmet"], meta["has_vest"]

                if posture == "Falling": current_falls += 1
                elif has_helmet and has_vest: current_pass += 1
                else: current_violations += 1

                self._draw_premium_ui(frame, text_canvas, meta["box"], meta["track_id"], has_helmet, has_vest, meta["helmet_box"], meta["vest_box"], posture)

        self._draw_hud(frame, text_canvas, current_pass, current_violations, current_falls)
        mask = text_canvas != 0
        frame[mask] = text_canvas[mask]
        
        return frame, {}