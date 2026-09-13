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
        
        self.pose_model = YOLO("yolov8n-pose.pt")
        self.ppe_model = RTDETR(ppe_weights)
        
        print("Loading CLIP Foundation Model...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.prompts = [
            "a highly reflective safety vest with bright colors and reflective strips",
            "a casual plain white or yellow t-shirt without any reflective safety lines"
        ]
        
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

    def _verify_with_clip(self, frame_crop):
        if frame_crop.size == 0 or frame_crop.shape[0] < 10 or frame_crop.shape[1] < 10: return False
        rgb_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_crop)
        inputs = self.clip_processor(text=self.prompts, images=pil_img, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            probs = self.clip_model(**inputs).logits_per_image.softmax(dim=1).cpu().numpy()[0]
        return probs[0] > probs[1]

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
        if not cap.isOpened(): raise ValueError(f"❌ Cannot open video: {input_path}")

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
            optimized_frame = self._enhance_lighting(frame)
            
            pose_res = self.pose_model.track(frame, persist=True, tracker="botsort.yaml", conf=0.30, verbose=False)[0]
            ppe_res = self.ppe_model(optimized_frame, conf=min(self.CONF_HELMET, self.CONF_VEST), verbose=False)[0]
            
            ppe_boxes = ppe_res.boxes.xyxy.cpu().numpy()
            ppe_classes = ppe_res.boxes.cls.cpu().numpy()
            ppe_confs = ppe_res.boxes.conf.cpu().numpy()

            current_pass, current_violations, current_falls = 0, 0, 0

            if pose_res.boxes is not None and pose_res.boxes.id is not None:
                person_boxes = pose_res.boxes.xyxy.cpu().numpy()
                track_ids = pose_res.boxes.id.int().cpu().tolist()
                keypoints_data = pose_res.keypoints.xy.cpu().numpy()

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

                    # --- PPE Detection Logic ---
                    has_helmet, has_vest = False, False
                    worker_helmet_box, worker_vest_box = None, None
                    zones = self._get_worker_zones(smoothed_box)
                    
                    for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                        class_name = self.ppe_model.names[int(ppe_cls)]
                        px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                        cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2
                        
                        if zones['x_min'] <= cx <= zones['x_max']:
                            if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                                has_helmet = True; worker_helmet_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)
                            elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                                if self._verify_with_clip(frame[max(0, py1_ppe):max(0, py2_ppe), max(0, px1_ppe):max(0, px2_ppe)]):
                                    has_vest = True; worker_vest_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)

                    #  Update Smart Worker Record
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

                    self._draw_premium_ui(frame, text_canvas, smoothed_box, track_id, has_helmet, has_vest, worker_helmet_box, worker_vest_box, posture)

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
        # نفس منطق معالجة الفريم مفصول للبث المباشر (للحفاظ على السرعة)
        text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        optimized_frame = self._enhance_lighting(frame)
        
        pose_res = self.pose_model.track(frame, persist=True, tracker="botsort.yaml", conf=0.30, verbose=False)[0]
        ppe_res = self.ppe_model(optimized_frame, conf=min(self.CONF_HELMET, self.CONF_VEST), verbose=False)[0]
        
        ppe_boxes, ppe_classes, ppe_confs = ppe_res.boxes.xyxy.cpu().numpy(), ppe_res.boxes.cls.cpu().numpy(), ppe_res.boxes.conf.cpu().numpy()
        current_pass, current_violations, current_falls = 0, 0, 0

        if pose_res.boxes is not None and pose_res.boxes.id is not None:
            person_boxes = pose_res.boxes.xyxy.cpu().numpy()
            track_ids = pose_res.boxes.id.int().cpu().tolist()
            keypoints_data = pose_res.keypoints.xy.cpu().numpy()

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
                
                has_helmet, has_vest = False, False
                worker_helmet_box, worker_vest_box = None, None
                zones = self._get_worker_zones((x1, y1, x2, y2))
                
                for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                    class_name, cy, cx = self.ppe_model.names[int(ppe_cls)], (ppe_box[1] + ppe_box[3]) / 2, (ppe_box[0] + ppe_box[2]) / 2
                    if zones['x_min'] <= cx <= zones['x_max']:
                        if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                            has_helmet = True; worker_helmet_box = ppe_box
                        elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                            if self._verify_with_clip(frame[max(0, int(ppe_box[1])):max(0, int(ppe_box[3])), max(0, int(ppe_box[0])):max(0, int(ppe_box[2]))]):
                                has_vest = True; worker_vest_box = ppe_box

                if posture == "Falling": current_falls += 1
                elif has_helmet and has_vest: current_pass += 1
                else: current_violations += 1

                self._draw_premium_ui(frame, text_canvas, (x1, y1, x2, y2), track_id, has_helmet, has_vest, worker_helmet_box, worker_vest_box, posture)

        self._draw_hud(frame, text_canvas, current_pass, current_violations, current_falls)
        mask = text_canvas != 0
        frame[mask] = text_canvas[mask]
        
        return frame, {}