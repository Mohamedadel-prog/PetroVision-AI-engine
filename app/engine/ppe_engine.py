import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from ultralytics import YOLO, RTDETR
from transformers import CLIPProcessor, CLIPModel

class PetroVisionUltimateEngine:
    def __init__(self, ppe_weights):
        print("Booting LEVEL 5 Backend-Optimized Engine with Enhanced HUD...")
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
        
        self.ui_scale = 0.9
        self.ui_thick = 3
        self.track_history = {}  
        self.smooth_factor = 0.6 
        
        self.CONF_HELMET = 0.40
        self.CONF_VEST = 0.40  

    def _verify_with_clip(self, frame_crop):
        if frame_crop.size == 0 or frame_crop.shape[0] < 10 or frame_crop.shape[1] < 10:
            return False
            
        rgb_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_crop)

        inputs = self.clip_processor(text=self.prompts, images=pil_img, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

        return probs[0] > probs[1]

    def _enhance_lighting(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced_lab = cv2.merge((cl, a, b))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def _get_worker_zones(self, p_box):
        x1, y1, x2, y2 = map(int, p_box)
        h, w = y2 - y1, x2 - x1
        return {
            'head_bottom': y1 + (h * 0.35),
            'torso_top': y1 + (h * 0.20),
            'torso_bottom': y1 + (h * 0.85),
            'x_min': x1 - (w * 0.25),
            'x_max': x2 + (w * 0.25)
        }
        
    def _draw_hud(self, img, text_canvas, pass_ids, violation_ids):
        """Draws a live statistics HUD with enlarged text."""
         
        hud_w, hud_h = 520, 175  
        x, y = 30, 30
        
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + hud_w, y + hud_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x, y), (x + hud_w, y + hud_h), (200, 200, 200), 2)
        
        p_str = ", ".join(map(str, pass_ids))
        v_str = ", ".join(map(str, violation_ids))
        if len(p_str) > 22: p_str = p_str[:19] + "..."
        if len(v_str) > 22: v_str = v_str[:19] + "..."
        
        total = len(pass_ids) + len(violation_ids)
        
        
        cv2.putText(text_canvas, "LIVE SYSTEM STATS", (x + 15, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"Total Workers: {total}", (x + 15, y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
        
        cv2.putText(text_canvas, f"PASS ({len(pass_ids)}): IDs [{p_str}]", (x + 15, y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.putText(text_canvas, f"VIOLATION ({len(violation_ids)}): IDs [{v_str}]", (x + 15, y + 155), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

    def _draw_premium_ui(self, img, text_canvas, p_box, track_id, has_helmet, has_vest, helmet_box, vest_box):
        x1, y1, x2, y2 = map(int, p_box)
        
        
        if has_helmet and has_vest:
            status_color = (0, 200, 0)
            label = f"ID:{track_id} | PASS"
            text_color = (255, 255, 255)
        else:
            status_color = (0, 0, 255)
            missing = []
            if not has_helmet: missing.append("Helmet")
            if not has_vest: missing.append("Vest")
            label = f"ID:{track_id} | VIOLATION (No {' & '.join(missing)})" 
            text_color = (255, 255, 255)

        overlay = img.copy()

        if helmet_box is not None:
            hx1, hy1, hx2, hy2 = map(int, helmet_box)
            cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (0, 255, 255), -1)
            cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (0, 200, 200), 1)
            
        if vest_box is not None:
            vx1, vy1, vx2, vy2 = map(int, vest_box)
            cv2.rectangle(overlay, (vx1, vy1), (vx2, vy2), (0, 165, 255), -1)
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), (0, 140, 255), 1)

        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.ui_scale, self.ui_thick)
        banner_y1 = y1 - h - 15
        banner_y2 = y1
        text_y = y1 - 7
        
        if banner_y1 < 0: 
            banner_y1 = y2 + 5
            banner_y2 = y2 + h + 20
            text_y = y2 + h + 13

         
        cv2.rectangle(overlay, (x1, banner_y1), (x1 + w + 45, banner_y2), status_color, -1)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img) 
        
        cv2.rectangle(img, (x1, y1), (x2, y2), status_color, self.ui_thick)

        cv2.putText(text_canvas, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, self.ui_scale, text_color, self.ui_thick, cv2.LINE_AA)

     
        cx = x1 + w + 22
        cy = banner_y1 + (h // 2) + 6
        badge_radius = int(h * 0.5)

        if has_helmet and has_vest:
            cv2.circle(text_canvas, (cx, cy), badge_radius, (0, 220, 0), -1) 
            cv2.line(text_canvas, (cx - 4, cy), (cx - 1, cy + 4), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(text_canvas, (cx - 1, cy + 4), (cx + 5, cy - 3), (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(text_canvas, (cx, cy), badge_radius, (0, 0, 255), -1) 
            cv2.line(text_canvas, (cx - 3, cy - 3), (cx + 3, cy + 3), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(text_canvas, (cx + 3, cy - 3), (cx - 3, cy + 3), (255, 255, 255), 2, cv2.LINE_AA)

    def process_video(self, input_path, output_path):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # --- Comprehensive worker tracking log---
        worker_tracking_stats = {}

        for _ in tqdm(range(total_frames), desc="Backend Processing"):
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

            pass_ids = []
            violation_ids = []

            if pose_res.boxes is not None and pose_res.boxes.id is not None:
                person_boxes = pose_res.boxes.xyxy.cpu().numpy()
                track_ids = pose_res.boxes.id.int().cpu().tolist()

                for p_box, track_id in zip(person_boxes, track_ids):
                    x1, y1, x2, y2 = map(int, p_box)
                    if track_id in self.track_history:
                        px1, py1, px2, py2 = self.track_history[track_id]
                        x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                        y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                        x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                        y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))
                    
                    self.track_history[track_id] = (x1, y1, x2, y2)
                    smoothed_box = (x1, y1, x2, y2)
                    
                    has_helmet, has_vest = False, False
                    worker_helmet_box, worker_vest_box = None, None
                    zones = self._get_worker_zones(smoothed_box)
                    
                    for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                        class_name = self.ppe_model.names[int(ppe_cls)]
                        px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                        cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2
                        
                        if zones['x_min'] <= cx <= zones['x_max']:
                            if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                                has_helmet = True
                                worker_helmet_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)
                            elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                                vest_crop = frame[max(0, py1_ppe):max(0, py2_ppe), max(0, px1_ppe):max(0, px2_ppe)]
                                if self._verify_with_clip(vest_crop):
                                    has_vest = True
                                    worker_vest_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)
 
                    if track_id not in worker_tracking_stats:
                        worker_tracking_stats[track_id] = {'pass': 0, 'violation': 0}

                    if has_helmet and has_vest:
                        pass_ids.append(track_id)
                        worker_tracking_stats[track_id]['pass'] += 1  
                    else:
                        violation_ids.append(track_id)
                        worker_tracking_stats[track_id]['violation'] += 1 

                    self._draw_premium_ui(frame, text_canvas, smoothed_box, track_id, has_helmet, has_vest, worker_helmet_box, worker_vest_box)

            self._draw_hud(frame, text_canvas, pass_ids, violation_ids)

            mask = text_canvas != 0
            frame[mask] = text_canvas[mask]
    
            out.write(frame)
        
        cap.release()
        out.release()
        
      
        final_pass_ids = []
        final_violation_ids = []
        MIN_FRAMES_THRESHOLD = 15  

        for tid, stats in worker_tracking_stats.items():
            total_seen = stats['pass'] + stats['violation']
            
            if total_seen < MIN_FRAMES_THRESHOLD:
                continue 

            if stats['pass'] >= stats['violation']:
                final_pass_ids.append(tid)
            else:
                final_violation_ids.append(tid)

        return {
            "total_workers": len(final_pass_ids) + len(final_violation_ids),
            "pass_count": len(final_pass_ids),
            "violation_count": len(final_violation_ids),
            "pass_ids": final_pass_ids,
            "violation_ids": final_violation_ids
        }

    def process_frame(self, frame):
        """Processes a single frame and returns the annotated frame along with statistics."""
        text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        optimized_frame = self._enhance_lighting(frame)
        
        pose_res = self.pose_model.track(frame, persist=True, tracker="botsort.yaml", conf=0.30, verbose=False)[0]
        ppe_res = self.ppe_model(optimized_frame, conf=min(self.CONF_HELMET, self.CONF_VEST), verbose=False)[0]
        
        ppe_boxes = ppe_res.boxes.xyxy.cpu().numpy()
        ppe_classes = ppe_res.boxes.cls.cpu().numpy()
        ppe_confs = ppe_res.boxes.conf.cpu().numpy()

        pass_ids = []
        violation_ids = []

        if pose_res.boxes is not None and pose_res.boxes.id is not None:
            person_boxes = pose_res.boxes.xyxy.cpu().numpy()
            track_ids = pose_res.boxes.id.int().cpu().tolist()

            for p_box, track_id in zip(person_boxes, track_ids):
                x1, y1, x2, y2 = map(int, p_box)
                if track_id in self.track_history:
                    px1, py1, px2, py2 = self.track_history[track_id]
                    x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                    y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                    x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                    y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))
                
                self.track_history[track_id] = (x1, y1, x2, y2)
                smoothed_box = (x1, y1, x2, y2)
                
                has_helmet, has_vest = False, False
                worker_helmet_box, worker_vest_box = None, None
                zones = self._get_worker_zones(smoothed_box)
                
                for ppe_box, ppe_cls, conf in zip(ppe_boxes, ppe_classes, ppe_confs):
                    class_name = self.ppe_model.names[int(ppe_cls)]
                    px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                    cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2
                    
                    if zones['x_min'] <= cx <= zones['x_max']:
                        if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                            has_helmet = True
                            worker_helmet_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)
                        elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                            vest_crop = frame[max(0, py1_ppe):max(0, py2_ppe), max(0, px1_ppe):max(0, px2_ppe)]
                            if self._verify_with_clip(vest_crop):
                                has_vest = True
                                worker_vest_box = (px1_ppe, py1_ppe, px2_ppe, py2_ppe)

                if has_helmet and has_vest:
                    pass_ids.append(track_id)
                else:
                    violation_ids.append(track_id)

                self._draw_premium_ui(frame, text_canvas, smoothed_box, track_id, has_helmet, has_vest, worker_helmet_box, worker_vest_box)

        self._draw_hud(frame, text_canvas, pass_ids, violation_ids)

        mask = text_canvas != 0
        frame[mask] = text_canvas[mask]

        stats = {
            "total_workers": len(pass_ids) + len(violation_ids),
            "pass_count": len(pass_ids),
            "violation_count": len(violation_ids),
            "pass_ids": pass_ids,
            "violation_ids": violation_ids
        }
        return frame, stats