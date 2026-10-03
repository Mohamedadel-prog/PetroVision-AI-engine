import os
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

 
os.environ["HF_HOME"] = "D:/petrovision-api/cache/huggingface"
os.makedirs("D:/petrovision-api/cache/huggingface", exist_ok=True)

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
        self.use_half = self.device == "cuda" 

        print("Loading Nano Person Tracker...")
        self.person_model = YOLO("yolov8n.pt")
        self.person_model.to(self.device)

        print("Loading RT-DETR PPE Detector...")
        self.ppe_model = self._load_detection_model(RTDETR, resolved_weight_path)
        self.ppe_model.to(self.device)

        print("Loading CLIP Foundation Model...")
        clip_dtype = torch.float16 if self.use_half else torch.float32
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=clip_dtype).to(self.device)
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

        self.prompts = [
            "a highly reflective safety vest with bright colors and reflective strips",
            "a casual plain white or yellow t-shirt without any reflective safety lines"
        ]

        self.CLIP_GLOBAL_INTERVAL = 30 
        self.vest_cache = {} 
        self._live_frame_counter = 0 

        self.ui_scale = 0.9
        self.ui_thick = 3
        self.track_history = {} 
        self.smooth_factor = 0.6 
        self.CONF_HELMET = 0.40
        self.CONF_VEST = 0.40 

    @staticmethod
    def _load_detection_model(model_class, weights_path):
        base, _ = os.path.splitext(weights_path)
        for ext in (".engine", ".onnx"):
            candidate = base + ext
            if os.path.exists(candidate):
                return model_class(candidate)
        return model_class(weights_path)

    def _verify_vests_batch(self, crops):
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
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

        with torch.no_grad():
            probs = self.clip_model(**inputs).logits_per_image.softmax(dim=1).float().cpu().numpy()

        for local_i, global_i in enumerate(valid_idx):
            results[global_i] = bool(probs[local_i][0] > probs[local_i][1])
        return results

    def _get_worker_zones(self, p_box):
        x1, y1, x2, y2 = map(int, p_box)
        h, w = y2 - y1, x2 - x1
        return {
            'head_bottom': y1 + (h * 0.35), 'torso_top': y1 + (h * 0.20),
            'torso_bottom': y1 + (h * 0.85), 'x_min': x1 - (w * 0.25), 'x_max': x2 + (w * 0.25)
        }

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

    def process_video(self, input_path, output_path):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened(): raise ValueError(f"Cannot open video: {input_path}")

        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))
        tracking_stats = {}

        for frame_idx in tqdm(range(total_frames), desc="Backend Processing"):
            ret, raw_frame = cap.read()
            if not ret: break

            frame = np.array(raw_frame, copy=True)
            text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

            person_res = self.person_model.track(
                frame, persist=True, tracker="bytetrack.yaml", 
                classes=[0], device=self.device, verbose=False
            )[0]

            person_boxes = []
            track_ids = []
            if person_res.boxes is not None and person_res.boxes.id is not None:
                person_boxes = person_res.boxes.xyxy.cpu().numpy()
                track_ids = person_res.boxes.id.int().cpu().tolist()

            ppe_res = self.ppe_model.predict(
                frame, conf=min(self.CONF_HELMET, self.CONF_VEST),
                imgsz=640, device=self.device, verbose=False
            )[0]

            ppe_boxes_list = []
            ppe_classes_list = []
            ppe_confs_list = []

            if ppe_res.boxes is not None:
                ppe_boxes_list = ppe_res.boxes.xyxy.cpu().numpy()
                ppe_classes_list = ppe_res.boxes.cls.cpu().numpy()
                ppe_confs_list = ppe_res.boxes.conf.cpu().numpy()

            current_pass_ids, current_violation_ids = [], []
            persons_meta = []

            run_clip_now = (frame_idx % self.CLIP_GLOBAL_INTERVAL == 0)
            vest_crops_to_check = []
            meta_needing_check = []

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

                has_helmet = False
                worker_helmet_box, candidate_vest_box = None, None
                zones = self._get_worker_zones(smoothed_box)

                for ppe_box, ppe_cls, conf in zip(ppe_boxes_list, ppe_classes_list, ppe_confs_list):
                    class_name = self.ppe_model.names[int(ppe_cls)]
                    px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                    cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2

                    if zones['x_min'] <= cx <= zones['x_max']:
                        if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                            has_helmet = True
                            worker_helmet_box = ppe_box
                        elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                            candidate_vest_box = ppe_box

                meta = {
                    "track_id": track_id, "smoothed_box": smoothed_box,
                    "has_helmet": has_helmet, "helmet_box": worker_helmet_box,
                    "vest_box": candidate_vest_box, "has_vest": False,
                }
                persons_meta.append(meta)

                if candidate_vest_box is not None:
                    if run_clip_now:
                        vx1, vy1, vx2, vy2 = map(int, candidate_vest_box)
                        crop = frame[max(0, vy1):max(0, vy2), max(0, vx1):max(0, vx2)]
                        vest_crops_to_check.append(crop)
                        meta_needing_check.append(meta)
                    else:
                        meta["has_vest"] = self.vest_cache.get(track_id, True)

            if run_clip_now and vest_crops_to_check:
                batch_results = self._verify_vests_batch(vest_crops_to_check)
                for meta, result in zip(meta_needing_check, batch_results):
                    meta["has_vest"] = result
                    self.vest_cache[meta["track_id"]] = result

            for meta in persons_meta:
                track_id = meta["track_id"]
                has_helmet, has_vest = meta["has_helmet"], meta["has_vest"]
                smoothed_box = meta["smoothed_box"]

                if track_id not in tracking_stats:
                    tracking_stats[track_id] = {'total': 0, 'helmet': 0, 'vest': 0}

                tracking_stats[track_id]['total'] += 1
                if has_helmet: tracking_stats[track_id]['helmet'] += 1
                if has_vest: tracking_stats[track_id]['vest'] += 1

                if has_helmet and has_vest: 
                    current_pass_ids.append(str(track_id))
                else: 
                    missing = []
                    if not has_helmet: missing.append("Helmet")
                    if not has_vest: missing.append("Vest")
                    current_violation_ids.append(f"ID:{track_id} (No {' & '.join(missing)})")

                self._draw_premium_ui(frame, text_canvas, smoothed_box, track_id, has_helmet, has_vest, meta["helmet_box"], meta["vest_box"])

            self._draw_hud(frame, text_canvas, current_pass_ids, current_violation_ids)
            mask = text_canvas != 0
            frame[mask] = text_canvas[mask]
            out.write(frame)

        cap.release()
        out.release()

        final_pass_ids = []
        detailed_violations = []
        MIN_FRAMES_THRESHOLD = 50 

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
            "violations_details": detailed_violations
        }

    def process_frame(self, frame):
         
        if not hasattr(self, 'state_history'):
            self.state_history = {}
        if not hasattr(self, 'last_reported_state'):
            self.last_reported_state = {} 

        frame_idx = self._live_frame_counter
        self._live_frame_counter += 1
        text_canvas = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

        person_res = self.person_model.track(
            frame, persist=True, tracker="bytetrack.yaml", 
            classes=[0], device=self.device, verbose=False
        )[0]

        person_boxes = []
        track_ids = []
        if person_res.boxes is not None and person_res.boxes.id is not None:
            person_boxes = person_res.boxes.xyxy.cpu().numpy()
            track_ids = person_res.boxes.id.int().cpu().tolist()

        active_ids = set(track_ids)
        for tid in list(self.state_history.keys()):
            if tid not in active_ids:
                del self.state_history[tid]

        ppe_res = self.ppe_model.predict(
            frame, conf=min(self.CONF_HELMET, self.CONF_VEST),
            imgsz=640, device=self.device, verbose=False
        )[0]

        ppe_boxes_list = []
        ppe_classes_list = []
        ppe_confs_list = []

        if ppe_res.boxes is not None:
            ppe_boxes_list = ppe_res.boxes.xyxy.cpu().numpy()
            ppe_classes_list = ppe_res.boxes.cls.cpu().numpy()
            ppe_confs_list = ppe_res.boxes.conf.cpu().numpy()

        persons_meta = []
        run_clip_now = (frame_idx % self.CLIP_GLOBAL_INTERVAL == 0)
        vest_crops_to_check = []
        meta_needing_check = []

        for p_box, track_id in zip(person_boxes, track_ids):
            x1, y1, x2, y2 = map(int, p_box)
            if track_id in self.track_history:
                px1, py1, px2, py2 = self.track_history[track_id]
                x1 = int((x1 * self.smooth_factor) + (px1 * (1 - self.smooth_factor)))
                y1 = int((y1 * self.smooth_factor) + (py1 * (1 - self.smooth_factor)))
                x2 = int((x2 * self.smooth_factor) + (px2 * (1 - self.smooth_factor)))
                y2 = int((y2 * self.smooth_factor) + (py2 * (1 - self.smooth_factor)))
            self.track_history[track_id] = (x1, y1, x2, y2)

            has_helmet = False
            worker_helmet_box, candidate_vest_box = None, None
            zones = self._get_worker_zones((x1, y1, x2, y2))

            for ppe_box, ppe_cls, conf in zip(ppe_boxes_list, ppe_classes_list, ppe_confs_list):
                class_name = self.ppe_model.names[int(ppe_cls)]
                px1_ppe, py1_ppe, px2_ppe, py2_ppe = map(int, ppe_box)
                cy, cx = (py1_ppe + py2_ppe) / 2, (px1_ppe + px2_ppe) / 2

                if zones['x_min'] <= cx <= zones['x_max']:
                    if cy <= zones['head_bottom'] and class_name == 'helmet' and conf >= self.CONF_HELMET:
                        has_helmet = True
                        worker_helmet_box = ppe_box
                    elif zones['torso_top'] <= cy <= zones['torso_bottom'] and class_name == 'hi_vis' and conf >= self.CONF_VEST:
                        candidate_vest_box = ppe_box

            meta = {
                "track_id": track_id, "box": (x1, y1, x2, y2),
                "has_helmet": has_helmet, "helmet_box": worker_helmet_box,
                "vest_box": candidate_vest_box, "has_vest": False,
            }
            persons_meta.append(meta)

            if candidate_vest_box is not None:
                if run_clip_now or track_id not in self.vest_cache:
                    vx1, vy1, vx2, vy2 = map(int, candidate_vest_box)
                    crop = frame[max(0, vy1):max(0, vy2), max(0, vx1):max(0, vx2)]
                    vest_crops_to_check.append(crop)
                    meta_needing_check.append(meta)
                else:
                    meta["has_vest"] = self.vest_cache.get(track_id, False)

        if vest_crops_to_check:
            batch_results = self._verify_vests_batch(vest_crops_to_check)
            for meta, result in zip(meta_needing_check, batch_results):
                meta["has_vest"] = result
                self.vest_cache[meta["track_id"]] = result

        current_pass_ids, current_violation_ids = [], []

        for meta in persons_meta:
            track_id = meta["track_id"]
            raw_helmet, raw_vest = meta["has_helmet"], meta["has_vest"]

            if track_id not in self.state_history:
                self.state_history[track_id] = {'helmet': [], 'vest': []}

            self.state_history[track_id]['helmet'].append(raw_helmet)
            self.state_history[track_id]['vest'].append(raw_vest)

            if len(self.state_history[track_id]['helmet']) > 15:
                self.state_history[track_id]['helmet'].pop(0)
                self.state_history[track_id]['vest'].pop(0)

            
            history_length = len(self.state_history[track_id]['helmet'])
            required_frames = max(1, int(history_length * 0.6))  

            smooth_helmet = sum(self.state_history[track_id]['helmet']) >= required_frames
            smooth_vest = sum(self.state_history[track_id]['vest']) >= required_frames

            meta["has_helmet"], meta["has_vest"] = smooth_helmet, smooth_vest

            if smooth_helmet and smooth_vest: 
                current_pass_ids.append(str(track_id))
            else: 
                missing = []
                if not smooth_helmet: missing.append("Helmet")
                if not smooth_vest: missing.append("Vest")
                current_violation_ids.append(f"ID:{track_id} (No {' & '.join(missing)})")

            self._draw_premium_ui(frame, text_canvas, meta["box"], track_id, smooth_helmet, smooth_vest, meta["helmet_box"], meta["vest_box"])

        self._draw_hud(frame, text_canvas, current_pass_ids, current_violation_ids)
        mask = text_canvas != 0
        frame[mask] = text_canvas[mask]

         
         
        current_state_signature = {
            "pass": sorted(current_pass_ids),
            "violations": sorted(current_violation_ids)
        }

         
        if not persons_meta or current_state_signature == self.last_reported_state:
            stats_to_send = {}
        else:
             
            stats_to_send = {
                "total_workers_in_frame": len(persons_meta),
                "pass_count": len(current_pass_ids),
                "violation_count": len(current_violation_ids),
                "pass_ids": current_pass_ids,
                "violation_details": current_violation_ids
            }
            self.last_reported_state = current_state_signature

        return frame, stats_to_send