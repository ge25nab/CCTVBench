#!/usr/bin/env python3
"""
YOLO Detection and Tracking Script for Traffic Videos

Features added:
1. Detector ensemble with fusion: WBF or classwise NMS
2. Strong trackers with ReID: strongsort or deepocsort in addition to bytetrack botsort
3. Stable trajectory summaries
4. Visualization capabilities for detection results

Results are saved in a structured JSON for annotation tools.
"""

import os
import json
import uuid
import argparse
import sys
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional, Iterable
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
# Detection model imports
try:
    from ultralytics import YOLO, RTDETR
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("Warning: ultralytics not available. Install with: pip install ultralytics")

try:
    from ultralytics.trackers import BOTSORT, BYTETracker  # noqa
    TRACKING_AVAILABLE = True
except ImportError:
    TRACKING_AVAILABLE = False
    print("Warning: tracking not available. Make sure ultralytics is properly installed")

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# Traffic-specific class mapping
YOLO_TO_TRAFFIC_CLASS = {
    0: "pedestrian",   # person
    1: "bicycle",      # bicycle
    2: "car",          # car
    3: "motorcycle",   # motorcycle
    5: "bus",          # bus
    7: "truck",        # truck
    # add more mappings as needed
}

# Color mapping for different classes
CLASS_COLORS = {
    "pedestrian": (255, 0, 0),    # Red
    "bicycle": (0, 255, 0),       # Green
    "car": (0, 0, 255),           # Blue
    "motorcycle": (255, 255, 0),  # Yellow
    "bus": (255, 0, 255),         # Magenta
    "truck": (0, 255, 255),       # Cyan
}

# ---------------- small object detection utilities ----------------

def enhance_image_for_small_objects(image: np.ndarray, enhance_type: str = "clahe") -> np.ndarray:
    """
    Enhance image for better small object detection
    """
    if enhance_type == "clahe":
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elif enhance_type == "sharpen":
        # Sharpening kernel
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        enhanced = cv2.filter2D(image, -1, kernel)
    elif enhance_type == "gamma":
        # Gamma correction
        gamma = 1.2
        enhanced = np.power(image / 255.0, gamma) * 255.0
        enhanced = enhanced.astype(np.uint8)
    else:
        enhanced = image
    
    return enhanced

def create_tiled_predictions(image: np.ndarray, tile_size: int = 1280, overlap: int = 200) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    """
    Create overlapping tiles for high-resolution image processing
    Returns list of (tile_image, (offset_x, offset_y)) tuples
    """
    h, w = image.shape[:2]
    tiles = []
    
    stride = tile_size - overlap
    
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Calculate tile boundaries
            x1 = x
            y1 = y
            x2 = min(x + tile_size, w)
            y2 = min(y + tile_size, h)
            
            # Extract tile
            tile = image[y1:y2, x1:x2]
            
            # Pad tile if needed to maintain consistent size
            if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                padded_tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                padded_tile[:tile.shape[0], :tile.shape[1]] = tile
                tile = padded_tile
            
            tiles.append((tile, (x1, y1)))
    
    return tiles

def merge_tiled_detections(tile_results: List[Tuple['DetResult', Tuple[int, int]]], 
                         image_shape: Tuple[int, int], 
                         iou_threshold: float = 0.5) -> 'DetResult':
    """
    Merge detection results from overlapping tiles with NMS
    """
    all_boxes = []
    all_scores = []
    all_classes = []
    
    h, w = image_shape[:2]
    
    for det_result, (offset_x, offset_y) in tile_results:
        if len(det_result.boxes_xyxy) == 0:
            continue
            
        # Adjust coordinates to global image space
        adjusted_boxes = det_result.boxes_xyxy.copy()
        adjusted_boxes[:, [0, 2]] += offset_x  # x coordinates
        adjusted_boxes[:, [1, 3]] += offset_y  # y coordinates
        
        # Filter boxes that are within image bounds
        valid_mask = (
            (adjusted_boxes[:, 0] >= 0) & 
            (adjusted_boxes[:, 1] >= 0) &
            (adjusted_boxes[:, 2] <= w) & 
            (adjusted_boxes[:, 3] <= h)
        )
        
        if np.any(valid_mask):
            all_boxes.append(adjusted_boxes[valid_mask])
            all_scores.append(det_result.scores[valid_mask])
            all_classes.append(det_result.classes[valid_mask])
    
    if not all_boxes:
        return DetResult(np.zeros((0, 4), dtype=np.float32),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=int))
    
    # Concatenate all detections
    merged_boxes = np.concatenate(all_boxes, axis=0)
    merged_scores = np.concatenate(all_scores, axis=0)
    merged_classes = np.concatenate(all_classes, axis=0)
    
    # Apply class-wise NMS to remove duplicates from overlapping tiles
    final_boxes, final_scores, final_classes = classwise_nms(
        merged_boxes, merged_scores, merged_classes, iou_threshold
    )
    
    return DetResult(final_boxes, final_scores, final_classes)

# ---------------- ensemble and fusion utilities ----------------

class DetResult:
    def __init__(self, boxes_xyxy: np.ndarray, scores: np.ndarray, classes: np.ndarray):
        self.boxes_xyxy = boxes_xyxy  # N x 4
        self.scores = scores          # N
        self.classes = classes        # N


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ra = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    rb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = ra + rb - inter + 1e-9
    return inter / union


def classwise_nms(boxes, scores, classes, iou_thr=0.55):
    if len(boxes) == 0:
        return boxes, scores, classes
    keep_b = []
    keep_s = []
    keep_c = []
    classes_unique = np.unique(classes)
    for cls in classes_unique:
        idx = np.where(classes == cls)[0]
        b = boxes[idx]; s = scores[idx]
        order = np.argsort(-s)
        while order.size > 0:
            i = order[0]
            keep_b.append(b[i]); keep_s.append(s[i]); keep_c.append(cls)
            if order.size == 1:
                break
            ious = np.array([iou_xyxy(b[i], b[j]) for j in order[1:]])
            order = order[1:][ious < iou_thr]
    return np.array(keep_b), np.array(keep_s), np.array(keep_c)


def fuse_wbf(boxes, scores, classes, iou_thr=0.55):
    if len(boxes) == 0:
        return boxes, scores, classes
    fused_b = []
    fused_s = []
    fused_c = []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        b = boxes[idx].tolist()
        s = scores[idx].tolist()
        used = [False] * len(b)
        for i in range(len(b)):
            if used[i]:
                continue
            group = [i]
            used[i] = True
            for j in range(i + 1, len(b)):
                if used[j]:
                    continue
                if iou_xyxy(b[i], b[j]) >= iou_thr:
                    used[j] = True
                    group.append(j)
            ws = np.array([s[k] for k in group], dtype=np.float32)
            ws = ws / (ws.sum() + 1e-9)
            gb = np.array([b[k] for k in group], dtype=np.float32)
            fb = (gb * ws[:, None]).sum(axis=0)
            fs = max([s[k] for k in group])
            fused_b.append(fb); fused_s.append(fs); fused_c.append(cls)
    return np.array(fused_b), np.array(fused_s), np.array(fused_c)


class DetectorEnsemble:
    def __init__(self, model_names: Iterable[str], conf: float):
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics is required for DetectorEnsemble")
        
        self.models = []
        for mname in model_names:
            # Auto-detect model type based on name
            if 'rtdetr' in mname.lower():
                self.models.append(RTDETR(mname))
            else:
                self.models.append(YOLO(mname))
        self.conf = conf

    def infer_and_fuse(self, frame: np.ndarray, fuse: str = "wbf", iou_thr: float = 0.55) -> DetResult:
        all_boxes = []
        all_scores = []
        all_classes = []
        for m in self.models:
            r = m(frame, conf=self.conf)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.detach().cpu().numpy()
            s = r.boxes.conf.detach().cpu().numpy()
            c = r.boxes.cls.detach().cpu().numpy().astype(int)
            all_boxes.append(b)
            all_scores.append(s)
            all_classes.append(c)
        if not all_boxes:
            return DetResult(np.zeros((0, 4), dtype=np.float32),
                             np.zeros((0,), dtype=np.float32),
                             np.zeros((0,), dtype=int))
        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        classes = np.concatenate(all_classes, axis=0)

        if fuse == "wbf":
            fb, fs, fc = fuse_wbf(boxes, scores, classes, iou_thr)
        elif fuse == "nms":
            fb, fs, fc = classwise_nms(boxes, scores, classes, iou_thr)
        else:
            fb, fs, fc = boxes, scores, classes
        return DetResult(fb, fs, fc)

    def infer_multiscale(self, frame: np.ndarray, scales: List[float] = [0.8, 1.0, 1.2], 
                        fuse: str = "wbf", iou_thr: float = 0.55) -> DetResult:
        """
        Multi-scale inference for better small object detection
        """
        all_results = []
        original_h, original_w = frame.shape[:2]
        
        for scale in scales:
            # Resize image
            new_h, new_w = int(original_h * scale), int(original_w * scale)
            resized_frame = cv2.resize(frame, (new_w, new_h))
            
            # Run detection on resized image
            scale_result = self.infer_and_fuse(resized_frame, fuse, iou_thr)
            
            # Scale back coordinates to original image size
            if len(scale_result.boxes_xyxy) > 0:
                scaled_boxes = scale_result.boxes_xyxy.copy()
                scaled_boxes = scaled_boxes / scale  # Scale back coordinates
                all_results.append(DetResult(scaled_boxes, scale_result.scores, scale_result.classes))
        
        if not all_results:
            return DetResult(np.zeros((0, 4), dtype=np.float32),
                           np.zeros((0,), dtype=np.float32),
                           np.zeros((0,), dtype=int))
        
        # Merge all scale results
        all_boxes = np.concatenate([r.boxes_xyxy for r in all_results], axis=0)
        all_scores = np.concatenate([r.scores for r in all_results], axis=0)
        all_classes = np.concatenate([r.classes for r in all_results], axis=0)
        
        # Apply final fusion
        if fuse == "wbf":
            fb, fs, fc = fuse_wbf(all_boxes, all_scores, all_classes, iou_thr)
        elif fuse == "nms":
            fb, fs, fc = classwise_nms(all_boxes, all_scores, all_classes, iou_thr)
        else:
            fb, fs, fc = all_boxes, all_scores, all_classes
            
        return DetResult(fb, fs, fc)

    def infer_tiled(self, frame: np.ndarray, tile_size: int = 1280, overlap: int = 200,
                   fuse: str = "wbf", iou_thr: float = 0.55) -> DetResult:
        """
        Tiled inference for high-resolution images
        """
        # Create tiles
        tiles = create_tiled_predictions(frame, tile_size, overlap)
        
        # Process each tile
        tile_results = []
        for tile, offset in tiles:
            tile_result = self.infer_and_fuse(tile, fuse, iou_thr)
            tile_results.append((tile_result, offset))
        
        # Merge tile results
        return merge_tiled_detections(tile_results, frame.shape, iou_thr)

# ---------------- main processor ----------------

class TrafficVideoProcessor:
    """Main class for processing traffic videos with YOLO detection and tracking"""

    def __init__(
        self,
        model_name: str = "rtdetr-l.pt",
        confidence_threshold: float = 0.5,
        extra_detectors: Optional[str] = None,  # "yolov10l.pt,yolov8x.pt"
        fuse: str = "wbf",
        fuse_iou: float = 0.55,
        reid_weights: Optional[str] = None,     # "osnet_x0_25_msmt17.pt"
        # Small object detection parameters
        enable_multiscale: bool = False,        # Enable multi-scale inference
        multiscale_scales: List[float] = None,  # [0.8, 1.0, 1.2]
        enable_tiling: bool = False,            # Enable tiled inference
        tile_size: int = 1280,                  # Tile size for tiled inference
        tile_overlap: int = 200,                # Overlap between tiles
        enhance_images: bool = False,           # Enable image enhancement
        enhancement_type: str = "clahe"         # Type of enhancement: "clahe", "sharpen", "gamma"
    ):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_info = {}
        self.fuse = fuse
        self.fuse_iou = fuse_iou
        self.reid_weights = reid_weights
        self.ensemble: Optional[DetectorEnsemble] = None
        
        # Small object detection settings
        self.enable_multiscale = enable_multiscale
        self.multiscale_scales = multiscale_scales or [0.8, 1.0, 1.2]
        self.enable_tiling = enable_tiling
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.enhance_images = enhance_images
        self.enhancement_type = enhancement_type

        self._load_model()

        # build ensemble if requested
        if extra_detectors:
            names = [model_name] + [p.strip() for p in extra_detectors.split(",") if p.strip()]
            self.ensemble = DetectorEnsemble(names, conf=confidence_threshold)

    def _load_model(self):
        """Load detection model (YOLO or RT-DETR)"""
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics not available. Install ultralytics package.")

        try:
            # Auto-detect model type based on name
            if 'rtdetr' in self.model_name.lower():
                self.model = RTDETR(self.model_name)
                print(f"✅ RT-DETR model loaded: {self.model_name}")
            else:
                self.model = YOLO(self.model_name)
                print(f"✅ YOLO model loaded: {self.model_name}")
            
            self.model_info = {
                "model_name": self.model_name,
                "framework": "ultralytics",
                "confidence_threshold": self.confidence_threshold,
                "loaded_timestamp": datetime.now().isoformat(),
                "tracking_available": TRACKING_AVAILABLE,
                "small_object_detection": {
                    "multiscale_enabled": self.enable_multiscale,
                    "multiscale_scales": self.multiscale_scales if self.enable_multiscale else None,
                    "tiling_enabled": self.enable_tiling,
                    "tile_size": self.tile_size if self.enable_tiling else None,
                    "tile_overlap": self.tile_overlap if self.enable_tiling else None,
                    "image_enhancement": self.enhance_images,
                    "enhancement_type": self.enhancement_type if self.enhance_images else None
                }
            }
        except Exception as e:
            raise RuntimeError(f"Failed to load detection model: {e}")

    def detect_and_track_video(
        self,
        video_path: str,
        output_dir: str,
        sample_interval_ms: int = 1000,
        enable_tracking: bool = True,
        tracker_type: str = "bytetrack"
    ) -> Dict[str, Any]:
        """
        Detect and track objects in video
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        os.makedirs(output_dir, exist_ok=True)

        video_info = self._get_video_info(video_path)
        video_id = Path(video_path).stem

        print(f"🎥 Processing video: {video_path}")
        print(f"📊 Video info: {video_info['fps']:.1f} fps, {video_info['duration_ms']/1000:.1f}s, {video_info['frames']} frames")

        if enable_tracking and TRACKING_AVAILABLE:
            results = self._process_with_tracking(video_path, video_info, sample_interval_ms, tracker_type)
        else:
            results = self._process_with_detection_only(video_path, video_info, sample_interval_ms)

        output_data = {
            "video_info": {
                "video_id": video_id,
                "video_path": video_path,
                "video_filename": os.path.basename(video_path),
                **video_info
            },
            "processing_info": {
                "processing_timestamp": datetime.now().isoformat(),
                "sample_interval_ms": sample_interval_ms,
                "tracking_enabled": enable_tracking and TRACKING_AVAILABLE,
                "tracker_type": tracker_type if enable_tracking else None,
                "model_info": self.model_info,
                "ensemble_enabled": self.ensemble is not None,
                "fusion": self.fuse if self.ensemble is not None else "none",
                "fusion_iou": self.fuse_iou if self.ensemble is not None else None,
                "reid_weights": self.reid_weights,
            },
            "statistics": {
                "total_detection_frames": len(results.get("detections", {})),
                "total_objects_detected": sum(len(frame_data.get("objects", [])) for frame_data in results.get("detections", {}).values()),
                "total_tracks": len(results.get("tracks", {})) if enable_tracking else 0
            },
            **results
        }

        output_file = os.path.join(output_dir, f"{video_id}_detr_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"✅ Results saved to: {output_file}")
        print(f"📈 Statistics: {output_data['statistics']}")

        return output_data

    def _get_video_info(self, video_path: str) -> Dict[str, Any]:
        """Extract video metadata"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_ms = int(frames / fps * 1000) if frames > 0 else 0

        cap.release()

        return {
            "fps": fps,
            "frames": frames,
            "width": width,
            "height": height,
            "duration_ms": duration_ms
        }

    def _ensure_tracker_cfg(self, tracker_type: str) -> str:
        """
        Build a minimal tracker yaml for strongsort or deepocsort with optional ReID.
        For bytetrack or botsort fall back to default yaml name in working dir.
        """
        valid = {"bytetrack", "botsort", "strongsort", "deepocsort"}
        if tracker_type not in valid:
            tracker_type = "bytetrack"

        # For bytetrack and botsort, use default yaml
        if tracker_type in {"bytetrack", "botsort"}:
            return f"{tracker_type}.yaml"
        
        # For strongsort and deepocsort, create custom config with ReID support
        cfg_path = Path(f"./{tracker_type}_auto.yaml")
        if not cfg_path.exists():
            lines = []
            lines.append(f"tracker_type: {tracker_type}")
            
            # Common tracking parameters
            lines.append("track_high_thresh: 0.6")
            lines.append("track_low_thresh: 0.1")
            lines.append("new_track_thresh: 0.7")
            lines.append("max_age: 30")
            lines.append("min_hits: 3")
            
            # ReID specific parameters
            if self.reid_weights:
                lines.append(f"reid_model: {self.reid_weights}")
                lines.append("reid_batch_size: 16")
                lines.append("reid_thresh: 0.2")
                lines.append("reid_match_thresh: 0.8")
                print(f"✅ ReID enabled with weights: {self.reid_weights}")
            else:
                lines.append("# reid_model: osnet_x0_25_msmt17.pt  # Uncomment to enable ReID")
                lines.append("reid_batch_size: 16")
                lines.append("reid_thresh: 0.2")
                lines.append("reid_match_thresh: 0.8")
                print("⚠️  ReID disabled - use --reid to enable")
            
            # Tracker specific parameters
            if tracker_type == "deepocsort":
                lines.append("delta_t: 3")
                lines.append("asso: ciou")
                lines.append("iou_thresh: 0.3")
            elif tracker_type == "strongsort":
                lines.append("iou_thresh: 0.3")
                lines.append("max_iou_dist: 0.7")
                lines.append("max_age: 30")
                lines.append("n_init: 3")
            
            cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"✅ Created tracker config: {cfg_path}")
        
        return str(cfg_path)

    def _process_with_tracking(
        self,
        video_path: str,
        video_info: Dict[str, Any],
        sample_interval_ms: int,
        tracker_type: str
    ) -> Dict[str, Any]:
        """Process video with object tracking"""
        print(f"🔍 Processing with tracking ({tracker_type})...")

        tracker_config = self._ensure_tracker_cfg(tracker_type)

        try:
            results = self.model.track(
                source=video_path,
                conf=self.confidence_threshold,
                tracker=tracker_config,
                save=False,
                stream=True
            )

            detections: Dict[str, Any] = {}
            tracks: Dict[str, Any] = {}
            frame_count = 0
            fps = video_info["fps"]

            for result in results:
                current_time_ms = int((frame_count / fps) * 1000)

                should_process = (current_time_ms % sample_interval_ms < (1000 / fps))

                if should_process:
                    frame_data = self._extract_frame_data(result, current_time_ms)
                    if frame_data["objects"]:
                        detections[str(current_time_ms)] = frame_data

                        # update tracks
                        for obj in frame_data["objects"]:
                            if obj.get("track_id") is None:
                                continue
                            tid = str(obj["track_id"])
                            rec = tracks.get(tid)
                            if rec is None:
                                rec = {
                                    "track_id": tid,
                                    "class": obj["class"],
                                    "first_seen_ms": current_time_ms,
                                    "last_seen_ms": current_time_ms,
                                    "total_detections": 0,
                                    "trajectory": []
                                }
                                tracks[tid] = rec
                            rec["last_seen_ms"] = current_time_ms
                            rec["total_detections"] += 1
                            rec["trajectory"].append({
                                "time_ms": current_time_ms,
                                "bbox_xyxy": obj["bbox_xyxy"],
                                "confidence": obj["confidence"]
                            })

                frame_count += 1

            return {
                "detections": detections,
                "tracks": tracks
            }

        except Exception as e:
            print(f"❌ Tracking failed: {e}")
            print("🔄 Falling back to detection only...")
            return self._process_with_detection_only(video_path, video_info, sample_interval_ms)

    def _process_with_detection_only(
        self,
        video_path: str,
        video_info: Dict[str, Any],
        sample_interval_ms: int
    ) -> Dict[str, Any]:
        """Process video with detection only"""
        print("🔍 Processing with detection only...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        detections: Dict[str, Any] = {}
        fps = video_info["fps"]
        duration_ms = video_info["duration_ms"]

        for t_ms in range(0, duration_ms, sample_interval_ms):
            cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Apply image enhancement if enabled
            processed_frame = frame
            if self.enhance_images:
                processed_frame = enhance_image_for_small_objects(frame, self.enhancement_type)

            if self.ensemble is None:
                # Single model inference with optional enhancements
                if self.enable_multiscale:
                    # Create temporary ensemble for multi-scale inference
                    temp_ensemble = DetectorEnsemble([self.model_name], conf=self.confidence_threshold)
                    dr = temp_ensemble.infer_multiscale(processed_frame, self.multiscale_scales, 
                                                      self.fuse, self.fuse_iou)
                    frame_data = self._pack_fused_result(dr, t_ms)
                elif self.enable_tiling:
                    # Create temporary ensemble for tiled inference
                    temp_ensemble = DetectorEnsemble([self.model_name], conf=self.confidence_threshold)
                    dr = temp_ensemble.infer_tiled(processed_frame, self.tile_size, 
                                                 self.tile_overlap, self.fuse, self.fuse_iou)
                    frame_data = self._pack_fused_result(dr, t_ms)
                else:
                    # Standard inference
                    results = self.model(processed_frame, conf=self.confidence_threshold)
                    frame_data = self._extract_frame_data(results[0], t_ms)
            else:
                # Ensemble inference with enhancements
                if self.enable_multiscale:
                    dr = self.ensemble.infer_multiscale(processed_frame, self.multiscale_scales, 
                                                      self.fuse, self.fuse_iou)
                elif self.enable_tiling:
                    dr = self.ensemble.infer_tiled(processed_frame, self.tile_size, 
                                                 self.tile_overlap, self.fuse, self.fuse_iou)
                else:
                    dr = self.ensemble.infer_and_fuse(processed_frame, fuse=self.fuse, iou_thr=self.fuse_iou)
                frame_data = self._pack_fused_result(dr, t_ms)

            if frame_data["objects"]:
                detections[str(t_ms)] = frame_data

        cap.release()

        return {
            "detections": detections,
            "tracks": {}
        }

    def _pack_fused_result(self, dr: DetResult, time_ms: int) -> Dict[str, Any]:
        """Convert fused detections into the same frame format"""
        objects = []
        for i in range(len(dr.scores)):
            class_id = int(dr.classes[i])
            if class_id not in YOLO_TO_TRAFFIC_CLASS:
                continue
            x1, y1, x2, y2 = dr.boxes_xyxy[i].tolist()
            objects.append({
                "detection_id": f"det_{uuid.uuid4().hex[:8]}",
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "class": YOLO_TO_TRAFFIC_CLASS[class_id],
                "confidence": float(dr.scores[i]),
                "yolo_class_id": class_id,
                "track_id": None
            })
        return {
            "time_ms": time_ms,
            "frame_timestamp": datetime.now().isoformat(),
            "objects": objects
        }

    def _extract_frame_data(self, result, time_ms: int) -> Dict[str, Any]:
        """Extract detection data from YOLO result object"""
        objects = []

        if hasattr(result, 'boxes') and result.boxes is not None:
            boxes = result.boxes

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].detach().cpu().numpy()
                confidence = float(boxes.conf[i].detach().cpu().numpy())
                class_id = int(boxes.cls[i].detach().cpu().numpy())

                track_id = None
                if hasattr(boxes, 'id') and boxes.id is not None:
                    # some trackers use float ids
                    tid_val = boxes.id[i].detach().cpu().numpy()
                    try:
                        track_id = int(tid_val)
                    except Exception:
                        track_id = int(float(tid_val))

                if class_id in YOLO_TO_TRAFFIC_CLASS:
                    traffic_class = YOLO_TO_TRAFFIC_CLASS[class_id]
                    objects.append({
                        "detection_id": f"det_{uuid.uuid4().hex[:8]}",
                        "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                        "class": traffic_class,
                        "confidence": confidence,
                        "yolo_class_id": class_id,
                        "track_id": track_id
                    })

        return {
            "time_ms": time_ms,
            "frame_timestamp": datetime.now().isoformat(),
            "objects": objects
        }

# ---------------- analysis helpers ----------------

def visualize_video_wide_results(vinfo, yolo_data, confidence_threshold, proj_paths):
    """Compute aggregate statistics and per track summary"""
    if not yolo_data or "detections" not in yolo_data:
        return {}, []

    detections = yolo_data["detections"]
    tracks = yolo_data.get("tracks", {})

    total_detections = 0
    class_counts: Dict[str, int] = {}
    confidence_scores: List[float] = []

    for _, frame_data in detections.items():
        objects = frame_data.get("objects", [])
        filtered_objects = [obj for obj in objects if obj.get("confidence", 0) >= confidence_threshold]
        total_detections += len(filtered_objects)
        for obj in filtered_objects:
            class_name = obj["class"]
            confidence = obj["confidence"]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            confidence_scores.append(confidence)

    track_summary_data = []
    for track_id, track_data in tracks.items():
        duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
        confidences = [point["confidence"] for point in track_data["trajectory"]]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        valid_detections = [c for c in confidences if c >= confidence_threshold]
        if valid_detections:
            track_summary_data.append([
                track_id,
                track_data["class"],
                f"{duration_s:.1f}",
                len(valid_detections),
                f"{avg_confidence:.3f}"
            ])

    video_stats = {
        "total_detection_frames": len(detections),
        "total_valid_detections": total_detections,
        "average_confidence": sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0,
        "class_distribution": class_counts,
        "total_tracks": len([t for t in tracks.values() if any(p['confidence'] >= confidence_threshold for p in t.get('trajectory', []))]),
        "confidence_threshold": confidence_threshold
    }

    return video_stats, track_summary_data

def generate_detection_video(
    video_path: str,
    yolo_data: Dict[str, Any],
    output_dir: str,
    confidence_threshold: float = 0.5
) -> str:
    """
    Generate detection video with bounding boxes overlaid
    
    Args:
        video_path: Path to input video
        yolo_data: YOLO detection results
        output_dir: Directory to save detection video
        confidence_threshold: Confidence threshold for filtering detections
    
    Returns:
        Path to generated detection video
    """
    if not yolo_data or "detections" not in yolo_data:
        print("❌ No detection data available for visualization")
        return ""
    
    # Open input video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return ""
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output video path in detection_videos_detr directory
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if "detr_results" in output_dir:
        # If output_dir is detr_results, put videos in sibling detection_videos_detr directory
        detection_videos_dir = output_dir.replace("detr_results", "detection_videos_detr")
    else:
        # Otherwise create detection_videos_detr in the output directory
        detection_videos_dir = os.path.join(output_dir, "detection_videos_detr")
    
    os.makedirs(detection_videos_dir, exist_ok=True)
    output_video_path = os.path.join(detection_videos_dir, f"{video_name}_with_detections.mp4")
    
    # Try different codecs for better compatibility
    codecs_to_try = [
        ('mp4v', '.mp4'),  # MPEG-4 Part 2
        ('XVID', '.avi'),  # Xvid
        ('H264', '.mp4'),  # H.264 (if available)
        ('avc1', '.mp4'),  # H.264 alternative
    ]
    
    out = None
    for codec, ext in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            test_path = os.path.join(detection_videos_dir, f"{video_name}_with_detections{ext}")
            out = cv2.VideoWriter(test_path, fourcc, fps, (width, height))
            
            if out.isOpened():
                output_video_path = test_path
                print(f"✅ Using codec: {codec}")
                break
            else:
                out.release()
                out = None
        except Exception as e:
            print(f"⚠️  Codec {codec} failed: {e}")
            continue
    
    if out is None or not out.isOpened():
        print("❌ Failed to create video writer with any codec")
        cap.release()
        return ""
    
    detections = yolo_data["detections"]
    frame_count = 0
    
    print(f"🎬 Creating detection video: {output_video_path}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Calculate current time in ms
        current_time_ms = int((frame_count / fps) * 1000)
        
        # Get detection data for current time (find closest detection time)
        closest_time = None
        min_diff = float('inf')
        for time_str in detections.keys():
            time_ms = int(time_str)
            diff = abs(time_ms - current_time_ms)
            if diff < min_diff:
                min_diff = diff
                closest_time = time_str
        
        # Draw detections if available and within reasonable time range (±500ms)
        if closest_time and min_diff <= 500:
            frame_data = detections[closest_time]
            objects = frame_data.get("objects", [])
            
            # Filter objects by confidence
            filtered_objects = [obj for obj in objects if obj.get("confidence", 0) >= confidence_threshold]
            
            # Draw bounding boxes
            for obj in filtered_objects:
                x1, y1, x2, y2 = obj["bbox_xyxy"]
                class_name = obj["class"]
                confidence = obj["confidence"]
                track_id = obj.get("track_id")
                
                # Get color for class
                color = CLASS_COLORS.get(class_name, (128, 128, 128))
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Prepare label
                label = f"{class_name} {confidence:.2f}"
                if track_id is not None:
                    label += f" T{track_id}"
                
                # Calculate label size and position
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                
                # Draw label background
                label_y = max(y1 - 10, label_height + 10)
                cv2.rectangle(frame, 
                            (x1, label_y - label_height - baseline),
                            (x1 + label_width, label_y + baseline),
                            color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, label_y - baseline),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add frame info overlay
        info_text = f"Frame: {frame_count}/{total_frames} | Time: {current_time_ms/1000:.1f}s"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        
        # Write frame to output video
        out.write(frame)
        frame_count += 1
        
        # Progress indicator
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
    
    # Release everything
    cap.release()
    out.release()
    
    print(f"✅ Detection video saved: {output_video_path}")
    return output_video_path

def generate_summary_plot(yolo_data: Dict[str, Any], output_dir: str, confidence_threshold: float):
    """Generate summary statistics plot"""
    if not yolo_data or "detections" not in yolo_data:
        return
    
    detections = yolo_data["detections"]
    tracks = yolo_data.get("tracks", {})
    
    # Calculate statistics
    class_counts = {}
    confidence_scores = []
    time_series = []
    object_counts = []
    
    for time_str, frame_data in detections.items():
        time_ms = int(time_str)
        objects = frame_data.get("objects", [])
        filtered_objects = [obj for obj in objects if obj.get("confidence", 0) >= confidence_threshold]
        
        if filtered_objects:
            time_series.append(time_ms / 1000.0)  # Convert to seconds
            object_counts.append(len(filtered_objects))
            
            for obj in filtered_objects:
                class_name = obj["class"]
                confidence = obj["confidence"]
                
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                confidence_scores.append(confidence)
    
    if not time_series:
        return
    
    # Create summary plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Class distribution
    if class_counts:
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        colors = [CLASS_COLORS.get(cls, (128, 128, 128)) for cls in classes]
        colors_rgb = [tuple(c/255 for c in color) for color in colors]
        
        ax1.bar(classes, counts, color=colors_rgb)
        ax1.set_title("Object Class Distribution", fontweight='bold')
        ax1.set_ylabel("Count")
        ax1.tick_params(axis='x', rotation=45)
        
        # Add count labels on bars
        for i, count in enumerate(counts):
            ax1.text(i, count + 0.1, str(count), ha='center', va='bottom')
    
    # 2. Confidence distribution
    if confidence_scores:
        ax2.hist(confidence_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(confidence_threshold, color='red', linestyle='--', 
                   label=f'Threshold ({confidence_threshold})')
        ax2.set_title("Confidence Score Distribution", fontweight='bold')
        ax2.set_xlabel("Confidence Score")
        ax2.set_ylabel("Frequency")
        ax2.legend()
    
    # 3. Object count over time
    if time_series and object_counts:
        ax3.plot(time_series, object_counts, 'o-', linewidth=2, markersize=4)
        ax3.set_title("Object Count Over Time", fontweight='bold')
        ax3.set_xlabel("Time (seconds)")
        ax3.set_ylabel("Number of Objects")
        ax3.grid(True, alpha=0.3)
    
    # 4. Track statistics
    if tracks:
        track_durations = []
        track_detection_counts = []
        
        for track_data in tracks.values():
            duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
            detection_count = len(track_data["trajectory"])
            
            # Only include tracks with valid detections
            valid_detections = [p["confidence"] for p in track_data["trajectory"] 
                              if p["confidence"] >= confidence_threshold]
            if valid_detections:
                track_durations.append(duration_s)
                track_detection_counts.append(len(valid_detections))
        
        if track_durations:
            ax4.scatter(track_durations, track_detection_counts, alpha=0.6, s=50)
            ax4.set_title("Track Duration vs Detection Count", fontweight='bold')
            ax4.set_xlabel("Track Duration (seconds)")
            ax4.set_ylabel("Detection Count")
            ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "detection_summary.png")
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Saved summary plot: detection_summary.png")

# ---------------- cli ----------------

def main():
    parser = argparse.ArgumentParser(description="YOLO Detection and Tracking for Traffic Videos with Ensemble Fusion and ReID Strong Tracking")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("-o", "--output", default="./yolo_results", help="Output directory")
    parser.add_argument("-m", "--model", default="rtdetr-l.pt", help="Primary detection model (YOLO or RT-DETR)")
    parser.add_argument("-c", "--confidence", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("-i", "--interval", type=int, default=1000, help="Sample interval in ms")
    parser.add_argument("--no-tracking", action="store_true", help="Disable object tracking")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort", "strongsort", "deepocsort"], default="bytetrack", help="Tracker type")
    parser.add_argument("--reid", default=None, help="Path to ReID weights for strong trackers")
    parser.add_argument("--extra-detectors", default=None, help="Comma separated extra detector models for fusion")
    parser.add_argument("--fuse", choices=["wbf", "nms", "none"], default="wbf", help="Fusion method for ensemble")
    parser.add_argument("--fuse-iou", type=float, default=0.55, help="IoU threshold for fusion")
    parser.add_argument("--batch", help="Process multiple videos from directory")
    parser.add_argument("--hz", type=float, help="Process N times per second overrides interval")
    parser.add_argument("--save-vis", action="store_true", help="Save detection video with bounding boxes")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos that already have output JSON/detection video")
    
    # Small object detection arguments
    parser.add_argument("--multiscale", action="store_true", help="Enable multi-scale inference for small objects")
    parser.add_argument("--scales", default="0.8,1.0,1.2", help="Comma-separated scale factors for multi-scale inference")
    parser.add_argument("--tiling", action="store_true", help="Enable tiled inference for high-resolution images")
    parser.add_argument("--tile-size", type=int, default=1280, help="Tile size for tiled inference")
    parser.add_argument("--tile-overlap", type=int, default=200, help="Overlap between tiles")
    parser.add_argument("--enhance", action="store_true", help="Enable image enhancement for small objects")
    parser.add_argument("--enhance-type", choices=["clahe", "sharpen", "gamma"], default="clahe", 
                       help="Type of image enhancement")

    args = parser.parse_args()

    sample_interval_ms = args.interval
    if args.hz and args.hz > 0:
        sample_interval_ms = int(1000 / args.hz)

    # Parse scale factors
    multiscale_scales = None
    if args.multiscale:
        try:
            multiscale_scales = [float(s.strip()) for s in args.scales.split(",")]
        except ValueError:
            print(f"❌ Invalid scale factors: {args.scales}")
            sys.exit(1)

    try:
        processor = TrafficVideoProcessor(
            model_name=args.model,
            confidence_threshold=args.confidence,
            extra_detectors=args.extra_detectors,
            fuse=args.fuse,
            fuse_iou=args.fuse_iou,
            reid_weights=args.reid,
            # Small object detection parameters
            enable_multiscale=args.multiscale,
            multiscale_scales=multiscale_scales,
            enable_tiling=args.tiling,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            enhance_images=args.enhance,
            enhancement_type=args.enhance_type
        )
    except Exception as e:
        print(f"❌ Failed to initialize processor: {e}")
        sys.exit(1)

    if args.batch:
        video_dir = args.batch
        if not os.path.isdir(video_dir):
            print(f"❌ Directory not found: {video_dir}")
            sys.exit(1)
        video_extensions = {'.mp4', '.mov', '.avi', '.mkv'}
        video_files = [
            os.path.join(video_dir, f)
            for f in os.listdir(video_dir)
            if Path(f).suffix.lower() in video_extensions
        ]
        if not video_files:
            print(f"❌ No video files found in: {video_dir}")
            sys.exit(1)

        any_failed = False
        print(f"🎬 Found {len(video_files)} videos to process")
        for i, video_path in enumerate(video_files, 1):
            print(f"\n📹 Processing video {i}/{len(video_files)}: {os.path.basename(video_path)}")
            try:
                # Skip if output already exists
                if args.skip_existing:
                    video_id = Path(video_path).stem
                    expected_json = os.path.join(args.output, f"{video_id}_detr_results.json")
                    if os.path.exists(expected_json):
                        print(f"⏭️  Skipping {os.path.basename(video_path)} (exists: {expected_json})")
                        continue
                # Process video
                output_data = processor.detect_and_track_video(
                    video_path=video_path,
                    output_dir=args.output,
                    sample_interval_ms=sample_interval_ms,
                    enable_tracking=not args.no_tracking,
                    tracker_type=args.tracker
                )
                
                # Generate detection video if requested
                if args.save_vis:
                    print(f"🎨 Generating detection video for: {os.path.basename(video_path)}")
                    if args.skip_existing:
                        # Determine expected detection video path and skip if present
                        video_name = os.path.splitext(os.path.basename(video_path))[0]
                        if "detr_results" in args.output:
                            detection_videos_dir = args.output.replace("detr_results", "detection_videos_detr")
                        else:
                            detection_videos_dir = os.path.join(args.output, "detection_videos_detr")
                        # We don't know final codec/extension in advance; check common ones
                        existing_exts = [".mp4", ".avi", ".mkv"]
                        already_exists = any(os.path.exists(os.path.join(detection_videos_dir, f"{video_name}_with_detections{ext}")) for ext in existing_exts)
                        if already_exists:
                            print(f"⏭️  Skipping detection video generation (exists in {detection_videos_dir})")
                        else:
                            detection_video = generate_detection_video(
                                video_path=video_path,
                                yolo_data=output_data,
                                output_dir=args.output,
                                confidence_threshold=args.confidence
                            )
                            if detection_video:
                                print(f"✅ Detection video saved: {os.path.basename(detection_video)}")
                            else:
                                print("❌ Failed to generate detection video")
                    else:
                        detection_video = generate_detection_video(
                            video_path=video_path,
                            yolo_data=output_data,
                            output_dir=args.output,
                            confidence_threshold=args.confidence
                        )
                        if detection_video:
                            print(f"✅ Detection video saved: {os.path.basename(detection_video)}")
                        else:
                            print("❌ Failed to generate detection video")
                
            except Exception as e:
                print(f"❌ Failed to process {video_path}: {e}")
                any_failed = True
        if any_failed:
            sys.exit(1)
    else:
        if not os.path.exists(args.video_path):
            print(f"❌ Video file not found: {args.video_path}")
            sys.exit(1)
        try:
            # Process video
            if args.skip_existing:
                video_id = Path(args.video_path).stem
                expected_json = os.path.join(args.output, f"{video_id}_detr_results.json")
                if os.path.exists(expected_json):
                    print(f"⏭️  Skipping {os.path.basename(args.video_path)} (exists: {expected_json})")
                    sys.exit(0)
            output_data = processor.detect_and_track_video(
                video_path=args.video_path,
                output_dir=args.output,
                sample_interval_ms=sample_interval_ms,
                enable_tracking=not args.no_tracking,
                tracker_type=args.tracker
            )
            
            # Generate detection video if requested
            if args.save_vis:
                print(f"🎨 Generating detection video for: {os.path.basename(args.video_path)}")
                if args.skip_existing:
                    video_name = os.path.splitext(os.path.basename(args.video_path))[0]
                    if "detr_results" in args.output:
                        detection_videos_dir = args.output.replace("detr_results", "detection_videos_detr")
                    else:
                        detection_videos_dir = os.path.join(args.output, "detection_videos_detr")
                    existing_exts = [".mp4", ".avi", ".mkv"]
                    already_exists = any(os.path.exists(os.path.join(detection_videos_dir, f"{video_name}_with_detections{ext}")) for ext in existing_exts)
                    if already_exists:
                        print(f"⏭️  Skipping detection video generation (exists in {detection_videos_dir})")
                    else:
                        detection_video = generate_detection_video(
                            video_path=args.video_path,
                            yolo_data=output_data,
                            output_dir=args.output,
                            confidence_threshold=args.confidence
                        )
                        if detection_video:
                            print(f"✅ Detection video saved: {os.path.basename(detection_video)}")
                        else:
                            print("❌ Failed to generate detection video")
                else:
                    detection_video = generate_detection_video(
                        video_path=args.video_path,
                        yolo_data=output_data,
                        output_dir=args.output,
                        confidence_threshold=args.confidence
                    )
                    if detection_video:
                        print(f"✅ Detection video saved: {os.path.basename(detection_video)}")
                    else:
                        print("❌ Failed to generate detection video")
                
        except Exception as e:
            print(f"❌ Failed to process video: {e}")
            sys.exit(1)

if __name__ == "__main__":
    main()