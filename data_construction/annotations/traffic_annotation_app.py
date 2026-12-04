#!/usr/bin/env python3
"""
Traffic Video Annotation Tool - Auto Version

This tool automatically loads all videos from ./videos directory and processes them with YOLO.
No manual upload or YOLO triggering needed.
"""

import os, sys, json, uuid, math, time, argparse, subprocess
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from datetime import datetime
from pathlib import Path

import gradio as gr
import cv2
# from gradio_bbox_annotator import BBoxAnnotator  # removed unused import

# ---------- Default Label Pools ----------

DEFAULT_EVENTS = {
    "Collisions": [
        "Head-on",
        "Rear-end",
        "T-Bone",
        "Sideswipe"
    ],
    "Loss of Control": [
        "Rollover",
        "Run-off-road",
        "Skid or Spin"
    ],
    "Traffic Violations": [
        "Red-light running",
        "Wrong-way driving",
        "Illegal lane change",
        "Fail to yield"
    ],
    "Special and Emergency Scenarios": [
        "Fire or smoke",
        "Obstacle on road",
        "Stalled vehicle",
        "Work zone",
        "Extreme weather",
        "Near miss"
    ]
}

DEFAULT_CLASSES = ["car", "van", "bus", "truck", "motorcycle", "motorcyclist", "bicycle", "pedestrian", "emergency_vehicle", "tricycle","ego_vehicle"]
DEFAULT_COLORS = ["white", "black", "gray", "silver", "blue", "red", "green", "yellow", "orange", "brown"]
DEFAULT_MOTIONS = [
    "keep stationary", "moving", "accelerating", "braking",
    "turn left", "turn right",
    "lane change left", "lane change right",
    "u turn", "overtaking", "merging", "reversing", "driving forward", "driving backward", "driving forward and to the right", "driving forward and to the left", "take a sharp curve", "take a sharp turn",
    "walking", "crossing the crosswalk", "corss the road"
]

# Relationship constants for traffic scenarios
DEFAULT_TEMPORAL_RELATIONS = [
    "before", "after", "simultaneously", "following", 
    "stopped first", "arrived later", "was stationary when", "was moving when"
]

DEFAULT_SPATIAL_RELATIONS = [
    "in front of", "behind", "to the left of", "to the right of", 
    "to the right front of", "to the right rear of", "to the left front of", "to the left rear of",
    "adjacent to", "approaching", "moving away from",
    "overtaking",  "perpendicular to", "above", "below"
]

# cause constants for traffic accident causes
DEFAULT_cause_REASONS = [
    "driving too fast", "distracted driving", "following too closely", "does not yield",
    "running red light", "illegal lane change", "weather conditions", "road conditions", "vehicle malfunction",
    "animal crossing", "road rage", "wrong-way driving", "jaywalking", "cross the road illegally"
]

# ---------- File Organization Functions ----------
def create_project_structure(base_dir: str = "traffic_annotation") -> Dict[str, str]:
    """Create organized directory structure for the annotation project (fixed path, no timestamp)"""
    project_dir = base_dir  # fixed dir, no date
    
    paths = {
        "project_root": project_dir,
        "videos_dir": os.path.join(project_dir, "videos"),
        "annotations_dir": os.path.join(project_dir, "annotations"),
        # "yolo_results_dir": os.path.join(project_dir, "yolo_results"),
        "yolo_results_dir": os.path.join(project_dir, "detr_results"),
        "frames_cache_dir": os.path.join(project_dir, "frames_cache"),
        "detection_videos_dir": os.path.join(project_dir, "detection_videos"),
        "training_frames_dir": os.path.join(project_dir, "training_frames")
    }
    
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    
    return paths

def get_video_id(video_path: str) -> str:
    """Generate a unique video ID based on filename"""
    return Path(video_path).stem

def copy_video_to_project(video_path: str, project_paths: Dict[str, str]) -> str:
    """Deprecated: return original path directly (no copy, KISS)"""
    return video_path

# ---------- Video Scanning Functions ----------
def get_all_videos_from_directory(video_dir: str = "./videos") -> List[Dict[str, Any]]:
    """Scan the video directory and collect the info of all video files"""
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.flv', '.wmv'}
    videos = []
    
    if not os.path.exists(video_dir):
        return []
    
    for file_path in Path(video_dir).rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in video_extensions:
            # Get basic video info
            try:
                meta = read_video_meta(str(file_path))
                video_info = {
                    "path": str(file_path),
                    "name": file_path.stem,
                    "filename": file_path.name,
                    "size_mb": os.path.getsize(file_path) / (1024 * 1024),
                    **meta
                }
                videos.append(video_info)
            except Exception as e:
                print(f"Warning: Could not read video {file_path}: {e}")
    
    return sorted(videos, key=lambda x: x["name"])

# ---------- YOLO Results Management ----------
def load_yolo_results(video_id: str, project_paths: Dict[str, str]) -> Tuple[Dict[str, Any], bool]:
    """
    Load YOLO detection and tracking results from file if exists
    Returns: (yolo_data, success)
    """
    yolo_file = os.path.join(project_paths["yolo_results_dir"], f"{video_id}_detr_results.json")
    print(f"Loading YOLO results from: {yolo_file}")
    
    if not os.path.exists(yolo_file):
        return {}, False
    
    try:
        with open(yolo_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data, True
    except Exception as e:
        print(f"Error loading YOLO results: {e}")
        return {}, False

def trigger_yolo_processing(video_path: str, output_dir: str, 
                          confidence: float = 0.2, hz: float = 10.0,
                          enable_tracking: bool = True) -> Tuple[bool, str]:
    """
    Trigger YOLO processing by calling the external script
    Returns: (success, message)
    """
    try:
        # Build command for YOLO processing (KISS: hz only)
        cmd = [
            sys.executable, DETECTION_SCRIPT,
            video_path,
            "-o", output_dir,
            "-c", str(confidence),
            "--hz", str(hz),
            "--reid", "yolo11n-cls.pt"
        ]
        
        if not enable_tracking:
            cmd.append("--no-tracking")
        
        print(f"🔍 Running YOLO processing: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        
        if result.returncode == 0:
            return True, f"✅ YOLO processing completed successfully"
        else:
            return False, f"❌ YOLO processing failed: {result.stderr}"
            
    except subprocess.TimeoutExpired:
        return False, "❌ YOLO processing timed out (1 hour limit)"
    except Exception as e:
        return False, f"❌ Failed to run YOLO processing: {str(e)}"

def auto_process_video_with_yolo(video_info: Dict[str, Any], project_paths: Dict[str, str],
                               confidence: float = 0.5, hz: float = 10.0,
                               enable_tracking: bool = True) -> Tuple[Dict[str, Any], bool]:
    """
    Run YOLO detection on the video automatically; process on the spot if there is no precomputed result
    Returns: (yolo_data, success)
    """
    video_id = video_info["name"]
    
    # First try to load existing YOLO results
    yolo_results, exists = load_yolo_results(video_id, project_paths)
    
    if exists:
        print(f"✅ Found existing YOLO results for {video_id}")
        return yolo_results, True
    
    # If there is no existing result, trigger YOLO processing automatically
    print(f"🔄 No existing YOLO results found for {video_id}, processing now...")
    
    # Use the original video path directly (KISS: no copy)
    success, message = trigger_yolo_processing(
        video_info["path"],
        project_paths["yolo_results_dir"],
        confidence, hz, enable_tracking
    )
    
    if success:
        # Reload the processed results
        yolo_results, _ = load_yolo_results(video_id, project_paths)
        return yolo_results, True
    else:
        print(f"❌ YOLO processing failed for {video_id}: {message}")
        return {}, False

def convert_yolo_results_to_annotations(yolo_data: Dict[str, Any]) -> Tuple[Dict[int, List], Dict[str, Dict]]:
    """
    Convert YOLO results to annotation format
    Returns: (time_to_boxes, track_info)
    """
    time_to_boxes = {}
    track_info = {}
    
    # Process detections
    detections = yolo_data.get("detections", {})
    for time_str, frame_data in detections.items():
        time_ms = int(time_str)
        boxes = []
        
        for obj in frame_data.get("objects", []):
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            class_name = obj["class"]
            confidence = obj["confidence"]
            track_id = obj.get("track_id")
            
            # Create box label
            label = f"{class_name}"
            if track_id is not None:
                label += f" (T{track_id})"
            if confidence:
                label += f" {confidence:.2f}"
            
            boxes.append((x1, y1, x2, y2, label))
        
        if boxes:
            time_to_boxes[time_ms] = boxes
    
    # Process tracks
    tracks = yolo_data.get("tracks", {})
    for track_id, track_data in tracks.items():
        track_info[track_id] = {
            "class": track_data["class"],
            "duration_ms": track_data["last_seen_ms"] - track_data["first_seen_ms"],
            "total_detections": track_data["total_detections"],
            "trajectory_length": len(track_data["trajectory"])
        }
    
    return time_to_boxes, track_info

# ---------- Helper Functions ----------
def read_video_meta(path: str) -> Dict[str, Any]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_ms = int(frames / fps * 1000) if frames > 0 else 0
    cap.release()
    return dict(fps=fps, frames=frames, width=width, height=height, duration_ms=duration_ms)

def extract_frame(path: str, t_ms: int, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    
    # Get the total frame count and fps to stay within range
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_time_ms = int((total_frames - 1) / fps * 1000)
    
    # Clamp the time range
    safe_time_ms = max(0, min(t_ms, max_time_ms))
    
    ok = cap.set(cv2.CAP_PROP_POS_MSEC, safe_time_ms)
    if not ok:
        # If seeking by time fails, try seeking by frame index
        target_frame = int((safe_time_ms / 1000.0) * fps)
        target_frame = max(0, min(target_frame, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        # If reading fails, try reading the last frame
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise RuntimeError(f"Cannot read any frame from video")
    
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    out_path = os.path.join(out_dir, f"frame_{safe_time_ms}.png")
    cv2.imwrite(out_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return out_path

def ms_to_hms(ms: int) -> str:
    s = ms / 1000.0
    h = int(s // 3600); s -= h*3600
    m = int(s // 60); s -= m*60
    return f"{h:02d}:{m:02d}:{int(s):02d}.{int((s-int(s))*1000):03d}"

def ensure_list(value):
    """Normalize value to a list of strings. None -> [], str -> [str], list -> list"""
    if value is None:
        return []
    if isinstance(value, list):
        # filter out falsy values and stringify
        return [str(v) for v in value if v]
    return [str(value)]

# ---------- Gradio App ----------
def _parse_cli():
    ap = argparse.ArgumentParser(description="Traffic video annotation app")
    ap.add_argument("--base-dir", default="traffic_annotation", help="project directory (videos/, annotations/, detr_results/ ... are created inside)")
    ap.add_argument("--detector-weights", default="rtdetr-l.pt", help="detector weights passed to yolo_detection_tracking.py (ultralytics downloads rtdetr-l.pt automatically)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true", help="create a public Gradio share link")
    return ap.parse_known_args()[0]

CLI_ARGS = _parse_cli()
DETECTOR_WEIGHTS = CLI_ARGS.detector_weights
DETECTION_SCRIPT = str(Path(__file__).resolve().parent.parent / "detection" / "yolo_detection_tracking.py")
DEFAULT_PROJECT_PATHS = create_project_structure(CLI_ARGS.base_dir)

def flatten_events(events_dict):
    """Flatten the categorized events into a single list, keeping the category info"""
    flat_events = []
    for category, events in events_dict.items():
        for event in events:
            flat_events.append(f"{category}: {event}")
    return flat_events

# Build the flattened event list
FLAT_EVENTS = flatten_events(DEFAULT_EVENTS)

def check_annotation_status(vinfo, proj_paths) -> str:
    """Check the annotation completion status and return the status indicatorHTML"""
    if not vinfo:
        return "**No video loaded**"
    
    try:
        video_id = vinfo["video_id"]
        annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
        
        if not os.path.exists(annotation_file):
            return """
            <div style="text-align: center; padding: 10px; background-color: #f8f9fa; border-radius: 8px; margin: 10px 0;">
                <h4>📊 Annotation Status</h4>
                <div style="display: flex; justify-content: space-around; margin: 10px 0;">
                    <span style="color: #dc3545;">🔴 Events: Not started</span>
                    <span style="color: #dc3545;">🔴 Instances: Not started</span>
                    <span style="color: #dc3545;">🔴 Causes: Not started</span>
                    <span style="color: #dc3545;">🔴 Relations: Not started</span>
                </div>
            </div>
            """
        
        data = safe_read_annotation(annotation_file, vinfo, "driving")
        
        # Check the completion status of each annotation type
        events_status = "🟢" if data.get("events") and len(data["events"]) > 0 else "🔴"
        instances_status = "🟢" if data.get("instances") and len(data["instances"]) > 0 else "🔴"
        causes_status = "🟢" if data.get("causes") and len(data["causes"]) > 0 else "🔴"
        relations_status = "🟢" if data.get("relations") and len(data["relations"]) > 0 else "🔴"
        
        # Compute the completion level
        completed = sum([1 for status in [events_status, instances_status, causes_status, relations_status] if "🟢" in status])
        total = 4
        completion_rate = (completed / total) * 100
        
        # Pick the color by completion level
        if completion_rate == 100:
            header_color = "#28a745"  # green
            header_icon = "✅"
        elif completion_rate >= 50:
            header_color = "#ffc107"  # yellow
            header_icon = "⚠️"
        else:
            header_color = "#dc3545"  # red
            header_icon = "❌"
        
        return f"""
        <div style="text-align: center; padding: 10px; background-color: #f8f9fa; border-radius: 8px; margin: 10px 0; border-left: 4px solid {header_color};">
            <h4 style="color: {header_color}; margin: 0 0 10px 0;">{header_icon} Annotation Status ({completion_rate:.0f}% Complete)</h4>
            <div style="display: flex; justify-content: space-around; margin: 10px 0; flex-wrap: wrap;">
                <span style="color: {'#28a745' if '🟢' in events_status else '#dc3545'}; font-weight: bold;">{events_status} Events: {len(data.get('events', []))}</span>
                <span style="color: {'#28a745' if '🟢' in instances_status else '#dc3545'}; font-weight: bold;">{instances_status} Instances: {len(data.get('instances', []))}</span>
                <span style="color: {'#28a745' if '🟢' in causes_status else '#dc3545'}; font-weight: bold;">{causes_status} Causes: {len(data.get('causes', []))}</span>
                <span style="color: {'#28a745' if '🟢' in relations_status else '#dc3545'}; font-weight: bold;">{relations_status} Relations: {len(data.get('relations', []))}</span>
            </div>
        </div>
        """
        
    except Exception as e:
        return f"**Error checking status: {e}**"

with gr.Blocks(title="Traffic Video Annotation Tool - Auto") as demo:
    gr.Markdown("## Traffic Video Annotation Tool - Auto Version")
    gr.Markdown("### Automatically loads videos from ./videos directory and processes with YOLO")
    gr.Markdown(f"**Project Directory**: `{DEFAULT_PROJECT_PATHS['project_root']}`")
    
    # Annotation status indicator
    annotation_status_display = gr.HTML(value="**No video loaded**", label="Annotation Status")

    # Global states
    project_paths = gr.State(value=DEFAULT_PROJECT_PATHS)
    video_info = gr.State(value=None)
    video_list_state = gr.State(value=[])
    events_state = gr.State(value=[])
    instances_state = gr.State(value=[])
    time_to_boxes = gr.State(value={})
    box_attrs_state = gr.State(value={})
    yolo_data = gr.State(value={})
    track_info = gr.State(value={})
    video_detection_stats = gr.State(value={})  # Video-level detection statistics
    current_event_start = gr.State(value=None)
    current_event_end = gr.State(value=None)
    all_events = gr.State(value=[])  # Store all events of the current video

    event_pool = gr.State(value=FLAT_EVENTS)  # Use the flattened event list
    class_pool = gr.State(value=list(DEFAULT_CLASSES))
    color_pool = gr.State(value=list(DEFAULT_COLORS))
    motion_pool = gr.State(value=list(DEFAULT_MOTIONS))

    selected_object_track = gr.State(value=None)  # Selected object track
    object_annotations = gr.State(value={})       # Object annotation data
    training_frames_dir = gr.State(value=DEFAULT_PROJECT_PATHS["training_frames_dir"])  # Directory for saved training frames
    
    # Relationship annotation states
    relationships_state = gr.State(value=[])      # Store the relation annotation data
    temporal_relations_pool = gr.State(value=list(DEFAULT_TEMPORAL_RELATIONS))
    spatial_relations_pool = gr.State(value=list(DEFAULT_SPATIAL_RELATIONS))
    
    # causal annotation states
    causals_state = gr.State(value=[])           # Store the causal annotation data
    causal_reasons_pool = gr.State(value=list(DEFAULT_cause_REASONS))
    
    # Virtual video selector state for compatibility
    video_selector = gr.State(value=None)

    # Video selection section
    with gr.Group():
        gr.Markdown("### Video Selection")
        with gr.Row():
            scan_videos_btn = gr.Button("🔍 Scan Videos", variant="primary")
            view_dd = gr.Dropdown(choices=["roadside", "driving"], value="driving", label="View")

        # Video classification dropdowns
        with gr.Row():
            annotated_videos_dd = gr.Dropdown(
                label="📋 Annotated Videos (annotated) - 0",
                choices=[],
                value=None,
                interactive=True,
                info="Videos with annotation files and events"
            )
            unannotated_videos_dd = gr.Dropdown(
                label="❌ Unannotated Videos (unannotated) - 0",
                choices=[],
                value=None,
                interactive=True,
                info="Videos without annotation files"
            )
            empty_annotation_videos_dd = gr.Dropdown(
                label="📄 Empty Annotations (empty) - 0",
                choices=[],
                value=None,
                interactive=True,
                info="Videos with annotation files but no events"
            )

        # Annotation preview for annotated videos - REMOVED
        # with gr.Group(visible=False) as annotation_preview_group:
        #     gr.Markdown("#### 📋 Annotation Preview")
        #     annotation_preview_display = gr.JSON(
        #         label="Current Video Annotation Details",
        #         value={},
        #         show_label=True
        #     )

        with gr.Row():
            scan_status = gr.Markdown("**Status**: Click 'Scan Videos' to start")

    # Video player and frame section
    with gr.Group():
        gr.Markdown("### Video Player & Frame Navigation")
        with gr.Row():
            with gr.Column(scale=0.85):
                video_player = gr.Video(
                    label="Video Player",
                    interactive=False,
                    show_download_button=False,
                    autoplay=True  # autoplay added
                )
            with gr.Column(scale=0.85):
                current_frame = gr.Image(
                    label="Current Frame",
                    interactive=False
                )

    # Timeline navigation
    with gr.Group():
        gr.Markdown("### Timeline Navigation")
        with gr.Row():
            time_slider = gr.Slider(0, 1000, value=0, step=100, label="Timeline (ms)")
            # Removed these two buttons:
            # mark_start = gr.Button("Mark Start")
            # mark_end = gr.Button("Mark End")
        
        with gr.Row():
            cur_time_md = gr.Markdown("**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>0.0s / 0.0s</span>")
            # Removed these two displays:
            # start_md = gr.Markdown("**Start**: <span style='color: #28a745;'>Not set</span>")
            # end_md = gr.Markdown("**End**: <span style='color: #dc3545;'>Not set</span>")
        
        # Removed these two lines:
        # start_state = gr.State(value=None)
        # end_state = gr.State(value=None)

    # Event annotation - KISSsimplified version
    with gr.Group():
        gr.Markdown("### Event Annotation")
        
        with gr.Row():
            event_category_dd = gr.Dropdown(
                label="Event Category",
                choices=list(DEFAULT_EVENTS.keys()),
                value=None,
                interactive=True
            )
            event_type_dd = gr.Dropdown(
                label="Event Type", 
                choices=[],
                value=None,
                interactive=True
            )
        
        with gr.Row():
            custom_event_tb = gr.Textbox(
                label="Or Custom Event", 
                placeholder="Type custom event name",
                interactive=True
            )
        
        with gr.Row():
            current_start_md = gr.Markdown("**Start**: Not marked")
            current_end_md = gr.Markdown("**End**: Not marked")
        
        with gr.Row():
            mark_event_start_btn = gr.Button("🟢 Mark Event Start", variant="secondary")
            mark_event_end_btn = gr.Button("🔴 Mark Event End", variant="secondary")
            confirm_event_btn = gr.Button("✅ Confirm Event", variant="primary")
        
        # List of recorded events
        with gr.Group():
            gr.Markdown("#### Recorded Events")
            events_table = gr.Dataframe(
                headers=["Event", "Start", "End", "Duration"],
                value=[],
                interactive=False,
                label="All Events for This Video"
            )
            
            with gr.Row():
                clear_all_events_btn = gr.Button("🗑️ Clear All Events", variant="secondary")

    # YOLO Detection Results - Video + object selection and annotation
    with gr.Group():
        gr.Markdown("### YOLO Detection & Tracking Results")
        
        # Row 1: Show only the detection video (one full row)
        with gr.Row():
            detection_video = gr.Video(
                label="Video with YOLO Detections & Tracking",
                interactive=False,
                show_download_button=True
            )

        # Row 2: Left: "Select Object to Annotate", right:“Annotate Selected Object”
        with gr.Row():
            # Left column: object selection
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("#### Select Object to Annotate")
                    object_selector = gr.Dropdown(
                        label="Select Object Track",
                        choices=[],
                        value=None,
                        interactive=True,
                        info="Choose an object track to annotate"
                    )
                    with gr.Row():
                        object_crop_1 = gr.Image(label="Object Crop 1", interactive=False, show_label=True)
                        object_crop_2 = gr.Image(label="Object Crop 2", interactive=False, show_label=True)
                        object_crop_3 = gr.Image(label="Object Crop 3", interactive=False, show_label=True)

            # Right column: object annotation
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("#### Annotate Selected Object")
                    ego_checkbox = gr.Checkbox(
                        label="Annotate Ego Vehicle",
                        value=False,
                        info="Tick to annotate the ego vehicle (no track needed)."
                    )
                    with gr.Row():
                        object_class = gr.Dropdown(
                            label="Object Class",
                            choices=DEFAULT_CLASSES + ["Custom"],
                            value=None,
                            interactive=True
                        )
                        object_color = gr.Dropdown(
                            label="Object Color",
                            choices=DEFAULT_COLORS + ["Custom"],
                            value=None,
                            interactive=True
                        )
                        object_motion = gr.Dropdown(
                            label="Object Motion",
                            choices=DEFAULT_MOTIONS + ["Custom"],
                            value=None,
                            interactive=True
                        )
                    # Custom inputs for class/color/motion
                    with gr.Row():
                        custom_class_tb = gr.Textbox(
                            label="Custom Class",
                            placeholder="Enter custom class",
                            visible=False
                        )
                        custom_color_tb = gr.Textbox(
                            label="Custom Color",
                            placeholder="Enter custom color",
                            visible=False
                        )
                        custom_motion_tb = gr.Textbox(
                            label="Custom Motion",
                            placeholder="Enter custom motion",
                            visible=False
                        )
                    object_notes = gr.Textbox(
                        label="Additional Notes",
                        placeholder="Add any additional observations about this object...",
                        lines=3,
                        interactive=True
                    )
                    manual_section = gr.Group(visible=False)
                    with manual_section:
                        gr.Markdown("Enter manual annotation when no detection/track exists")
                        with gr.Row():
                            manual_time_ms = gr.Number(
                                label="Frame time (ms)",
                                value=0,
                                precision=0
                            )
                        with gr.Row():
                            manual_x1 = gr.Number(label="x1", value=0, precision=0)
                            manual_y1 = gr.Number(label="y1", value=0, precision=0)
                            manual_x2 = gr.Number(label="x2", value=0, precision=0)
                            manual_y2 = gr.Number(label="y2", value=0, precision=0)
                        preview_manual_btn = gr.Button("👁 Preview Manual Box", variant="secondary")
                        manual_preview = gr.Image(label="Manual Box Preview", interactive=False)
                    save_object_annotation_btn = gr.Button(
                        "💾 Save Object Annotation", 
                        variant="primary"
                    )
                    clear_instances_btn = gr.Button(
                        "🧹 Clear All Object Annotations",
                        variant="secondary"
                    )
                # The bottom shows only annotated objects (statistics and summary hidden)
                with gr.Row():
                    video_stats_display = gr.JSON(
                        label="Overall Video Statistics", 
                        value={},
                        visible=False
                    )
                    track_summary_table = gr.Dataframe(
                        headers=["Track ID", "Class", "Duration (s)", "Total Detections", "Avg Confidence"],
                        value=[],
                        label="Object Tracks Summary",
                        interactive=True,
                        visible=False
                    )
                    annotated_objects_display = gr.Markdown(
                        label="Annotated Objects",
                        value="**No annotated objects**"
                    )

        # Row 3: Causal Annotation and Object Relationship Annotation side by side in one row
        with gr.Row():
            # Left: Causal Annotation
            with gr.Column(scale=1):
                gr.Markdown("#### Causal Annotation")
                gr.Markdown("💡 **Purpose**: Annotate the causes of traffic accidents and events")
                causal_event_dd = gr.Dropdown(
                    label="Select Event",
                    choices=[],
                    value=None,
                    interactive=True,
                    info="Choose an event to annotate its cause"
                )
                causal_instance_dd = gr.Dropdown(
                    label="Caused by Instance (Optional)",
                    choices=[],
                    value=None,
                    interactive=True,
                    info="Optionally select which object/instance caused this"
                )
                causal_reason_dd = gr.Dropdown(
                    label="Causal Reasons",
                    choices=DEFAULT_cause_REASONS + ["Custom"],
                    value=[],
                    multiselect=True,
                    interactive=True,
                    info="Select one or more causal reasons"
                )
                custom_causal_tb = gr.Textbox(
                    label="Custom Causal Reason",
                    placeholder="Enter custom causal reason",
                    interactive=True,
                    visible=False
                )
                causal_notes_tb = gr.Textbox(
                    label="Causal Notes",
                    placeholder="Additional context or description...",
                    lines=2,
                    interactive=True
                )
                with gr.Row():
                    save_causal_btn = gr.Button(
                        "💾 Save Causal Annotation",
                        variant="primary"
                    )
                    clear_causals_btn = gr.Button(
                        "🧹 Clear All Causals",
                        variant="secondary"
                    )
                causals_display = gr.Dataframe(
                    headers=["Event", "Caused By", "Causal Reasons", "Notes"],
                    value=[],
                    interactive=False,
                    label="Recorded Causal Annotations"
                )

            # Right: Relationship Annotation
            with gr.Column(scale=1):
                gr.Markdown("#### Object Relationship Annotation")
                gr.Markdown("💡 **Purpose**: Annotate spatial and temporal relationships between objects")
                with gr.Row():
                    subject_object_dd = gr.Dropdown(
                        label="Subject Object (A)",
                        choices=[],
                        value=None,
                        interactive=True,
                        info="Select the subject object in the relationship 'A [relation] B'"
                    )
                    object_object_dd = gr.Dropdown(
                        label="Object (B)",
                        choices=[],
                        value=None,
                        interactive=True,
                        info="Select the object in the relationship 'A [relation] B'"
                    )
                with gr.Row():
                    temporal_relation_dd = gr.Dropdown(
                        label="Temporal Relation",
                        choices=DEFAULT_TEMPORAL_RELATIONS + ["Custom"],
                        value=[],
                        multiselect=True,
                        interactive=True,
                        info="Select one or more temporal relations"
                    )
                    spatial_relation_dd = gr.Dropdown(
                        label="Spatial Relation",
                        choices=DEFAULT_SPATIAL_RELATIONS + ["Custom"],
                        value=[],
                        multiselect=True,
                        interactive=True,
                        info="Select one or more spatial relations"
                    )
                with gr.Row():
                    custom_temporal_tb = gr.Textbox(
                        label="Custom Temporal Relation",
                        placeholder="Enter custom temporal relation",
                        interactive=True,
                        visible=False
                    )
                    custom_spatial_tb = gr.Textbox(
                        label="Custom Spatial Relation", 
                        placeholder="Enter custom spatial relation",
                        interactive=True,
                        visible=False
                    )
                with gr.Row():
                    relationship_notes_tb = gr.Textbox(
                        label="Relationship Notes",
                        placeholder="Additional context or description of the relationship...",
                        lines=2,
                        interactive=True
                    )
                with gr.Row():
                    save_relationship_btn = gr.Button(
                        "💾 Save Relationship",
                        variant="primary"
                    )
                    clear_relationships_btn = gr.Button(
                        "🧹 Clear All Relationships",
                        variant="secondary"
                    )
                relationships_display = gr.Dataframe(
                    headers=["Subject", "Temporal Relation", "Spatial Relation", "Object", "Notes"],
                    value=[],
                    interactive=False,
                    label="Recorded Relationships"
                )

    # Save section
    with gr.Group():
        gr.Markdown("### Save Results")
        with gr.Row():
            save_btn = gr.Button("💾 Save Annotation Data", variant="primary", size="lg")
        save_status = gr.Markdown("")
        
        # Save Frame for Training - new feature
        with gr.Group():
            gr.Markdown("#### Save Frame for Training")
            gr.Markdown("💡 **Purpose**: Save current frame when YOLO detection results are poor for later model training")
            
            with gr.Row():
                save_frame_btn = gr.Button("📸 Save Current Frame", variant="secondary")
            
            with gr.Row():
                frame_save_status = gr.Markdown("**Status**: Ready to save frames")

    # ---------- Video Classification Functions ----------
    
    def classify_videos_by_annotation_status(videos, proj_paths):
        """
        Classify videos by annotation status
        Returns: (annotated_videos, unannotated_videos, empty_annotation_videos)
        """
        annotated = []      # annotation file exists and hasevents
        unannotated = []    # no annotation file
        empty_annotation = [] # annotation file exists but has noevents
        
        for video in videos:
            video_id = video["name"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if not os.path.exists(annotation_file):
                # no annotation file
                unannotated.append(video)
            else:
                # annotation file exists, check whether it hasevents
                try:
                    data = safe_read_annotation(annotation_file, {"video_id": video_id, "video_path": video.get("path", "")}, "driving")
                    events = data.get("events", [])
                    
                    if events:
                        # hasevents
                        annotated.append(video)
                    else:
                        # noevents
                        empty_annotation.append(video)
                        
                except Exception as e:
                    print(f"Error reading annotation file {annotation_file}: {e}")
                    # corrupted file, classify as empty annotation
                    empty_annotation.append(video)
        
        return annotated, unannotated, empty_annotation

    # ---------- Annotation Preview Functions ----------
    
    def load_annotation_preview(selected_video, videos, proj_paths):
        """Load the annotation preview of the selected video"""
        if not selected_video or not videos:
            return gr.Group(visible=False), {}
        
        # Find the selected video
        video_info = None
        for v in videos:
            if f"{v['name']} ({v['size_mb']:.1f}MB)" == selected_video:
                video_info = v
                break
        
        if not video_info:
            return gr.Group(visible=False), {}
        
        video_id = video_info["name"]
        annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
        
        if not os.path.exists(annotation_file):
            return gr.Group(visible=False), {}
        
        try:
            data = safe_read_annotation(annotation_file, {"video_id": video_id, "video_path": video_info.get("path", "")}, "driving")
            
            # Format the preview data
            preview_data = {
                "video_info": {
                    "video_id": data.get("annotation_metadata", {}).get("video_id", "N/A"),
                    "view": data.get("annotation_metadata", {}).get("annotator_info", {}).get("view", "N/A"),
                    "last_updated": data.get("annotation_metadata", {}).get("last_updated", "N/A")
                },
                "video_meta": data.get("video", {}).get("meta", {}),
                "events_count": len(data.get("events", [])),
                "events": data.get("events", []),
                "instances_count": len(data.get("instances", [])),
                "instances": data.get("instances", [])
            }
            
            return gr.Group(visible=True), preview_data
            
        except Exception as e:
            print(f"Error loading annotation preview: {e}")
            return gr.Group(visible=False), {}

    # ---------- Event Handlers ----------

    def scan_and_load_videos(proj_paths):
        """Scan the video directory and load all videos"""
        videos = get_all_videos_from_directory(proj_paths["videos_dir"])
        
        if not videos:
            return (
                [],  # video_list_state
                None,  # video_selector (state only)
                "❌ No videos found in ./videos directory",  # scan_status
                gr.Dropdown(label="📋 Annotated Videos (annotated) - 0", choices=[], value=None),  # annotated_videos_dd
                gr.Dropdown(label="❌ Unannotated Videos (unannotated) - 0", choices=[], value=None),  # unannotated_videos_dd
                gr.Dropdown(label="📄 Empty Annotations (empty) - 0", choices=[], value=None),  # empty_annotation_videos_dd
            )
        
        # Classify videos
        annotated_videos, unannotated_videos, empty_annotation_videos = classify_videos_by_annotation_status(videos, proj_paths)
        
        # Prepare the dropdown choices
        all_choices = [f"{v['name']} ({v['size_mb']:.1f}MB)" for v in videos]
        annotated_choices = [f"{v['name']} ({v['size_mb']:.1f}MB)" for v in annotated_videos]
        unannotated_choices = [f"{v['name']} ({v['size_mb']:.1f}MB)" for v in unannotated_videos]
        empty_annotation_choices = [f"{v['name']} ({v['size_mb']:.1f}MB)" for v in empty_annotation_videos]
        
        # Build the status message
        status_msg = (f"✅ Found {len(videos)} videos total\n"
                     f"📋 Annotated: {len(annotated_videos)} | "
                     f"❌ Unannotated: {len(unannotated_videos)} | "
                     f"📄 Empty annotations: {len(empty_annotation_videos)}")
        
        return (
            videos,  # video_list_state
            all_choices[0] if all_choices else None,  # video_selector (state only)
            status_msg,  # scan_status
            gr.Dropdown(
                label=f"📋 Annotated Videos (annotated) - {len(annotated_videos)}",
                choices=annotated_choices, 
                value=None
            ),  # annotated_videos_dd
            gr.Dropdown(
                label=f"❌ Unannotated Videos (unannotated) - {len(unannotated_videos)}",
                choices=unannotated_choices, 
                value=None
            ),  # unannotated_videos_dd
            gr.Dropdown(
                label=f"📄 Empty Annotations (empty) - {len(empty_annotation_videos)}",
                choices=empty_annotation_choices, 
                value=None
            ),  # empty_annotation_videos_dd
        )

    def on_video_selection(selected_video, videos, proj_paths, view):
        """On video selection: autoplay, run YOLO and show the first frame"""
        if not selected_video or not videos:
            return None, None, None, gr.Slider(minimum=0, maximum=1000, value=0), "No video selected", "**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>0.0s / 0.0s</span>", {}, {}, [], None, []
        
        # Find the selected video
        video_info = None
        for v in videos:
            if f"{v['name']} ({v['size_mb']:.1f}MB)" == selected_video:
                video_info = v
                break
        
        if not video_info:
            return None, None, None, gr.Slider(minimum=0, maximum=1000, value=0), "Video not found", "**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>0.0s / 0.0s</span>", {}, {}, [], None, []
        
        # Use the original video path directly (no copy)
        info = {"video_path": video_info["path"], "video_id": video_info["name"], **video_info}
        
        # Auto-save basic info
        auto_save_basic_info(info, view, proj_paths)
        
        # Check and process YOLO results
        yolo_data = {}
        video_stats = {}
        try:
            video_id = info["video_id"]
            yolo_results_file = os.path.join(proj_paths["yolo_results_dir"], f"{video_id}_detr_results.json")
            
            if not os.path.exists(yolo_results_file):
                # Process automaticallyYOLO
                print(f"🔄 Processing YOLO for video: {info['video_id']}")
                yolo_data = process_video_yolo(info["video_path"], proj_paths)
                video_stats = calculate_video_stats(yolo_data) if yolo_data else {}
            else:
                # Load existing results
                with open(yolo_results_file, "r", encoding="utf-8") as f:
                    yolo_data = json.load(f)
                video_stats = calculate_video_stats(yolo_data) if yolo_data else {}
                print(f"✅ Loaded existing YOLO results for: {info['video_id']}")
                
        except Exception as e:
            print(f"❌ YOLO processing failed: {e}")
            yolo_data = {}
            video_stats = {"error": str(e)}
        
        # Extract the first frame
        try:
            frames_dir = proj_paths["frames_cache_dir"]
            first_frame = extract_frame(info["video_path"], 0, frames_dir)
        except:
            first_frame = None
        
        # Initialize the timeline display
        total_seconds = info["duration_ms"] / 1000.0
        initial_time_display = f"**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>0.0s / {total_seconds:.1f}s</span>"
        
        # Load existing event annotations
        existing_events = load_existing_events(info, proj_paths)
        
        # Generate the detection video
        detection_video_path = None
        if yolo_data:
            detection_video_path = generate_detection_video(info["video_path"], yolo_data, proj_paths["detection_videos_dir"])

        # Build the track summary table data
        track_summary_data = []
        if yolo_data:
            track_summary_data = generate_track_summary_table(yolo_data)

        return (
            info,  # video_info
            video_info["path"],  # video_player
            first_frame,  # current_frame
            gr.Slider(minimum=0, maximum=info["duration_ms"], value=0, step=100),  # time_slider
            f"✅ Video loaded and processed: **{video_info['name']}**",  # scan_status
            initial_time_display,  # cur_time_md
            yolo_data,  # yolo_data state
            video_stats,  # video_stats_display
            existing_events,  # events_table
            detection_video_path,  # detection_video
            track_summary_data  # track_summary_table
        )

    def auto_save_basic_info(vinfo, view, proj_paths):
        """Auto-save basic video info"""
        if vinfo is None:
            return
        
        video_id = vinfo["video_id"]
        annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
        
        # If the file already exists, update the view info
        if os.path.exists(annotation_file):
            try:
                data = safe_read_annotation(annotation_file, vinfo, "driving")
                data["annotation_metadata"]["annotator_info"]["view"] = view
                data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
            except Exception:
                data = create_basic_annotation_data(vinfo, "driving")
        else:
            data = create_basic_annotation_data(vinfo, "driving")
        
        atomic_write_json(annotation_file, data)

    def process_video_yolo(video_path, proj_paths):
        """Run YOLO detection and tracking on the video"""
        import subprocess
        
        try:
            # Call the YOLO processing script (KISS: fixed hz=10)
            cmd = [
                sys.executable, DETECTION_SCRIPT,
                video_path,
                "-o", proj_paths["yolo_results_dir"],
                "-m", DETECTOR_WEIGHTS,
                "-c", "0.2",
                "--hz", "10",
                "--reid", "yolo11n-cls.pt"
            ]
            
            print(f"🔄 Running YOLO command: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode != 0:
                print(f"❌ YOLO processing failed: {result.stderr}")
                return {}
            
            # Load the results
            video_id = Path(video_path).stem
            yolo_results_file = os.path.join(proj_paths["yolo_results_dir"], f"{video_id}_detr_results.json")
            
            if os.path.exists(yolo_results_file):
                with open(yolo_results_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            else:
                return {}
                
        except subprocess.TimeoutExpired:
            print("❌ YOLO processing timed out")
            return {}
        except Exception as e:
            print(f"❌ YOLO processing error: {e}")
            return {}
    
    def calculate_video_stats(yolo_data, confidence_threshold=0.5):
        """Compute detection statistics for the whole video"""
        if not yolo_data or "detections" not in yolo_data:
            return {}
        
        detections = yolo_data["detections"]
        tracks = yolo_data.get("tracks", {})
        
        # Statistics
        total_detections = 0
        class_counts = {}
        confidence_scores = []
        detection_frames = len(detections)
        
        for time_str, frame_data in detections.items():
            objects = frame_data.get("objects", [])
            filtered_objects = [obj for obj in objects if obj.get("confidence", 0) >= confidence_threshold]
            
            total_detections += len(filtered_objects)
            
            for obj in filtered_objects:
                class_name = obj["class"]
                confidence = obj["confidence"]
                
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                confidence_scores.append(confidence)
        
        # Tracking statistics
        valid_tracks = 0
        track_durations = []
        
        for track_id, track_data in tracks.items():
            # Check whether the track has enough high-confidence detections
            valid_confidences = [point["confidence"] for point in track_data.get("trajectory", []) 
                               if point["confidence"] >= confidence_threshold]
            
            if valid_confidences:
                valid_tracks += 1
                duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
                track_durations.append(duration_s)
        
        return {
            "total_detection_frames": detection_frames,
            "total_valid_detections": total_detections,
            "average_confidence": sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0,
            "class_distribution": class_counts,
            "total_tracks": valid_tracks,
            "average_track_duration": sum(track_durations) / len(track_durations) if track_durations else 0,
            "confidence_threshold": confidence_threshold
        }

    def generate_track_summary_table(yolo_data, confidence_threshold=0.5):
        """Build the tracking summary table data"""
        if not yolo_data or "tracks" not in yolo_data:
            return []
        
        tracks = yolo_data["tracks"]
        track_summary_data = []
        
        for track_id, track_data in tracks.items():
            duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
            
            # Compute the mean confidence
            confidences = [point["confidence"] for point in track_data.get("trajectory", [])]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            # Show only tracks that meet the confidence threshold
            valid_detections = [c for c in confidences if c >= confidence_threshold]
            if valid_detections:
                track_summary_data.append([
                    track_id,
                    track_data["class"],
                    f"{duration_s:.1f}",
                    len(valid_detections),
                    f"{avg_confidence:.3f}"
                ])
        
        return track_summary_data

    def generate_detection_video(video_path, yolo_data, output_dir):
        """Generate a video with YOLO detection and tracking results"""
        import cv2
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Create the output video
            video_id = Path(video_path).stem
            output_video_path = os.path.join(output_dir, f"{video_id}_with_detections.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
            
            # Process each frame
            frame_count = 0
            detections = yolo_data.get("detections", {})
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                current_time_ms = int((frame_count / fps) * 1000)
                
                # Find the nearest detection result
                closest_time = min(detections.keys(), 
                                 key=lambda x: abs(int(x) - current_time_ms), 
                                 default=None)
                
                if closest_time and abs(int(closest_time) - current_time_ms) < 2000:
                    frame_data = detections[closest_time]
                    objects = frame_data.get("objects", [])
                    
                    # Draw detection boxes (high contrast: black outer border + colored inner border)
                    for obj in objects:
                        if obj.get("confidence", 0) >= 0.5:  # default threshold
                            x1, y1, x2, y2 = obj["bbox_xyxy"]
                            class_name = obj["class"]
                            confidence = obj["confidence"]
                            track_id = obj.get("track_id")
                            
                            # High-visibility colors (BGR): avoid pure yellow/blue, which are hard to tell apart
                            colors = {
                                "car": (0, 165, 255),        # orange
                                "truck": (255, 0, 255),      # magenta
                                "bus": (0, 0, 255),          # red
                                "motorcycle": (0, 255, 0),   # green
                                "bicycle": (255, 255, 0),    # cyan
                                "pedestrian": (255, 255, 255) # white
                            }
                            color = colors.get(class_name, (0, 215, 255))  # default gold
                            
                            # Draw the outer black border first to increase contrast
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 5)
                            # Then draw the inner colored border
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                            
                            # Draw the label (white text on black, for readability)
                            label = f"{class_name} {confidence:.2f}"
                            if track_id is not None:
                                label += f" T{track_id}"
                            
                            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                            bg_top_left = (int(x1), int(y1) - label_size[1] - 10)
                            bg_bottom_right = (int(x1) + label_size[0] + 6, int(y1))
                            cv2.rectangle(frame, bg_top_left, bg_bottom_right, (0, 0, 0), -1)
                            cv2.putText(frame, label, (int(x1) + 3, int(y1) - 5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                
                out.write(frame)
                frame_count += 1
            
            cap.release()
            out.release()
            
            return output_video_path
            
        except Exception as e:
            print(f"Error generating detection video: {e}")
            return None

    def load_existing_events(vinfo, proj_paths):
        """Load existing event annotations"""
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                events = data.get("events", [])
                events_table = []
                
                for event in events:
                    start_s = event["start_ms"] / 1000.0
                    end_s = event["end_ms"] / 1000.0
                    duration_s = (event["end_ms"] - event["start_ms"]) / 1000.0
                    
                    events_table.append([
                        event["event_name"],
                        f"{start_s:.1f}s",
                        f"{end_s:.1f}s",
                        f"{duration_s:.1f}s"
                    ])
                
                return events_table
            else:
                return []
                
        except Exception as e:
            print(f"Error loading events: {e}")
            return []

    def create_basic_annotation_data(vinfo, view):
        """Create the basic annotation data structure"""
        return {
            "annotation_metadata": {
                "video_id": vinfo["video_id"],
                "annotation_timestamp": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "annotator_info": {
                    "view": view
                }
            },
            "video": {
                "video_id": vinfo["video_id"],
                "video_path": vinfo["video_path"],
                "meta": {k: vinfo[k] for k in ["fps","frames","width","height","duration_ms"] if k in vinfo}
            },
            "events": [],
            "instances": [],
            "relations": [],
            "causes": []
        }

    def atomic_write_json(target_path: str, data: dict) -> None:
        """Atomic JSON write: write to tmp, then os.replace, to avoid zero-byte files"""
        try:
            base_dir = os.path.dirname(target_path)
            tmp_path = f"{target_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        except Exception:
            # Fall back to a plain write (avoid raising exceptions that interrupt the UI)
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def safe_read_annotation(annotation_file: str, vinfo: dict, view: str = "driving") -> dict:
        """Safely read the annotation file: if empty/corrupted, back up the original and rebuild a minimal structure (no information lost)"""
        existing_data = None
        try:
            if os.path.exists(annotation_file) and os.path.getsize(annotation_file) > 0:
                with open(annotation_file, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                    return existing_data
        except Exception as e:
            # Back up the corrupted file
            try:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                bak_path = f"{annotation_file}.corrupt_{ts}.bak"
                try:
                    with open(annotation_file, "rb") as rf, open(bak_path, "wb") as wf:
                        wf.write(rf.read())
                except Exception:
                    pass
            except Exception:
                pass
        
        # File missing/empty/unparsable: rebuild a minimal structure
        data = create_basic_annotation_data(vinfo, view)
        
        # If there was previous data, try to restore the important annotations
        if existing_data:
            # Keep the existing instances, relations, causes, etc.
            if "instances" in existing_data:
                data["instances"] = existing_data["instances"]
            if "relations" in existing_data:
                data["relations"] = existing_data["relations"]
            if "causes" in existing_data:
                data["causes"] = existing_data["causes"]
            if "events" in existing_data:
                data["events"] = existing_data["events"]
            # Keep the old object_annotations in case of migration
            if "object_annotations" in existing_data:
                data["object_annotations"] = existing_data["object_annotations"]
        
        try:
            atomic_write_json(annotation_file, data)
        except Exception:
            pass
        return data

    def mark_event_start(current_time_ms):
        """Mark the start time of the current event"""
        if current_time_ms is None:
            return None, "**Start**: Please seek to a time first"
        
        start_s = current_time_ms / 1000.0
        return current_time_ms, f"**Start**: <span style='color: #28a745; font-weight: bold;'>{start_s:.1f}s</span>"

    def mark_event_end(current_time_ms):
        """Mark the end time of the current event"""
        if current_time_ms is None:
            return None, "**End**: Please seek to a time first"
        
        end_s = current_time_ms / 1000.0
        return current_time_ms, f"**End**: <span style='color: #dc3545; font-weight: bold;'>{end_s:.1f}s</span>"

    def confirm_current_event(category, event_type, custom_event, start_ms, end_ms, all_events_list, vinfo, proj_paths):
        """Confirm the current event and add it to the list"""
        
        # Determine the event name
        if custom_event and custom_event.strip():
            final_event = custom_event.strip()
        elif category and event_type:
            final_event = f"{category}: {event_type}"
        elif event_type:
            final_event = event_type
        else:
            return all_events_list, "⚠️ Please select or enter an event type", "**Start**: Not marked", "**End**: Not marked"
        
        if start_ms is None or end_ms is None:
            return all_events_list, "⚠️ Please mark both start and end times", "**Start**: Not marked", "**End**: Not marked"
        
        # Make sure the times are in order
        if start_ms > end_ms:
            start_ms, end_ms = end_ms, start_ms
        
        duration_s = (end_ms - start_ms) / 1000.0
        start_s = start_ms / 1000.0
        end_s = end_ms / 1000.0
        
        # Create a new event record
        new_event = [
            final_event,
            f"{start_s:.1f}s",
            f"{end_s:.1f}s", 
            f"{duration_s:.1f}s"
        ]
        
        updated_events = all_events_list + [new_event]
        
        # Auto-save to file
        if vinfo:
            save_event_to_annotation(vinfo, final_event, start_ms, end_ms, proj_paths)
        
        # Reset the current event marks
        status_msg = f"✅ Event '{final_event}' added! Ready for next event."
        
        return (
            updated_events,           # this updates events_table
            status_msg,              # this updates scan_status  
            "**Start**: Not marked", # this updates current_start_md
            "**End**: Not marked"    # this updates current_end_md
        )

    def reset_current_event():
        """Reset the current event marks"""
        return (
            None,  # current_event_start
            None,  # current_event_end
            "**Start**: Not marked",  # current_start_md
            "**End**: Not marked"     # current_end_md
        )

    def clear_all_events(vinfo, proj_paths):
        """Clear all events"""
        if vinfo:
            # Clear the event records in the file
            try:
                video_id = vinfo["video_id"]
                annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
                
                if os.path.exists(annotation_file):
                    with open(annotation_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["events"] = []
                    data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
                    
                    with open(annotation_file, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"Error clearing events: {e}")
        
        return [], "🗑️ All events cleared"

    def add_custom_event(new_event, existing_choices):
        """Add a custom event to the dropdown"""
        if new_event and new_event.strip() and new_event not in existing_choices:
            updated_choices = existing_choices + [new_event.strip()]
            return gr.Dropdown(choices=updated_choices), updated_choices, ""
        return gr.Dropdown(choices=existing_choices), existing_choices, ""

    def update_event_types(category):
        """Update the event types according to the selected category"""
        if category and category in DEFAULT_EVENTS:
            return gr.Dropdown(choices=DEFAULT_EVENTS[category], value=None)
        return gr.Dropdown(choices=[], value=None)

    def add_event_to_timeline(category, event_type, custom_event, start_ms, end_ms, events_list, vinfo, proj_paths):
        """Add the event to the timeline"""
        # Determine the final event name
        if custom_event and custom_event.strip():
            final_event = custom_event.strip()
        elif category and event_type:
            final_event = f"{category}: {event_type}"
        elif event_type:
            final_event = event_type
        else:
            return events_list, "⚠️ Please select or enter an event type"
        
        if start_ms is None or end_ms is None:
            return events_list, "⚠️ Please mark start and end times"
        
        if start_ms > end_ms:
            start_ms, end_ms = end_ms, start_ms  # swap order
        
        duration_s = (end_ms - start_ms) / 1000.0
        start_s = start_ms / 1000.0
        end_s = end_ms / 1000.0
        
        new_event = [
            final_event,
            f"{start_s:.1f}s",
            f"{end_s:.1f}s", 
            f"{duration_s:.1f}s"
        ]
        
        updated_events = events_list + [new_event]
        
        # Auto-save the event
        if vinfo:
            save_event_to_annotation(vinfo, final_event, start_ms, end_ms, proj_paths)
        
        return updated_events, f"✅ Event '{final_event}' added ({start_s:.1f}s - {end_s:.1f}s)"

    def save_event_to_annotation(vinfo, event_name, start_ms, end_ms, proj_paths):
        """Save a single event to the annotation file"""
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if os.path.exists(annotation_file):
                data = safe_read_annotation(annotation_file, vinfo, "driving")
            else:
                data = create_basic_annotation_data(vinfo, "driving")
            
            # Add a new event
            event_data = {
                "event_name": event_name,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": end_ms - start_ms,
                "timestamp": datetime.now().isoformat()
            }
            
            data["events"].append(event_data)
            data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
            
            atomic_write_json(annotation_file, data)
                
        except Exception as e:
            print(f"Error saving event: {e}")

    def save_complete_annotation(vinfo, view, all_events_data, proj_paths):
        """Save the complete annotation data"""
        if vinfo is None:
            return
        
        video_id = vinfo["video_id"]
        annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
        
        # Create the complete annotation data
        data = {
            "annotation_metadata": {
                "video_id": video_id,
                "annotation_timestamp": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "annotator_info": {
                    "view": view
                }
            },
            "video": {
                "video_id": video_id,
                "video_path": vinfo["video_path"],
                "meta": {k: vinfo[k] for k in ["fps","frames","width","height","duration_ms"] if k in vinfo}
            },
            "events": [],  # filled in by the logic below

        }
        
        # Convert the events_table data to an event list
        for event_row in all_events_data:
            if len(event_row) >= 4:
                event_name = event_row[0]
                start_str = event_row[1].replace('s', '')
                end_str = event_row[2].replace('s', '')
                
                try:
                    start_ms = int(float(start_str) * 1000)
                    end_ms = int(float(end_str) * 1000)
                    
                    event_data = {
                        "event_name": event_name,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "duration_ms": end_ms - start_ms,
                        "timestamp": datetime.now().isoformat()
                    }
                    data["events"].append(event_data)
                except:
                    continue
        
        with open(annotation_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def save_current_frame_for_training(vinfo, current_time_ms, training_frames_dir, yolo_data_state):
        """Save the current frame for training"""
        if vinfo is None:
            return "❌ No video loaded"
        
        if current_time_ms is None:
            return "❌ Please seek to a specific time first"
        
        try:
            # Make sure the training frame directory exists
            os.makedirs(training_frames_dir, exist_ok=True)
            
            # Generate the file name
            video_id = vinfo["video_id"]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            time_ms_str = f"{current_time_ms:06d}"
            filename = f"{video_id}_{time_ms_str}ms_{timestamp}.png"
            filepath = os.path.join(training_frames_dir, filename)
            
            # Extract and save the frame
            frame_path = extract_frame(vinfo["video_path"], current_time_ms, training_frames_dir)
            
            # Rename the file
            if os.path.exists(frame_path):
                os.rename(frame_path, filepath)
                
                # Create the matching metadata file
                meta_filename = filename.replace('.png', '_meta.json')
                meta_filepath = os.path.join(training_frames_dir, meta_filename)
                
                meta_data = {
                    "video_id": video_id,
                    "original_video_path": vinfo["video_path"],
                    "frame_time_ms": current_time_ms,
                    "frame_time_seconds": current_time_ms / 1000.0,
                    "saved_at": datetime.now().isoformat(),
                    "reason": "poor_detection_quality",
                    "video_meta": {
                        "fps": vinfo.get("fps"),
                        "width": vinfo.get("width"),
                        "height": vinfo.get("height")
                    }
                }
                
                # If YOLO data exists, add the detection info
                if yolo_data_state and "detections" in yolo_data_state:
                    detections = yolo_data_state["detections"]
                    time_str = str(current_time_ms)
                    if time_str in detections:
                        meta_data["yolo_detections"] = detections[time_str]
                
                with open(meta_filepath, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, ensure_ascii=False, indent=2)
                
                return f"✅ Frame saved: `{os.path.basename(filepath)}`\n📁 Location: `{os.path.relpath(training_frames_dir)}`"
            else:
                return "❌ Failed to extract frame"
                
        except Exception as e:
            return f"❌ Error saving frame: {str(e)}"



    def open_training_folder(training_frames_dir):
        """Open the training frame folder"""
        try:
            import subprocess
            import platform
            
            # Make sure the directory exists
            os.makedirs(training_frames_dir, exist_ok=True)
            
            # Open the folder according to the operating system
            system = platform.system()
            if system == "Windows":
                subprocess.run(["explorer", training_frames_dir])
            elif system == "Darwin":  # macOS
                subprocess.run(["open", training_frames_dir])
            else:  # Linux
                subprocess.run(["xdg-open", training_frames_dir])
            
            return f"📁 Opened training folder: `{os.path.relpath(training_frames_dir)}`"
            
        except Exception as e:
            return f"❌ Error opening folder: {str(e)}"

    # Video selection
    scan_videos_btn.click(
        scan_and_load_videos,
        inputs=[project_paths],
        outputs=[video_list_state, video_selector, scan_status, annotated_videos_dd, unannotated_videos_dd, empty_annotation_videos_dd]
    )

    # Video selection dropdown - bound in the chained callbacks below (avoid duplicate binding)

    # Viewselection auto-save
    view_dd.change(
        lambda view, vinfo, proj_paths: auto_save_basic_info(vinfo, view, proj_paths) if vinfo else None,
        inputs=[view_dd, video_info, project_paths]
    )

    def on_seek(vinfo, t_ms, proj_paths):
        """Simple time-seek function"""
        if vinfo is None:
            return None, "**Current**: No video loaded"
        
        try:
            # Clamp the time range
            max_time_ms = vinfo["duration_ms"]
            actual_time_ms = max(0, min(int(t_ms), max_time_ms - 100))
            
            # Extract the frame
            frames_dir = proj_paths["frames_cache_dir"]
            img_path = extract_frame(vinfo["video_path"], actual_time_ms, frames_dir)
            
            # Time display
            current_seconds = actual_time_ms / 1000.0
            total_seconds = vinfo["duration_ms"] / 1000.0
            time_display = f"**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>{current_seconds:.1f}s / {total_seconds:.1f}s</span>"
            
            return img_path, time_display
            
        except Exception as e:
            print(f"Error in on_seek: {e}")
            return None, f"**Error**: {str(e)}"

    # Timelineauto-seek (simplified)
    time_slider.change(
        on_seek, 
        inputs=[video_info, time_slider, project_paths],
        outputs=[current_frame, cur_time_md]
    )

    # Additional handlers for marking start/end, managing pools, etc.
    # Markbutton
    # Removed these bindings:
    # mark_start.click(mark_event_start, inputs=[time_slider], outputs=[start_state, start_md])
    # mark_end.click(mark_event_end, inputs=[time_slider], outputs=[end_state, end_md])

    # Category selection updates the event types
    event_category_dd.change(
        update_event_types,
        inputs=[event_category_dd],
        outputs=[event_type_dd]
    )

    # Mark the event start
    mark_event_start_btn.click(
        mark_event_start,
        inputs=[time_slider],
        outputs=[current_event_start, current_start_md]
    )

    # Mark the event end
    mark_event_end_btn.click(
        mark_event_end,
        inputs=[time_slider],
        outputs=[current_event_end, current_end_md]
    )

    # Confirm the event - update the table and the state together
    def confirm_and_update(category, event_type, custom_event, start_ms, end_ms, all_events_list, vinfo, proj_paths):
        """Confirm the event and update all related state"""
        result = confirm_current_event(category, event_type, custom_event, start_ms, end_ms, all_events_list, vinfo, proj_paths)
        updated_events = result[0]
        
        # Save the complete annotation data
        if vinfo:
            save_complete_annotation(vinfo, "driving", updated_events, proj_paths)
        
        return (
            updated_events,  # events_table
            updated_events,  # all_events state
            result[1],       # scan_status
            result[2],       # current_start_md
            result[3]        # current_end_md
        )

    # Bind the confirm event
    confirm_event_btn.click(
        confirm_and_update,
        inputs=[event_category_dd, event_type_dd, custom_event_tb, current_event_start, current_event_end, all_events, video_info, project_paths],
        outputs=[events_table, all_events, scan_status, current_start_md, current_end_md]
    )

    def reset_event_states_on_video_change(vinfo, proj_paths):
        """After switching videos: reset the event cache and time marks, and set all_events to the events already in the file"""
        try:
            events = load_existing_events(vinfo, proj_paths) if vinfo else []
        except Exception:
            events = []
        return (
            events,              # all_events
            None,                # current_event_start
            None,                # current_event_end
            "**Start**: Not marked",  # current_start_md
            "**End**: Not marked"     # current_end_md
        )

    # Also update the all_events state
    def update_all_events_state(updated_events):
        return updated_events

    # Clear all events - update the table and the state together
    clear_all_events_btn.click(
        clear_all_events,
        inputs=[video_info, project_paths],
        outputs=[events_table, scan_status]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

    # Also update the all_events state
    clear_all_events_btn.click(
        lambda vinfo, proj_paths: [],  # clear the state
        inputs=[video_info, project_paths],
        outputs=[all_events]
    )

    # Automatically reset the event cache and marks after switching videos (KISS)——chained after the video load to avoid race conditions
    video_selector.change(
        on_video_selection,
        inputs=[video_selector, video_list_state, project_paths, view_dd],
        outputs=[video_info, video_player, current_frame, time_slider, scan_status, cur_time_md, yolo_data, video_stats_display, events_table, detection_video, track_summary_table]
    ).then(
        reset_event_states_on_video_change,
        inputs=[video_info, project_paths],
        outputs=[all_events, current_event_start, current_event_end, current_start_md, current_end_md]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

    # Selection handling of the three category dropdowns - also triggers video loading
    def sync_video_selector_from_category(selected_video, videos, proj_paths, view):
        """When a video is selected from a category dropdown, update the main video selector and load the video"""
        if not selected_video:
            return selected_video, None, None, None, gr.Slider(minimum=0, maximum=1000, value=0), "No video selected", "**Current**: <span style='color: #ff6b35; font-size: 18px; font-weight: bold;'>0.0s / 0.0s</span>", {}, {}, [], None, []
        
        # Load the video
        video_load_results = on_video_selection(selected_video, videos, proj_paths, view)
        
        return (selected_video,) + video_load_results

    # Bind the three category dropdowns
    for category_dropdown in [annotated_videos_dd, unannotated_videos_dd, empty_annotation_videos_dd]:
        category_dropdown.change(
            sync_video_selector_from_category,
            inputs=[category_dropdown, video_list_state, project_paths, view_dd],
            outputs=[video_selector, video_info, video_player, current_frame, time_slider, scan_status, cur_time_md, yolo_data, video_stats_display, events_table, detection_video, track_summary_table]
        ).then(
            reset_event_states_on_video_change,
            inputs=[video_info, project_paths],
            outputs=[all_events, current_event_start, current_event_end, current_start_md, current_end_md]
        )

    # Add the preview function for annotated_videos_dd
    # Annotation preview functionality removed
    # annotated_videos_dd.change(
    #     load_annotation_preview,
    #     inputs=[annotated_videos_dd, video_list_state, project_paths],
    #     outputs=[annotation_preview_group, annotation_preview_display]
    # )

    # # Add the hide-preview function for the other two dropdowns
    # def hide_annotation_preview():
    #     return gr.Group(visible=False), {}

    # unannotated_videos_dd.change(
    #     hide_annotation_preview,
    #     outputs=[annotation_preview_group, annotation_preview_display]
    # )

    # empty_annotation_videos_dd.change(
    #     hide_annotation_preview,
    #     outputs=[annotation_preview_group, annotation_preview_display]
    # )

    # Save functionality
    def save_annotation_data(vinfo, view, events_table_data, proj_paths):
        if vinfo is None:
            raise gr.Error("No video loaded.")
        
        video_id = vinfo["video_id"]
        annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
        
        print(f"Debug: Saving events: {events_table_data}")  # debug info
        
        # Convert the events_table data
        events_list = []
        
        # Fix: check correctly whether the DataFrame is empty
        if events_table_data is not None and not events_table_data.empty:
            # Convert the DataFrame to a list
            events_data = events_table_data.values.tolist()
            
            for event_row in events_data:
                if isinstance(event_row, list) and len(event_row) >= 4:
                    try:
                        event_name = str(event_row[0])
                        start_str = str(event_row[1]).replace('s', '')
                        end_str = str(event_row[2]).replace('s', '')
                        
                        start_ms = int(float(start_str) * 1000)
                        end_ms = int(float(end_str) * 1000)
                        
                        event_data = {
                            "event_name": event_name,
                            "start_ms": start_ms,
                            "end_ms": end_ms,
                            "duration_ms": end_ms - start_ms,
                            "timestamp": datetime.now().isoformat()
                        }
                        events_list.append(event_data)
                    except Exception as e:
                        print(f"Error parsing event: {e}")
                        continue
        
        # Read the old file first, keep/merge the object annotations
        if os.path.exists(annotation_file):
            data = safe_read_annotation(annotation_file, vinfo, "driving")
        else:
            data = create_basic_annotation_data(vinfo, "driving")

        # Write/overwrite the events but keep instances and relations
        data["events"] = events_list

        # Unify object annotations as instances (behavior is not saved)
        instances = data.get("instances", [])
        if not instances and isinstance(data.get("object_annotations"), dict):
            # migrate once
            for tid, ann in data["object_annotations"].items():
                instances.append({
                    "track_id": str(tid),
                    # Keep only class (if old data has only behavior, one could add a compatibility line: ann.get("class") or ann.get("behavior"))
                    "class": ann.get("class") or ann.get("behavior"),
                    "color": ann.get("color"),
                    "motion": ann.get("motion"),
                    "notes": ann.get("notes"),
                    "annotated_at": ann.get("annotated_at")
                })
        data["instances"] = instances

        # Update the metadata
        data["annotation_metadata"]["annotator_info"]["view"] = view
        data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
        # Sync the video meta (the original value may be kept)
        data["video"]["meta"] = {k: vinfo[k] for k in ["fps", "frames", "width", "height", "duration_ms"] if k in vinfo}

        atomic_write_json(annotation_file, data)
        
        print(f"Debug: Saved {len(events_list)} events to {annotation_file}")  # debug info
        
        return f"✅ **Annotation saved successfully!**\n\n📁 **File**: `{os.path.relpath(annotation_file)}`\n\n📊 **Events**: {len(events_list)} events saved"

    save_btn.click(
        save_annotation_data,
        inputs=[video_info, view_dd, events_table, project_paths],  # taken directly from events_table
        outputs=[save_status]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

    # Save Frame for Training - new event binding
    save_frame_btn.click(
        save_current_frame_for_training,
        inputs=[video_info, time_slider, training_frames_dir, yolo_data],
        outputs=[frame_save_status]
    )

    # Confidence threshold adjustment
    # detection_confidence.change(
    #     update_video_stats_and_tracks,
    #     inputs=[yolo_data, detection_confidence],
    #     outputs=[video_stats_display, track_summary_table]
    # )

    def update_object_selector_and_table(yolo_data_state):
        """Update the object selector choices and thetrack summary table"""
        if not yolo_data_state or "tracks" not in yolo_data_state:
            return gr.Dropdown(choices=[("Customized (manual)", "custom")], value=None), []
        
        tracks = yolo_data_state["tracks"]
        choices = []
        
        for track_id, track_data in tracks.items():
            duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
            label = f"Track {track_id}: {track_data['class']} ({duration_s:.1f}s)"
            choices.append((label, track_id))
        # Append the manual custom option (no track)
        choices.insert(0, ("Customized (manual)", "custom"))
        
        # Build the track summary table data
        track_summary_data = generate_track_summary_table(yolo_data_state)
        
        return gr.Dropdown(choices=choices, value=None), track_summary_data

    def format_instances_for_display(instances: list) -> str:
        if not instances:
            return "**No annotated objects**"
        lines = ["**Annotated Objects:**"]
        for inst in instances:
            tid = str(inst.get("track_id", "N/A"))
            # Prefer new schema; fallback to legacy keys
            obj_class = inst.get("class") or "N/A"
            color = inst.get("color")
            motion = inst.get("motion")
            notes = inst.get("notes", "No notes")
            
            # Normalize list-like fields to comma-separated strings
            def to_str(v, default="-"):
                if v is None:
                    return default
                if isinstance(v, list):
                    return ", ".join([str(x) for x in v]) if v else default
                return str(v)
            
            obj_class_str = to_str(obj_class, "N/A")
            color_str = to_str(color, "-")
            motion_str = to_str(motion, "-")
            
            # Format with proper markdown bold formatting
            lines.append(f"**Track {tid}:** ⚪ `{obj_class_str}` | **Color:** {color_str} | **Motion:** {motion_str} | **Notes:** {notes}")
        return "\n".join(lines)


    def load_annotated_objects(vinfo, proj_paths) -> str:
        if not vinfo:
            return "**No video loaded**"
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            if not os.path.exists(annotation_file):
                return "**No annotation file**"
            data = safe_read_annotation(annotation_file, vinfo, "driving")
            instances = data.get("instances", [])
            # Compatible with old object_annotations (if present and instances is empty)
            if not instances and isinstance(data.get("object_annotations"), dict):
                for tid, ann in data["object_annotations"].items():
                    instances.append({
                        "track_id": str(tid),
                        # Old/new key compatibility: prefer class, then behavior (the behavior field is no longer saved)
                        "class": ann.get("class") or ann.get("behavior"),
                        "color": ann.get("color"),
                        "motion": ann.get("motion"),
                        "notes": ann.get("notes"),
                        "annotated_at": ann.get("annotated_at"),
                    })
            # Compatible with old instances that have only the behavior field: fill in class/color/motion
            normalized_instances = []
            for it in instances:
                if "class" not in it and it.get("behavior"):
                    it["class"] = it.get("behavior")
                # Remove the redundant behavior field (KISS)
                if "behavior" in it:
                    it.pop("behavior", None)
                it.setdefault("color", it.get("color"))
                it.setdefault("motion", it.get("motion"))
                normalized_instances.append(it)
            instances = normalized_instances
            return format_instances_for_display(instances)
        except Exception as e:
            return f"**Error loading annotations: {e}**"

    # New: wrapper function with the annotated display
    def update_object_ui_and_annotated(yolo_data_state, vinfo, proj_paths):
        dd, table = update_object_selector_and_table(yolo_data_state)
        annotated_md = load_annotated_objects(vinfo, proj_paths)
        return dd, table, annotated_md

    # Extend the original yolo_data.change outputs to three outputs
    yolo_data.change(
        update_object_ui_and_annotated,
        inputs=[yolo_data, video_info, project_paths],
        outputs=[object_selector, track_summary_table, annotated_objects_display]
    )

    def generate_object_crops(selected_track_id, yolo_data_state, vinfo, proj_paths):
        """Generate 3 crop screenshots of the selected object"""
        if not selected_track_id or not yolo_data_state or not vinfo:
            return None, None, None
        
        if selected_track_id == "custom":
            return None, None, None

        tracks = yolo_data_state.get("tracks", {})
        if selected_track_id not in tracks:
            return None, None, None
        
        track_data = tracks[selected_track_id]
        trajectory = track_data.get("trajectory", [])
        
        if len(trajectory) < 1:
            return None, None, None
        
        try:
            # Sample 3 time points uniformly
            if len(trajectory) == 1:
                sample_indices = [0]
            elif len(trajectory) == 2:
                sample_indices = [0, 1]
            else:
                sample_indices = [0, len(trajectory)//2, len(trajectory)-1]
            
            crop_images = []
            
            for idx in sample_indices:
                point = trajectory[idx]
                time_ms = point["time_ms"]
                bbox = point["bbox_xyxy"]
                
                # Extract the frame at this time point
                frame_path = extract_frame(vinfo["video_path"], time_ms, proj_paths["frames_cache_dir"])
                
                # Read the frame andcrop
                import cv2
                frame = cv2.imread(frame_path)
                if frame is not None:
                    x1, y1, x2, y2 = [int(coord) for coord in bbox]
                    
                    # Make sure the bbox is inside the image
                    h, w = frame.shape[:2]
                    x1 = max(0, min(x1, w-1))
                    y1 = max(0, min(y1, h-1))
                    x2 = max(x1+1, min(x2, w))
                    y2 = max(y1+1, min(y2, h))
                    
                    # Cropobject region
                    cropped = frame[y1:y2, x1:x2]
                    
                    if cropped.size > 0:
                        # Convert the color space
                        cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                        
                        # Save the crop image
                        crop_filename = f"crop_{selected_track_id}_{time_ms}_{idx}.png"
                        crop_path = os.path.join(proj_paths["frames_cache_dir"], crop_filename)
                        cv2.imwrite(crop_path, cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR))
                        
                        crop_images.append(crop_path)
                    else:
                        crop_images.append(None)
                else:
                    crop_images.append(None)
            
            # Pad to 3 images
            while len(crop_images) < 3:
                crop_images.append(None)
                
            return crop_images[0], crop_images[1], crop_images[2]
            
        except Exception as e:
            print(f"Error generating object crops: {e}")
            return None, None, None

    def save_object_annotation(is_ego, track_id, object_class, object_color, object_motion, notes, object_annotations_state, vinfo, proj_paths, manual_time_ms, x1, y1, x2, y2, custom_class, custom_color, custom_motion):
        """Save the object annotation -> write to instances, compatible with the old object_annotations"""
        if not vinfo:
            return object_annotations_state, "⚠️ Please select an object first"

        # Handle the ego vehicle: independent of track selection
        if is_ego:
            track_id = "ego"
            object_class = "ego_vehicle"
        elif not track_id:
            return object_annotations_state, "⚠️ Please select an object track or tick Ego Vehicle"

        # Manual custom object: generate a temporary track_id and require a time and abbox
        is_manual = False
        manual_payload = {}
        if str(track_id) == "custom":
            try:
                t_ms = int(manual_time_ms)
                xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
            except Exception:
                return object_annotations_state, "⚠️ Please enter valid integers for frame time and bbox"
            if any(v is None for v in [t_ms, xi1, yi1, xi2, yi2]):
                return object_annotations_state, "⚠️ Time and bbox fields are required"
            # Generate a uniqueID
            gen_id = f"custom_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            track_id = gen_id
            is_manual = True
            manual_payload = {
                "manual": True,
                "frame_time_ms": t_ms,
                "bbox_xyxy": [xi1, yi1, xi2, yi2]
            }

        # Normalize the selected value: single choice or custom, saved as a one-element list so the JSON format stays unchanged
        def normalize_single_or_custom(selected, custom_val, default_none_allowed=False):
            if selected == "Custom":
                val = (custom_val or "").strip()
            else:
                val = selected if selected is not None else ""
            if not val:
                return [] if not default_none_allowed else []
            return [val]

        class_value = ["ego_vehicle"] if is_ego else normalize_single_or_custom(object_class, custom_class)
        color_value = [] if is_ego else normalize_single_or_custom(object_color, custom_color)
        motion_value = normalize_single_or_custom(object_motion, custom_motion)

        # Update the in-memory state
        if track_id not in object_annotations_state:
            object_annotations_state[track_id] = {}
        # In-memory state matches the saved structure (ego does not save color)
        to_update = {
            "class": class_value,
            "motion": motion_value,
            "notes": notes,
            "annotated_at": datetime.now().isoformat()
        }
        if str(track_id) != "ego":
            to_update["color"] = color_value
        if is_manual:
            to_update.update(manual_payload)
        object_annotations_state[track_id].update(to_update)

        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")

            # Use safe_read_annotation to make sure no existing data is lost
            data = safe_read_annotation(annotation_file, vinfo, "driving")

            # Unify as instances
            instances = data.get("instances", [])
            if not instances and isinstance(data.get("object_annotations"), dict):
                # Migrate the old object_annotations once to instances
                for tid, ann in data["object_annotations"].items():
                    instances.append({
                        "track_id": str(tid),
                        "class": ann.get("class") or ann.get("behavior"),
                        "color": ann.get("color"),
                        "motion": ann.get("motion"),
                        "notes": ann.get("notes"),
                        "annotated_at": ann.get("annotated_at")
                    })
                data["instances"] = instances

            # upsert the instance of the current track
            inst = {
                "track_id": str(track_id),
                # New schema (behavior is no longer written)
                "class": class_value,
                # ego not saved color
                **({} if str(track_id) == "ego" else {"color": color_value}),
                "motion": motion_value,
                "notes": notes,
                "annotated_at": datetime.now().isoformat()
            }
            if is_manual:
                inst.update(manual_payload)
            updated = False
            for i, it in enumerate(instances):
                if str(it.get("track_id")) == str(track_id):
                    instances[i].update(inst)
                    updated = True
                    break
            if not updated:
                instances.append(inst)

            data["instances"] = instances
            data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()

            atomic_write_json(annotation_file, data)

            return object_annotations_state, f"✅ Object annotation saved for Track {track_id}"
        except Exception as e:
            return object_annotations_state, f"❌ Error saving annotation: {e}"

    def update_relationship_object_choices(vinfo, proj_paths):
        """Update the object selector choices in the relation annotation"""
        if not vinfo:
            return gr.Dropdown(choices=[]), gr.Dropdown(choices=[])
        
        try:
            # Load the annotated objects
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            choices = []
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                instances = data.get("instances", [])
                # Compatible with the old format
                if not instances and isinstance(data.get("object_annotations"), dict):
                    for tid, ann in data["object_annotations"].items():
                        instances.append({
                            "track_id": str(tid),
                            "class": ann.get("class") or ann.get("behavior"),
                        })
                
                # Build the selector choices
                for inst in instances:
                    track_id = inst.get("track_id", "N/A")
                    obj_class = inst.get("class", "N/A")
                    label = f"Track {track_id}: {obj_class}"
                    choices.append((label, track_id))
            
            return gr.Dropdown(choices=choices), gr.Dropdown(choices=choices)
            
        except Exception as e:
            print(f"Error updating relationship choices: {e}")
            return gr.Dropdown(choices=[]), gr.Dropdown(choices=[])

    def save_relationship_annotation(subject_id, object_id, temporal_rel, spatial_rel, 
                                   custom_temporal, custom_spatial, notes, 
                                   relationships_state, vinfo, proj_paths):
        """Save the relation annotation"""
        if not vinfo:
            return relationships_state, [], "⚠️ No video loaded", "**No video loaded**"
        
        if not subject_id or not object_id:
            return relationships_state, [], "⚠️ Please select both subject and object", "**No video loaded**"
        
        if subject_id == object_id:
            return relationships_state, [], "⚠️ Subject and object must be different", "**No video loaded**"
        
        # Normalize to lists and handle custom options
        def normalize_relations(rel_value, custom_value):
            # rel_value may be list or str/None
            if isinstance(rel_value, list):
                vals = [r for r in rel_value if r]
            elif rel_value:
                vals = [rel_value]
            else:
                vals = []
            if "Custom" in vals:
                vals = [r for r in vals if r != "Custom"]
                if custom_value and custom_value.strip():
                    vals.append(custom_value.strip())
            return vals

        temporal_list = normalize_relations(temporal_rel, custom_temporal)
        spatial_list = normalize_relations(spatial_rel, custom_spatial)

        if not temporal_list and not spatial_list:
            return relationships_state, [], "⚠️ Please specify at least one relation (temporal or spatial)", "**No video loaded**"
        
        try:
            # Get the label info of the object
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            subject_label = f"Track {subject_id}"
            object_label = f"Track {object_id}"
            
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                instances = data.get("instances", [])
                if not instances and isinstance(data.get("object_annotations"), dict):
                    for tid, ann in data["object_annotations"].items():
                        instances.append({
                            "track_id": str(tid),
                            "class": ann.get("class") or ann.get("behavior"),
                        })
                
                # Find the object info
                for inst in instances:
                    if str(inst.get("track_id")) == str(subject_id):
                        subject_label = f"Track {subject_id}: {inst.get('class', 'N/A')}"
                    if str(inst.get("track_id")) == str(object_id):
                        object_label = f"Track {object_id}: {inst.get('class', 'N/A')}"
            
            # Create the relation record (multiple relations supported)
            relationship = {
                "subject_id": str(subject_id),
                "object_id": str(object_id),
                "temporal_relations": temporal_list,
                "spatial_relations": spatial_list,
                "notes": notes or "",
                "annotated_at": datetime.now().isoformat()
            }
            
            # Update the in-memory state
            updated_relationships = relationships_state + [relationship]
            
            # Save to file
            save_relationships_to_file(vinfo, updated_relationships, proj_paths)
            
            # Build the display table
            display_table = []
            for rel in updated_relationships:
                subj_label = f"Track {rel['subject_id']}"
                obj_label = f"Track {rel['object_id']}"
                
                # Try to get a more detailed label
                for inst in instances:
                    if str(inst.get("track_id")) == str(rel["subject_id"]):
                        subj_label = f"Track {rel['subject_id']}: {inst.get('class', 'N/A')}"
                    if str(inst.get("track_id")) == str(rel["object_id"]):
                        obj_label = f"Track {rel['object_id']}: {inst.get('class', 'N/A')}"
                
                # Display compatibility: the field may be a string or a list
                t_val = rel.get("temporal_relations", rel.get("temporal_relation", ""))
                s_val = rel.get("spatial_relations", rel.get("spatial_relation", ""))
                if isinstance(t_val, list):
                    t_disp = ", ".join(t_val) if t_val else "-"
                else:
                    t_disp = t_val or "-"
                if isinstance(s_val, list):
                    s_disp = ", ".join(s_val) if s_val else "-"
                else:
                    s_disp = s_val or "-"

                display_table.append([
                    subj_label,
                    t_disp,
                    s_disp, 
                    obj_label,
                    rel["notes"] or "-"
                ])
            
            # Reload the annotated objects display
            annotated_display = load_annotated_objects(vinfo, proj_paths)
            return updated_relationships, display_table, f"✅ Relationship saved: {subject_label} → {object_label}", annotated_display
            
        except Exception as e:
            print(f"Error saving relationship: {e}")
            return relationships_state, [], f"❌ Error saving relationship: {e}", "**No video loaded**"

    def save_relationships_to_file(vinfo, relationships_list, proj_paths):
        """Save the relation data to file"""
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            # Use safe_read_annotation to make sure no existing data is lost
            data = safe_read_annotation(annotation_file, vinfo, "driving")
            
            # Update the relation data
            data["relations"] = relationships_list
            data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
            
            atomic_write_json(annotation_file, data)
                
        except Exception as e:
            print(f"Error saving relationships to file: {e}")

    def load_existing_relationships(vinfo, proj_paths):
        """Load existing relation annotations"""
        if not vinfo:
            return [], []
        
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if not os.path.exists(annotation_file):
                return [], []
            
            data = safe_read_annotation(annotation_file, vinfo, "driving")
            
            relationships = data.get("relations", [])
            instances = data.get("instances", [])
            
            # Build the display table
            display_table = []
            for rel in relationships:
                subj_label = f"Track {rel['subject_id']}"
                obj_label = f"Track {rel['object_id']}"
                
                # Get the detailed label
                for inst in instances:
                    if str(inst.get("track_id")) == str(rel["subject_id"]):
                        subj_label = f"Track {rel['subject_id']}: {inst.get('class', 'N/A')}"
                    if str(inst.get("track_id")) == str(rel["object_id"]):
                        obj_label = f"Track {rel['object_id']}: {inst.get('class', 'N/A')}"
                
                # Compatibility: the field may be a string or a list
                t_val = rel.get("temporal_relations", rel.get("temporal_relation", ""))
                s_val = rel.get("spatial_relations", rel.get("spatial_relation", ""))
                if isinstance(t_val, list):
                    t_disp = ", ".join(t_val) if t_val else "-"
                else:
                    t_disp = t_val or "-"
                if isinstance(s_val, list):
                    s_disp = ", ".join(s_val) if s_val else "-"
                else:
                    s_disp = s_val or "-"

                display_table.append([
                    subj_label,
                    t_disp,
                    s_disp,
                    obj_label,
                    rel.get("notes", "") or "-"
                ])
            
            return relationships, display_table
            
        except Exception as e:
            print(f"Error loading relationships: {e}")
            return [], []

    def clear_all_relationships(vinfo, proj_paths):
        """Clear all relation annotations"""
        if not vinfo:
            return [], [], "⚠️ No video loaded"
        
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                data["relations"] = []
                data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
                
                with open(annotation_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            
            return [], [], "🧹 All relationships cleared"
            
        except Exception as e:
            return [], [], f"❌ Error clearing relationships: {e}"

    def update_causal_event_choices(vinfo, proj_paths):
        """Update the event selector choices in the causal annotation"""
        if not vinfo:
            return gr.Dropdown(choices=[])
        
        try:
            # Load the annotated events
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            choices = []
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                events = data.get("events", [])
                
                # Build the selector choices
                for event in events:
                    event_name = event.get("event_name", "Unknown Event")
                    start_s = event.get("start_ms", 0) / 1000.0
                    end_s = event.get("end_ms", 0) / 1000.0
                    label = f"{event_name} ({start_s:.1f}s - {end_s:.1f}s)"
                    choices.append((label, event.get("event_name", "")))
            
            return gr.Dropdown(choices=choices)
            
        except Exception as e:
            print(f"Error updating causal event choices: {e}")
            return gr.Dropdown(choices=[])
    
    def update_causal_instance_choices(vinfo, proj_paths):
        """Update the instance selector choices in the causal annotation"""
        if not vinfo:
            return gr.Dropdown(choices=[])
        
        try:
            # Load the annotated objects
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            choices = []
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                instances = data.get("instances", [])
                # Compatible with the old format
                if not instances and isinstance(data.get("object_annotations"), dict):
                    for tid, ann in data["object_annotations"].items():
                        instances.append({
                            "track_id": str(tid),
                            "class": ann.get("class") or ann.get("behavior"),
                        })
                
                # Build the selector choices
                for inst in instances:
                    track_id = inst.get("track_id", "N/A")
                    obj_class = inst.get("class", "N/A")
                    label = f"Track {track_id}: {obj_class}"
                    choices.append((label, track_id))
            
            return gr.Dropdown(choices=choices)
            
        except Exception as e:
            print(f"Error updating causal instance choices: {e}")
            return gr.Dropdown(choices=[])

    def save_causal_annotation(event_name, instance_id, causal_reasons, custom_causal, notes, 
                              causals_state, vinfo, proj_paths):
        """Save the causal annotation - optional instance selection supported"""
        if not vinfo:
            return causals_state, [], "⚠️ No video loaded"
        
        if not event_name:
            return causals_state, [], "⚠️ Please select an event"
        
        # Normalize to lists and handle custom options
        def normalize_causal_reasons(reason_value, custom_value):
            if isinstance(reason_value, list):
                vals = [r for r in reason_value if r]
            elif reason_value:
                vals = [reason_value]
            else:
                vals = []
            if "Custom" in vals:
                vals = [r for r in vals if r != "Custom"]
                if custom_value and custom_value.strip():
                    vals.append(custom_value.strip())
            return vals

        causal_list = normalize_causal_reasons(causal_reasons, custom_causal)

        if not causal_list:
            return causals_state, [], "⚠️ Please specify at least one causal reason"
        
        try:
            # Get the instance info used to assemble the string
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            instance_prefix = None
            
            if instance_id and os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                instances = data.get("instances", [])
                # Compatible with the old format
                if not instances and isinstance(data.get("object_annotations"), dict):
                    for tid, ann in data["object_annotations"].items():
                        instances.append({
                            "track_id": str(tid),
                            "class": ann.get("class") or ann.get("behavior"),
                        })
                
                # Find the selectedinstance
                for inst in instances:
                    if str(inst.get("track_id")) == str(instance_id):
                        # Handle the class field (may be a string or a list)
                        obj_class = inst.get("class", "N/A")
                        if isinstance(obj_class, list):
                            obj_class = ", ".join(obj_class) if obj_class else "N/A"
                        instance_prefix = f"track_id {instance_id}"
                        break
            
            # Assemble cause_reasons into string format
            # Requirement: multiple reasons for the same track_id are aggregated and saved as a single string
            # Format: if an instance is selected, store as ["track_id {id} reason1, reason2, ..."](one-element list)
            #      if no instance is selected, keep as a multi-element list ["reason1", "reason2", ...]
            if instance_prefix:
                # Aggregate multiple reasons into one sentence (simply comma-separated)
                combined = f"{instance_prefix} " + ", ".join(causal_list)
                formatted_reasons = [combined]
            else:
                formatted_reasons = causal_list
            
            # Create the causal record (cause_reasons stored directly as strings)
            causal_record = {
                "event_name": event_name,
                "cause_reasons": formatted_reasons,  # already assembled list of strings
                "notes": notes or "",
                "annotated_at": datetime.now().isoformat()
            }
            
            # Update the in-memory state: merge into a single record per event_name
            updated_causals = []
            merged = False
            for existing in causals_state:
                if existing.get("event_name") == event_name:
                    # Merge the reason lists and deduplicate
                    old_reasons = existing.get("cause_reasons", []) or []
                    new_reasons = formatted_reasons or []
                    combined = []
                    for r in (old_reasons + new_reasons):
                        if r and r not in combined:
                            combined.append(r)
                    existing["cause_reasons"] = combined
                    # Merge the notes (if any) by simple concatenation (strip blanks)
                    old_notes = existing.get("notes", "") or ""
                    new_notes = notes or ""
                    if new_notes and new_notes not in old_notes:
                        sep = "\n" if old_notes else ""
                        existing["notes"] = f"{old_notes}{sep}{new_notes}"
                    # Update the timestamp
                    existing["annotated_at"] = datetime.now().isoformat()
                    updated_causals.append(existing)
                    merged = True
                else:
                    updated_causals.append(existing)
            if not merged:
                updated_causals.append(causal_record)
            
            # Save to file
            save_causals_to_file(vinfo, updated_causals, proj_paths)
            
            # Build the display table
            display_table = []
            for causal in updated_causals:
                # cause_reasonsalready an assembled list of strings
                reasons_list = causal.get("cause_reasons", [])
                caused_by_disp = ", ".join(reasons_list) if reasons_list else "-"
                
                display_table.append([
                    causal["event_name"],
                    caused_by_disp,
                    causal.get("notes", "") or "-"
                ])
            
            return updated_causals, display_table, f"✅ Causal annotation saved for event: {event_name}"
            
        except Exception as e:
            print(f"Error saving causal annotation: {e}")
            return causals_state, [], f"❌ Error saving causal annotation: {e}"

    def save_causals_to_file(vinfo, causals_list, proj_paths):
        """Save the causal data to file"""
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            # Use safe_read_annotation to make sure no existing data is lost
            data = safe_read_annotation(annotation_file, vinfo, "driving")
            
            # Update the causal data
            data["causes"] = causals_list
            data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
            
            atomic_write_json(annotation_file, data)
                
        except Exception as e:
            print(f"Error saving causals to file: {e}")

    def load_existing_causals(vinfo, proj_paths):
        """Load existing causal annotations - compatible with old and new formats"""
        if not vinfo:
            return [], []
        
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if not os.path.exists(annotation_file):
                return [], []
            
            data = safe_read_annotation(annotation_file, vinfo, "driving")
            
            causals = data.get("causes", [])
            
            # Build the display table
            display_table = []
            for causal in causals:
                reasons_list = causal.get("cause_reasons", [])
                
                # Old-format compatibility: if there is an instance_info field (old format), the display must be assembled
                inst_info = causal.get("instance_info")
                if inst_info:
                    # Old format: needs assembling
                    track_id = inst_info.get("track_id", "N/A")
                    obj_class = inst_info.get("class", "N/A")
                    if isinstance(obj_class, list):
                        obj_class = ", ".join(obj_class) if obj_class else "N/A"
                    reasons_str = ", ".join(reasons_list) if reasons_list else "-"
                    caused_by_disp = f"Track {track_id}: {obj_class} | {reasons_str}"
                else:
                    # New format: cause_reasons is already an assembled string
                    caused_by_disp = ", ".join(reasons_list) if reasons_list else "-"
                
                display_table.append([
                    causal["event_name"],
                    caused_by_disp,
                    causal.get("notes", "") or "-"
                ])
            
            return causals, display_table
            
        except Exception as e:
            print(f"Error loading causals: {e}")
            return [], []

    def clear_all_causals(vinfo, proj_paths):
        """Clear all causal annotations"""
        if not vinfo:
            return [], [], "⚠️ No video loaded"
        
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                data["causes"] = []
                data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
                
                atomic_write_json(annotation_file, data)
            
            return [], [], "🧹 All cause annotations cleared"
            
        except Exception as e:
            return [], [], f"❌ Error clearing causes: {e}"

    def toggle_custom_relation_inputs(temporal_rel, spatial_rel):
        """Toggle the visibility of the custom relation input according to the selection"""
        # Support multi-select: visible if "Custom" is among selections
        def has_custom(val):
            if isinstance(val, list):
                return "Custom" in val
            return val == "Custom"
        temporal_visible = has_custom(temporal_rel)
        spatial_visible = has_custom(spatial_rel)
        
        return (
            gr.update(visible=temporal_visible),
            gr.update(visible=spatial_visible)
        )

    def toggle_manual_visibility(selected_track_id):
        """Toggle the visibility of the manual input area according to the object selection"""
        return gr.update(visible=(selected_track_id == "custom"))

    def preview_manual_box(vinfo, t_ms, x1, y1, x2, y2, proj_paths):
        """Draw the manual bbox on the given frame and preview it"""
        if vinfo is None:
            return None
        try:
            frame_path = extract_frame(vinfo["video_path"], int(t_ms), proj_paths["frames_cache_dir"])
            # Read and draw
            img = cv2.imread(frame_path)
            if img is None:
                return None
            xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(img, (xi1, yi1), (xi2, yi2), (0, 165, 255), 2)
            out_path = os.path.join(proj_paths["frames_cache_dir"], f"manual_preview_{int(t_ms)}_{uuid.uuid4().hex[:6]}.png")
            cv2.imwrite(out_path, img)
            return out_path
        except Exception:
            return None

    # Object selector and table update
    yolo_data.change(
        update_object_selector_and_table,
        inputs=[yolo_data],
        outputs=[object_selector, track_summary_table]
    )

    # Object selection event - generate crop screenshots
    object_selector.change(
        generate_object_crops,
        inputs=[object_selector, yolo_data, video_info, project_paths],
        outputs=[object_crop_1, object_crop_2, object_crop_3]
    )

    # Show the manual input area when custom is selected
    object_selector.change(
        toggle_manual_visibility,
        inputs=[object_selector],
        outputs=[manual_section]
    )

    # Toggle the custom input visibility
    object_class.change(
        lambda v: gr.update(visible=(v == "Custom")),
        inputs=[object_class],
        outputs=[custom_class_tb]
    )
    object_color.change(
        lambda v: gr.update(visible=(v == "Custom")),
        inputs=[object_color],
        outputs=[custom_color_tb]
    )
    object_motion.change(
        lambda v: gr.update(visible=(v == "Custom")),
        inputs=[object_motion],
        outputs=[custom_motion_tb]
    )

    # Save the object annotation
    save_object_annotation_btn.click(
        save_object_annotation,
        inputs=[ego_checkbox, object_selector, object_class, object_color, object_motion, object_notes, object_annotations, video_info, project_paths, manual_time_ms, manual_x1, manual_y1, manual_x2, manual_y2, custom_class_tb, custom_color_tb, custom_motion_tb],
        outputs=[object_annotations, save_status]
    ).then(
        load_annotated_objects,
        inputs=[video_info, project_paths],
        outputs=[annotated_objects_display]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

    # Manual box preview
    preview_manual_btn.click(
        preview_manual_box,
        inputs=[video_info, manual_time_ms, manual_x1, manual_y1, manual_x2, manual_y2, project_paths],
        outputs=[manual_preview]
    )

    def clear_all_object_annotations(vinfo, proj_paths, object_annotations_state):
        """Clear all object annotations of the current video (instances and legacy object_annotations)"""
        if not vinfo:
            return object_annotations_state, "⚠️ No video loaded"
        try:
            video_id = vinfo["video_id"]
            annotation_file = os.path.join(proj_paths["annotations_dir"], f"{video_id}_annotation.json")
            if os.path.exists(annotation_file):
                with open(annotation_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = create_basic_annotation_data(vinfo, "driving")
            data["instances"] = []
            if isinstance(data.get("object_annotations"), dict):
                data["object_annotations"] = {}
            data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
            atomic_write_json(annotation_file, data)
            return {}, "🧹 All object annotations cleared"
        except Exception as e:
            return object_annotations_state, f"❌ Error clearing annotations: {e}"

    clear_instances_btn.click(
        clear_all_object_annotations,
        inputs=[video_info, project_paths, object_annotations],
        outputs=[object_annotations, save_status]
    ).then(
        load_annotated_objects,
        inputs=[video_info, project_paths],
        outputs=[annotated_objects_display]
    )

    # ---------- Relationship Annotation Event Bindings ----------
    
    # Update relationship object choices when object annotations change
    def update_relationship_ui_on_object_change(vinfo, proj_paths):
        """Update the relation annotation when the object annotations changeUI"""
        choices_result = update_relationship_object_choices(vinfo, proj_paths)
        relationships_result = load_existing_relationships(vinfo, proj_paths)
        return choices_result + (relationships_result[1],)  # subject_dd, object_dd, relationships_display
    
    # Bind to object annotation changes
    save_object_annotation_btn.click(
        lambda: None,  # Placeholder function
        outputs=[]
    ).then(
        update_relationship_ui_on_object_change,
        inputs=[video_info, project_paths],
        outputs=[subject_object_dd, object_object_dd, relationships_display]
    )
    
    # Also update when video changes
    def load_relationships_on_video_change(vinfo, proj_paths):
        """Load the relation annotations when the video switches"""
        choices_result = update_relationship_object_choices(vinfo, proj_paths)
        relationships_result = load_existing_relationships(vinfo, proj_paths)
        relationships_state_result = relationships_result[0]
        relationships_display_result = relationships_result[1]
        return choices_result + (relationships_state_result, relationships_display_result)
    
    # Bind to video selection changes (add to existing chain)
    video_selector.change(
        lambda: None,  # Placeholder
        outputs=[]
    ).then(
        load_relationships_on_video_change,
        inputs=[video_info, project_paths],
        outputs=[subject_object_dd, object_object_dd, relationships_state, relationships_display]
    )
    
    # Toggle custom relation inputs visibility
    temporal_relation_dd.change(
        lambda temporal_rel: gr.update(visible=("Custom" in (temporal_rel or []))) ,
        inputs=[temporal_relation_dd],
        outputs=[custom_temporal_tb]
    )
    
    spatial_relation_dd.change(
        lambda spatial_rel: gr.update(visible=("Custom" in (spatial_rel or []))),
        inputs=[spatial_relation_dd], 
        outputs=[custom_spatial_tb]
    )
    
    # Save relationship annotation
    save_relationship_btn.click(
        save_relationship_annotation,
        inputs=[
            subject_object_dd, object_object_dd, 
            temporal_relation_dd, spatial_relation_dd,
            custom_temporal_tb, custom_spatial_tb, relationship_notes_tb,
            relationships_state, video_info, project_paths
        ],
        outputs=[relationships_state, relationships_display, save_status, annotated_objects_display]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )
    
    # Clear all relationships
    clear_relationships_btn.click(
        clear_all_relationships,
        inputs=[video_info, project_paths],
        outputs=[relationships_state, relationships_display, save_status]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

    # ---------- Causal Annotation Event Bindings ----------
    
    # Update causal event and instance choices when events/objects change
    def update_causal_ui_on_event_change(vinfo, proj_paths):
        """Update the causal annotation when the events changeUI"""
        event_choices = update_causal_event_choices(vinfo, proj_paths)
        instance_choices = update_causal_instance_choices(vinfo, proj_paths)
        causals_result = load_existing_causals(vinfo, proj_paths)
        return event_choices, instance_choices, causals_result[1]  # causal_event_dd, causal_instance_dd, causals_display
    
    # Bind to event changes
    confirm_event_btn.click(
        lambda: None,  # Placeholder function
        outputs=[]
    ).then(
        update_causal_ui_on_event_change,
        inputs=[video_info, project_paths],
        outputs=[causal_event_dd, causal_instance_dd, causals_display]
    )
    
    # Bind to object annotation changes
    save_object_annotation_btn.click(
        lambda: None,  # Placeholder function
        outputs=[]
    ).then(
        lambda vinfo, proj_paths: update_causal_instance_choices(vinfo, proj_paths),
        inputs=[video_info, project_paths],
        outputs=[causal_instance_dd]
    )
    
    # Also update when video changes
    def load_causals_on_video_change(vinfo, proj_paths):
        """Load the causal annotations when the video switches"""
        event_choices = update_causal_event_choices(vinfo, proj_paths)
        instance_choices = update_causal_instance_choices(vinfo, proj_paths)
        causals_result = load_existing_causals(vinfo, proj_paths)
        causals_state_result = causals_result[0]
        causals_display_result = causals_result[1]
        return event_choices, instance_choices, causals_state_result, causals_display_result
    
    # Bind to video selection changes (add to existing chain)
    video_selector.change(
        lambda: None,  # Placeholder
        outputs=[]
    ).then(
        load_causals_on_video_change,
        inputs=[video_info, project_paths],
        outputs=[causal_event_dd, causal_instance_dd, causals_state, causals_display]
    )
    
    # Toggle custom causal input visibility
    causal_reason_dd.change(
        lambda causal_reasons: gr.update(visible=("Custom" in (causal_reasons or []))),
        inputs=[causal_reason_dd],
        outputs=[custom_causal_tb]
    )
    
    # Save causal annotation
    save_causal_btn.click(
        save_causal_annotation,
        inputs=[
            causal_event_dd, causal_instance_dd, causal_reason_dd, custom_causal_tb, causal_notes_tb,
            causals_state, video_info, project_paths
        ],
        outputs=[causals_state, causals_display, save_status]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )
    
    # Clear all causals
    clear_causals_btn.click(
        clear_all_causals,
        inputs=[video_info, project_paths],
        outputs=[causals_state, causals_display, save_status]
    ).then(
        check_annotation_status,
        inputs=[video_info, project_paths],
        outputs=[annotation_status_display]
    )

if __name__ == "__main__":
    demo.launch(share=CLI_ARGS.share, server_name=CLI_ARGS.host, server_port=CLI_ARGS.port)
