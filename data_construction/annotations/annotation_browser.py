#!/usr/bin/env python3
"""
Annotation Browser for Batch Processed Videos

This application allows browsing and annotating videos that have been
processed in batch with individual folders per video.
"""

import os
import json
import glob
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

import gradio as gr
import cv2

# ---------- Helper Functions ----------
def scan_processed_videos(base_dir: str) -> List[Dict[str, Any]]:
    """Scan base directory for processed video folders"""
    video_folders = []
    
    if not os.path.exists(base_dir):
        return []
    
    # Check if this is a single video folder (current structure)
    yolo_dir = os.path.join(base_dir, "detr_results")
    # yolo_dir = os.path.join(base_dir, "yolo_results")
    annotations_dir = os.path.join(base_dir, "annotations")
    videos_dir = os.path.join(base_dir, "videos")
    
    if os.path.exists(yolo_dir) or os.path.exists(annotations_dir):
        # Single video folder structure
        yolo_files = glob.glob(os.path.join(yolo_dir, "*_yolo_results.json")) if os.path.exists(yolo_dir) else []
        
        for yolo_file in yolo_files:
            # Extract video name from YOLO file
            yolo_filename = os.path.basename(yolo_file)
            video_name = yolo_filename.replace("_yolo_results.json", "")
            
            # Look for video file
            video_file = None
            video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
            
            # First check local videos directory
            if os.path.exists(videos_dir):
                for ext in video_extensions:
                    potential_video = os.path.join(videos_dir, f"{video_name}{ext}")
                    if os.path.exists(potential_video):
                        video_file = potential_video
                        break
            
            video_info = {
                "name": video_name,
                "folder_path": base_dir,
                "video_file": video_file,
                "yolo_file": yolo_file,
                "annotations_dir": annotations_dir,
                "yolo_dir": yolo_dir,
                "frames_cache": os.path.join(base_dir, "frames_cache"),
                "has_yolo": True,
                "has_video": video_file is not None
            }
            
            # Load YOLO statistics if available
            try:
                with open(yolo_file, "r") as f:
                    yolo_data = json.load(f)
                video_info["yolo_stats"] = yolo_data.get("statistics", {})
            except:
                video_info["yolo_stats"] = {}
            
            video_folders.append(video_info)
    
    else:
        # Original multi-folder structure
        for item in os.listdir(base_dir):
            item_path = os.path.join(base_dir, item)
            if os.path.isdir(item_path):
                # Check if this looks like a video processing folder
                yolo_dir = os.path.join(item_path, "yolo_results")
                annotations_dir = os.path.join(item_path, "annotations")
                
                if os.path.exists(yolo_dir) or os.path.exists(annotations_dir):
                    # Find YOLO results
                    yolo_file = None
                    yolo_files = glob.glob(os.path.join(yolo_dir, "*_yolo_results.json"))
                    if yolo_files:
                        yolo_file = yolo_files[0]
                    
                    # Find original video (look for common video extensions)
                    video_file = None
                    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
                    for ext in video_extensions:
                        potential_video = os.path.join(item_path, "videos", f"{item}{ext}")
                        if os.path.exists(potential_video):
                            video_file = potential_video
                            break
                    
                    video_info = {
                        "name": item,
                        "folder_path": item_path,
                        "video_file": video_file,
                        "yolo_file": yolo_file,
                        "annotations_dir": annotations_dir,
                        "yolo_dir": yolo_dir,
                        "frames_cache": os.path.join(item_path, "frames_cache"),
                        "has_yolo": yolo_file is not None,
                        "has_video": video_file is not None
                    }
                    
                    # Load YOLO statistics if available
                    if yolo_file and os.path.exists(yolo_file):
                        try:
                            with open(yolo_file, "r") as f:
                                yolo_data = json.load(f)
                            video_info["yolo_stats"] = yolo_data.get("statistics", {})
                        except:
                            video_info["yolo_stats"] = {}
                    else:
                        video_info["yolo_stats"] = {}
                    
                    video_folders.append(video_info)
    
    return sorted(video_folders, key=lambda x: x["name"])

def load_yolo_results(yolo_file: str) -> Dict[str, Any]:
    """Load YOLO results from file"""
    if not os.path.exists(yolo_file):
        return {}
    
    try:
        with open(yolo_file, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading YOLO results: {e}")
        return {}

def extract_frame_from_video(video_path: str, t_ms: int, cache_dir: str) -> str:
    """Extract frame from video"""
    os.makedirs(cache_dir, exist_ok=True)
    
    cached_frame = os.path.join(cache_dir, f"frame_{t_ms}.png")
    if os.path.exists(cached_frame):
        return cached_frame
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t_ms))
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        raise RuntimeError(f"Cannot read frame at {t_ms} ms")
    
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cv2.imwrite(cached_frame, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return cached_frame

def ms_to_hms(ms: int) -> str:
    """Convert milliseconds to HH:MM:SS.mmm format"""
    s = ms / 1000.0
    h = int(s // 3600); s -= h*3600
    m = int(s // 60); s -= m*60
    return f"{h:02d}:{m:02d}:{int(s):02d}.{int((s-int(s))*1000):03d}"

def load_existing_annotation(annotation_file: str) -> Dict[str, Any]:
    """Load existing annotation data from file"""
    if not os.path.exists(annotation_file):
        return {}
    
    try:
        with open(annotation_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading annotation: {e}")
        return {}

def format_events_display(events: List[Dict]) -> str:
    """Format events for better display"""
    if not events:
        return "**No events annotated**"
    
    display_text = ["**Events:**"]
    for i, event in enumerate(events, 1):
        event_name = event.get("event_name", "Unknown Event")
        start_ms = event.get("start_ms", 0)
        end_ms = event.get("end_ms", 0)
        duration = end_ms - start_ms
        
        display_text.append(
            f"**{i}.** `{event_name}` | **Time:** {ms_to_hms(start_ms)} → {ms_to_hms(end_ms)} | **Duration:** {duration}ms"
        )
    
    return "\n\n".join(display_text)

def format_object_annotations_display(obj_annotations: Dict) -> str:
    """Format object annotations for better display"""
    if not obj_annotations:
        return "**No object annotations**"
    
    display_text = ["**Object Annotations:**"]
    for track_id, annotation in obj_annotations.items():
        behavior = annotation.get("behavior", "N/A")
        risk_level = annotation.get("risk_level", "N/A")
        notes = annotation.get("notes", "No notes")
        
        # Format risk level with emoji
        risk_emoji = {
            "low": "🟢",
            "medium": "🟡", 
            "high": "🟠",
            "critical": "🔴"
        }.get(risk_level.lower(), "⚪")
        
        display_text.append(
            f"**Track {track_id}:** {risk_emoji} `{behavior}` | **Risk:** {risk_level} | **Notes:** {notes}"
        )
    
    return "\n\n".join(display_text)

def format_instances_display(instances: List) -> str:
    """Format instances for better display"""
    if not instances:
        return "**No object annotations**"
    
    display_text = ["**Object Annotations:**"]
    for instance in instances:
        track_id = instance.get("track_id", "Unknown")
        behavior = instance.get("behavior", "N/A")
        risk_level = instance.get("risk_level", "N/A")
        notes = instance.get("notes", "No notes")
        
        # Format risk level with emoji
        risk_emoji = {
            "low": "🟢",
            "medium": "🟡", 
            "high": "🟠",
            "critical": "🔴"
        }.get(risk_level.lower(), "⚪")
        
        display_text.append(
            f"**Track {track_id}:** {risk_emoji} `{behavior}` | **Risk:** {risk_level} | **Notes:** {notes}"
        )
    
    return "\n\n".join(display_text)

def get_video_duration(video_path: str) -> int:
    """Get video duration in milliseconds"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_ms = int(frames / fps * 1000) if frames > 0 else 0
    
    cap.release()
    return duration_ms

def update_object_selector_and_table(yolo_data: Dict[str, Any]) -> Tuple[List, List]:
    """Update the object selector and the track summary table"""
    if not yolo_data or "tracks" not in yolo_data:
        return [], []
    
    tracks = yolo_data["tracks"]
    choices = []
    
    for track_id, track_data in tracks.items():
        duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
        label = f"Track {track_id}: {track_data['class']} ({duration_s:.1f}s)"
        choices.append((label, track_id))
    
    # Build the track summary table data
    table_data = []
    for track_id, track_data in tracks.items():
        duration_s = (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0
        avg_confidence = track_data.get("avg_confidence", 0.0)
        table_data.append([
            track_id,
            track_data["class"],
            f"{duration_s:.1f}",
            track_data["total_detections"],
            f"{avg_confidence:.2f}"
        ])
    
    return choices, table_data

def on_object_selection(selected_track_id: str, yolo_data: Dict[str, Any]) -> Dict[str, Any]:
    """Show details when an object is selected"""
    if not selected_track_id or not yolo_data:
        return {}
    
    tracks = yolo_data.get("tracks", {})
    if selected_track_id not in tracks:
        return {}
    
    track_data = tracks[selected_track_id]
    
    object_info = {
        "track_id": selected_track_id,
        "class": track_data["class"],
        "duration_seconds": (track_data["last_seen_ms"] - track_data["first_seen_ms"]) / 1000.0,
        "total_detections": track_data["total_detections"],
        "first_seen": f"{track_data['first_seen_ms']/1000:.1f}s",
        "last_seen": f"{track_data['last_seen_ms']/1000:.1f}s",
        "trajectory_points": len(track_data.get("trajectory", [])),
        "avg_confidence": track_data.get("avg_confidence", 0.0)
    }
    
    return object_info

def save_object_annotation(track_id: str, behavior: str, risk_level: str, notes: str, 
                          object_annotations_state: Dict, video_info: Dict) -> Tuple[Dict, str]:
    """Save the object annotation"""
    print(f"DEBUG: save_object_annotation called with track_id={track_id}, behavior={behavior}, risk_level={risk_level}")
    
    if not track_id or not video_info:
        print("DEBUG: Missing track_id or video_info")
        return object_annotations_state, "⚠️ Please select an object first"
    
    # Update the object annotation status
    if track_id not in object_annotations_state:
        object_annotations_state[track_id] = {}
    
    object_annotations_state[track_id].update({
        "behavior": behavior,
        "risk_level": risk_level,
        "notes": notes,
        "annotated_at": datetime.now().isoformat()
    })
    
    # Save to file
    try:
        video_id = video_info["name"]
        annotation_file = os.path.join(
            video_info["annotations_dir"], 
            f"{video_id}_annotation.json"
        )
        
        print(f"DEBUG: Saving to annotation file: {annotation_file}")
        
        if os.path.exists(annotation_file):
            with open(annotation_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            # Create the basic annotation data structure
            data = {
                "annotation_metadata": {
                    "video_id": video_id,
                    "annotation_timestamp": datetime.now().isoformat(),
                    "last_updated": datetime.now().isoformat(),
                    "annotator_info": {"view": "browser"}
                },
                "video": {
                    "video_id": video_id,
                    "video_path": video_info.get("video_file", "")
                },
                "events": [],
                "instances": []  # Use the instances field instead ofobject_annotations
            }
        
        # Make sure the instances field exists
        if "instances" not in data:
            data["instances"] = []
        
        # Check whether an instance with this track_id already exists
        existing_instance = None
        for instance in data["instances"]:
            if instance.get("track_id") == track_id:
                existing_instance = instance
                break
        
        # Create or update the instance data
        instance_data = {
            "track_id": track_id,
            "behavior": behavior,
            "risk_level": risk_level,
            "notes": notes,
            "annotated_at": datetime.now().isoformat()
        }
        
        if existing_instance:
            # Update the existing instance
            existing_instance.update(instance_data)
        else:
            # Add a new instance
            data["instances"].append(instance_data)
        
        data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
        
        with open(annotation_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"DEBUG: Successfully saved annotation for track {track_id}")
        return object_annotations_state, f"✅ Object annotation saved for Track {track_id}"
        
    except Exception as e:
        print(f"DEBUG: Error saving annotation: {e}")
        return object_annotations_state, f"❌ Error saving annotation: {e}"

def refresh_instances_display(video_info: Dict) -> str:
    """Refresh the instances display"""
    if not video_info:
        return "**No object annotations**"
    
    try:
        video_id = video_info["name"]
        annotation_file = os.path.join(
            video_info["annotations_dir"], 
            f"{video_id}_annotation.json"
        )
        
        if os.path.exists(annotation_file):
            with open(annotation_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            instances = data.get("instances", [])
            return format_instances_display(instances)
        else:
            return "**No annotation file found**"
            
    except Exception as e:
        return f"**Error loading annotations: {e}**"

# ---------- Gradio App ----------
def create_annotation_browser(results_base_dir: str = "./traffic_annotation"):
    
    with gr.Blocks(title="Traffic Video Annotation Browser") as demo:
        gr.Markdown("## Traffic Video Annotation Browser")
        gr.Markdown("### Browse and annotate batch processed videos")
        
        # Global states
        current_video_info = gr.State(value=None)
        yolo_data = gr.State(value={})
        video_list_state = gr.State(value=[])
        object_annotations = gr.State(value={})  # Store the object annotation data
        
        # Video selection section
        with gr.Group():
            gr.Markdown("### Video Selection")
            with gr.Row():
                results_dir_input = gr.Textbox(
                    value=results_base_dir,
                    label="Results Directory",
                    placeholder="Path to batch processing results"
                )
                scan_btn = gr.Button("🔍 Scan for Videos", variant="primary")
                refresh_btn = gr.Button("🔄 Refresh")
            
            video_selector = gr.Dropdown(
                label="Select Video",
                choices=[],
                value=None,
                interactive=True
            )
            
            video_info_display = gr.Dataframe(
                headers=["Video Name", "Has YOLO", "Has Video File", "Has Annotation", "Objects Detected"],
                value=[],
                interactive=False,
                label="Video Information"
            )
        
        # Video info and status
        with gr.Group():
            gr.Markdown("### Current Video Status")
            with gr.Row():
                video_status = gr.Markdown("**Status**: No video selected")
                annotation_status = gr.Markdown("**Annotation**: Not loaded")
            
            with gr.Row():
                video_meta = gr.JSON(label="Video Metadata", value={}, visible=False)
                yolo_summary = gr.JSON(label="YOLO Summary", value={}, visible=False)
        
        # Timeline and frame viewer
        with gr.Group():
            gr.Markdown("### Video Timeline")
            with gr.Row():
                time_slider = gr.Slider(0, 1000, value=0, step=50, label="Time (ms)")
                seek_btn = gr.Button("▶️ Go to Time")
            
            current_time_display = gr.Markdown("Current: 00:00:00.000")
            frame_display = gr.Image(label="Current Frame", height=400)
        
        # Annotations display
        with gr.Group():
            gr.Markdown("### Video Annotations")
            with gr.Tab("Events"):
                events_display = gr.Markdown("**No events loaded**")
            
            with gr.Tab("Object Annotations"):
                with gr.Row():
                    # Left: show the existingobject annotations
                    with gr.Column(scale=1):
                        object_annotations_display = gr.Markdown("**No object annotations loaded**")
                    
                    # Right: add a newobject annotation
                    with gr.Column(scale=1):
                        gr.Markdown("#### Add New Object Annotation")
                        
                        # Object selector
                        object_selector = gr.Dropdown(
                            label="Select Object Track",
                            choices=[],
                            value=None,
                            interactive=True,
                            info="Choose an object track to annotate"
                        )
                        
                        # Show the information of the selected object
                        selected_object_info = gr.JSON(
                            label="Selected Object Details",
                            value={}
                        )
                        
                        # Object annotation form
                        object_behavior = gr.Dropdown(
                            label="Object Behavior",
                            choices=["normal", "aggressive", "cautious", "erratic", "stopped", "turning", "reversing"],
                            value=None,
                            interactive=True
                        )
                        
                        object_risk_level = gr.Dropdown(
                            label="Risk Level",
                            choices=["low", "medium", "high", "critical"],
                            value=None,
                            interactive=True
                        )
                        
                        object_notes = gr.Textbox(
                            label="Additional Notes",
                            placeholder="Add any additional observations about this object...",
                            lines=3,
                            interactive=True
                        )
                        
                        # Save object annotation button
                        save_object_annotation_btn = gr.Button(
                            "💾 Save Object Annotation", 
                            variant="primary"
                        )
                        
                        # Object annotation save status
                        object_save_status = gr.Markdown("")
                        
                        # Track summary table
                        track_summary_table = gr.Dataframe(
                            headers=["Track ID", "Class", "Duration (s)", "Total Detections", "Avg Confidence"],
                            value=[],
                            label="Object Tracks Summary",
                            interactive=True
                        )
            
            with gr.Tab("YOLO Detections"):
                detections_display = gr.JSON(label="Current Frame Detections", value=[])
                detection_stats = gr.Markdown("")
        
        # Quick annotation functionality
        with gr.Group():
            gr.Markdown("### Quick Annotation")
            with gr.Row():
                quick_notes = gr.Textbox(
                    label="Quick Notes",
                    placeholder="Add quick notes about current frame/time...",
                    lines=2
                )
                save_quick_note_btn = gr.Button("💾 Save Quick Note")
            
            save_status = gr.Markdown("")
            
            with gr.Row():
                export_annotation_btn = gr.Button("📤 Export Full Annotation", variant="secondary")
                view_raw_data_btn = gr.Button("🔍 View Raw Data", variant="secondary")
        
        # ---------- Event Handlers ----------
        
        def scan_videos(results_dir):
            """Scan for processed videos"""
            try:
                video_list = scan_processed_videos(results_dir)
                
                if not video_list:
                    return (
                        [],
                        gr.Dropdown(choices=[], value=None),
                        [],
                        "❌ No processed videos found in the specified directory"
                    )
                
                # Prepare table data and choices
                table_data = []
                choices = []
                
                for video in video_list:
                    # Check for existing annotation
                    annotation_file = os.path.join(
                        video["annotations_dir"], 
                        f"{video['name']}_annotation.json"
                    )
                    has_annotation = os.path.exists(annotation_file)
                    
                    table_data.append([
                        video["name"],
                        "✅" if video["has_yolo"] else "❌",
                        "✅" if video["has_video"] else "❌",
                        "✅" if has_annotation else "❌",
                        video["yolo_stats"].get("total_objects_detected", 0)
                    ])
                    choices.append(video["name"])
                
                return (
                    video_list,
                    gr.Dropdown(choices=choices, value=choices[0] if choices else None),
                    table_data,
                    f"✅ Found {len(video_list)} processed videos"
                )
                
            except Exception as e:
                return (
                    [],
                    gr.Dropdown(choices=[], value=None),
                    [],
                    f"❌ Error scanning directory: {str(e)}"
                )
        
        # Scan button handler
        scan_btn.click(
            scan_videos,
            inputs=[results_dir_input],
            outputs=[video_list_state, video_selector, video_info_display, video_status]
        )
        
        # Refresh button (same as scan)
        refresh_btn.click(
            scan_videos,
            inputs=[results_dir_input],
            outputs=[video_list_state, video_selector, video_info_display, video_status]
        )
        
        def load_selected_video(selected_name, video_list):
            """Load the selected video and its annotations"""
            if not selected_name or not video_list:
                return (
                    None, {}, {}, 
                    "❌ No video selected", "❌ No annotation data", 
                    {}, {}, gr.Slider(maximum=1000),
                    "**No events loaded**", "**No object annotations loaded**"
                )
            
            # Find the selected video
            selected_video = None
            for video in video_list:
                if video["name"] == selected_name:
                    selected_video = video
                    break
            
            if not selected_video:
                return (
                    None, {}, {},
                    "❌ Video not found", "❌ No annotation data", 
                    {}, {}, gr.Slider(maximum=1000),
                    "**No events loaded**", "**No object annotations loaded**"
                )
            
            try:
                # Load YOLO data
                yolo_results = {}
                if selected_video["yolo_file"]:
                    yolo_results = load_yolo_results(selected_video["yolo_file"])
                
                # Load existing annotation
                annotation_file = os.path.join(
                    selected_video["annotations_dir"], 
                    f"{selected_video['name']}_annotation.json"
                )
                annotation_data = load_existing_annotation(annotation_file)
                
                # Get video duration
                duration_ms = 1000  # default
                if selected_video["video_file"]:
                    duration_ms = get_video_duration(selected_video["video_file"])
                
                # Prepare metadata
                video_metadata = {
                    "name": selected_video["name"],
                    "video_file": selected_video["video_file"],
                    "duration_ms": duration_ms,
                    "folder_path": selected_video["folder_path"],
                    "annotation_file": annotation_file
                }
                
                # Prepare YOLO summary
                yolo_summary_data = selected_video["yolo_stats"]
                
                # Format annotation displays
                events_text = format_events_display(annotation_data.get("events", []))
                obj_annotations_text = format_instances_display(annotation_data.get("instances", []))
                
                annotation_status = "✅ Annotation loaded" if annotation_data else "❌ No annotation file"
                
                # Convert the instances list to a dict
                instances = annotation_data.get("instances", [])
                object_annotations_state = {instance["track_id"]: instance for instance in instances}
                
                return (
                    selected_video,
                    yolo_results,
                    annotation_data,
                    f"✅ Loaded: **{selected_video['name']}** (Duration: {ms_to_hms(duration_ms)})",
                    annotation_status,
                    video_metadata,
                    yolo_summary_data,
                    gr.Slider(maximum=duration_ms, value=0, step=100),
                    events_text,
                    obj_annotations_text,
                    object_annotations_state
                )
                
            except Exception as e:
                return (
                    None, {}, {},
                    f"❌ Error loading video: {str(e)}", "❌ Annotation load failed", 
                    {}, {}, gr.Slider(maximum=1000),
                    "**Error loading events**", "**Error loading object annotations**"
                )
        
        # Auto-load when video is selected
        video_selector.change(
            load_selected_video,
            inputs=[video_selector, video_list_state],
            outputs=[
                current_video_info, yolo_data, gr.State(),  # annotation_data state
                video_status, annotation_status, video_meta, yolo_summary, time_slider,
                events_display, object_annotations_display, object_annotations
            ]
        )
        
        def seek_to_time(video_info, yolo_results, t_ms):
            """Seek to specific time and show frame + detections"""
            if not video_info or not video_info.get("video_file"):
                return None, f"Current: {ms_to_hms(int(t_ms))}", [], "❌ No video loaded"
            
            try:
                # Extract frame
                frame_path = extract_frame_from_video(
                    video_info["video_file"], 
                    int(t_ms), 
                    video_info["frames_cache"]
                )
                
                # Get detections for this time
                detections = []
                detection_info = ""
                
                if yolo_results and "detections" in yolo_results:
                    # Find closest detection time
                    available_times = [int(t) for t in yolo_results["detections"].keys()]
                    if available_times:
                        closest_time = min(available_times, key=lambda x: abs(x - int(t_ms)))
                        if abs(closest_time - int(t_ms)) <= 2000:  # Within 2 seconds
                            frame_detections = yolo_results["detections"][str(closest_time)]
                            detections = frame_detections.get("objects", [])
                            detection_info = f"📊 {len(detections)} objects detected at {ms_to_hms(closest_time)}"
                        else:
                            detection_info = "❌ No detections within 2 seconds of current time"
                    else:
                        detection_info = "❌ No YOLO detections available"
                else:
                    detection_info = "❌ No YOLO data loaded"
                
                return frame_path, f"Current: **{ms_to_hms(int(t_ms))}**", detections, detection_info
                
            except Exception as e:
                return None, f"Current: {ms_to_hms(int(t_ms))} (Error: {str(e)})", [], f"❌ Error: {str(e)}"
        
        # Seek button handler
        seek_btn.click(
            seek_to_time,
            inputs=[current_video_info, yolo_data, time_slider],
            outputs=[frame_display, current_time_display, detections_display, detection_stats]
        )
        
        def save_quick_note(video_info, notes, current_time):
            """Save quick notes to annotation file"""
            if not video_info:
                return "❌ No video loaded"
            
            if not notes.strip():
                return "❌ Please enter some notes"
            
            try:
                annotation_file = os.path.join(
                    video_info["annotations_dir"], 
                    f"{video_info['name']}_annotation.json"
                )
                
                # Load existing annotation or create new
                annotation_data = load_existing_annotation(annotation_file)
                if not annotation_data:
                    annotation_data = {
                        "annotation_metadata": {
                            "video_id": video_info["name"],
                            "annotation_timestamp": datetime.now().isoformat(),
                            "annotator_info": {"view": "browser"}
                        },
                        "video": {
                            "video_id": video_info["name"],
                            "video_path": video_info["video_file"]
                        },
                        "quick_notes": []
                    }
                
                # Add quick note
                if "quick_notes" not in annotation_data:
                    annotation_data["quick_notes"] = []
                    
                annotation_data["quick_notes"].append({
                    "timestamp": datetime.now().isoformat(),
                    "time_ms": int(current_time),
                    "time_display": ms_to_hms(int(current_time)),
                    "notes": notes.strip()
                })
                
                # Update last modified
                annotation_data["annotation_metadata"]["last_updated"] = datetime.now().isoformat()
                
                with open(annotation_file, "w", encoding="utf-8") as f:
                    json.dump(annotation_data, f, ensure_ascii=False, indent=2)
                
                return f"✅ Quick note saved at {ms_to_hms(int(current_time))}"
                
            except Exception as e:
                return f"❌ Error saving note: {str(e)}"
        
        def export_annotation_data(video_info):
            """Export annotation data for download"""
            if not video_info:
                return "❌ No video loaded", None
            
            try:
                annotation_file = os.path.join(
                    video_info["annotations_dir"], 
                    f"{video_info['name']}_annotation.json"
                )
                
                if not os.path.exists(annotation_file):
                    return "❌ No annotation file found", None
                
                return f"✅ Annotation file: {annotation_file}", annotation_file
                
            except Exception as e:
                return f"❌ Error: {str(e)}", None
        
        def view_raw_annotation_data(video_info):
            """View raw annotation data"""
            if not video_info:
                return {}
            
            annotation_file = os.path.join(
                video_info["annotations_dir"], 
                f"{video_info['name']}_annotation.json"
            )
            
            return load_existing_annotation(annotation_file)
        
        # Add states for annotation data and raw data display
        annotation_data = gr.State(value={})
        raw_data_display = gr.JSON(label="Raw Annotation Data", value={}, visible=False)
        
        # Quick note handler
        save_quick_note_btn.click(
            save_quick_note,
            inputs=[current_video_info, quick_notes, time_slider],
            outputs=[save_status]
        )
        
        # Export annotation handler
        export_annotation_btn.click(
            export_annotation_data,
            inputs=[current_video_info],
            outputs=[save_status, gr.File(visible=False)]
        )
        
        # View raw data handler
        def toggle_raw_data(video_info):
            data = view_raw_annotation_data(video_info)
            return gr.JSON(value=data, visible=True)
        
        view_raw_data_btn.click(
            toggle_raw_data,
            inputs=[current_video_info],
            outputs=[raw_data_display]
        )
        
        # Object annotation event handlers
        def update_object_ui(yolo_results):
            """Update the object selector and the table"""
            choices, table_data = update_object_selector_and_table(yolo_results)
            return (
                gr.Dropdown(choices=choices, value=None),
                table_data
            )
        
        # Update the object selector when the YOLO data is loaded
        yolo_data.change(
            update_object_ui,
            inputs=[yolo_data],
            outputs=[object_selector, track_summary_table]
        )
        
        # Object selection event
        object_selector.change(
            on_object_selection,
            inputs=[object_selector, yolo_data],
            outputs=[selected_object_info]
        )
        
        # Save the object annotation
        save_object_annotation_btn.click(
            save_object_annotation,
            inputs=[object_selector, object_behavior, object_risk_level, object_notes, 
                   object_annotations, current_video_info],
            outputs=[object_annotations, object_save_status]
        ).then(
            refresh_instances_display,
            inputs=[current_video_info],
            outputs=[object_annotations_display]
        )
        
        # Add raw data display to the interface
        with gr.Group():
            raw_data_display
        
        return demo

# ---------- Main ----------
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Traffic Video Annotation Browser")
    parser.add_argument("--results-dir", "-r", 
                       default="./traffic_annotation",
                       help="Base directory containing batch processing results")
    parser.add_argument("--port", "-p", type=int, default=7862,
                       help="Port to run the server on")
    
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind the server to")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    
    args = parser.parse_args()
    
    demo = create_annotation_browser(args.results_dir)
    demo.launch(share=args.share, server_name=args.host, server_port=args.port)
