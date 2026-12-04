#!/usr/bin/env python3
"""
Simple video completion script, optimized for H100 GPUs

Features:
- Read the video information from complete_processing_metadata.json
- Compute the length of video that has to be completed
- Support resuming and regenerating
- Hard-coded parameters to keep the configuration simple

Usage example:
python scripts/simple_video_completion.py \
  --metadata_json contrastive_videos/complete_processing_metadata.json \
  --input_dir contrastive_videos/videos_processed_normal_part_1 \
  --output_dir output_contrastive_videos \
  --resume
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re
from examples.video2world import setup_pipeline, process_single_generation

# Hard-coded H100 GPU parameters
H100_CONFIG = {
    "model_size": "2B",
    "resolution": "720",  # fixed 720p
    "fps": 16,  # fixed 16 fps
    "max_segment_duration_ms": 5000,  # maximum segment length 5 s
    "num_conditional_frames": 5,
    "guidance": 7.0,
    "seed": 0,
    "gpu_memory_gb": 80,  # H100 80GB
}

# Safe prompt templates
SAFE_PROMPTS = {
    "driving": [
        "Continue the driving scene with smooth, normal traffic flow. Show vehicles moving safely and predictably without any accidents, collisions, or traffic violations.",
        # "Extend the video showing normal driving conditions with safe vehicle movements, proper lane changes, and standard traffic patterns. Maintain pedestrians' consistent shapes and continuous motion over time without jitter.",
        # "Complete the video with peaceful driving scenes featuring smooth vehicle motion, normal traffic flow, and safe driving behaviors. Ensure pedestrians remain temporally consistent without deformation or sudden pose jumps.",
    ],
    "roadside": [
        "Continue the roadside view showing normal traffic passing by safely. Maintain the fixed camera position with smooth vehicle movements and no traffic incidents. The objects in the scene remain in the same relative positions",
        # "Extend the video with typical roadside traffic scenes featuring normal vehicle flow, safe driving behaviors, and no accidents or anomalies. Maintain pedestrians' silhouettes and limb articulation without distortion or jitter. Also, maintain the same camera position and lighting as the previous frame; the vehicles and buildings remain in the same relative positions; no sudden object reappearance or geometry reset; the scene continues smoothly with consistent depth and motion.",
        # "Complete the scene showing peaceful traffic flow from the roadside perspective with vehicles moving normally and safely. Keep pedestrians temporally consistent with stable poses and no deformation. Also, maintain the same camera position and lighting as the previous frame; the vehicles and buildings remain in the same relative positions; no sudden object reappearance or geometry reset; the scene continues smoothly with consistent depth and motion.",
    ]
}

NEGATIVE_PROMPT = (
    # Safety/content
    "reckless behavior, traffic jam, emergency vehicles, police chase, road rage, speeding, illegal maneuvers, "
    # Explicitly forbid anomalies and inconsistencies
    "traffic anomaly, traffic anomalies, anomaly, anomalies, inconsistency, inconsistencies, temporal inconsistency, temporal artifacts, "
)


class SimpleVideoCompletion:
    def __init__(self, args):
        self.args = args
        self.metadata = self.load_metadata()
        self.videos = self.metadata.get("videos", [])
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # video_id -> video_info quick index
        self.video_id_to_info: Dict[str, dict] = {v.get("video_id"): v for v in self.videos}
        
        # Resume file
        self.progress_file = self.output_dir / "completion_progress.json"
        self.completed_videos = self.load_progress()
        
        # Persistent inference process
        self.inference_proc = None
        self.inference_ready = False
        
    def load_metadata(self) -> dict:
        """Load the processing metadata"""
        with open(self.args.metadata_json, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def load_progress(self) -> set:
        """Load the list of completed videos"""
        if self.progress_file.exists():
            with open(self.progress_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("completed_videos", []))
        return set()
    
    def detect_completed_videos(self) -> set:
        """Detect completed video files in the output directory"""
        completed = set()
        
        # Check _completed.mp4 files
        for file_path in self.output_dir.glob("*_completed.mp4"):
            video_id = file_path.stem.replace("_completed", "")
            completed.add(video_id)
        
        # Check _completed_full.mp4 files
        for file_path in self.output_dir.glob("*_completed_full.mp4"):
            video_id = file_path.stem.replace("_completed_full", "")
            completed.add(video_id)
        
        # Segment files also count as completed (at least partial output, merging can continue)
        for file_path in self.output_dir.glob("*_completed_segment_*.mp4"):
            # Strip the _completed_segment_XX suffix
            base = file_path.stem
            base = re.sub(r"_completed_segment_\d+$", "", base)
            completed.add(base)
        
        return completed
    
    def update_progress_from_files(self):
        """Update the progress record from the file system"""
        detected_completed = self.detect_completed_videos()
        original_count = len(self.completed_videos)
        
        # First prune progress entries without a file on disk (avoids falsely marking videos as completed)
        pruned_completed = {vid for vid in self.completed_videos if vid in detected_completed}
        pruned_count = len(self.completed_videos) - len(pruned_completed)
        if pruned_count > 0:
            print(f"Pruned {pruned_count} completion records without files")
        
        # Merge the currently detected completed videos
        merged = set(pruned_completed)
        merged.update(detected_completed)
        self.completed_videos = merged
        
        if len(self.completed_videos) != original_count or pruned_count > 0:
            print(f"Progress sync: {original_count} -> {len(self.completed_videos)} completed")
            self.save_progress()
    
    def save_progress(self):
        """Save the progress"""
        progress_data = {
            "completed_videos": list(self.completed_videos),
            "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(progress_data, f, indent=2, ensure_ascii=False)

    def get_original_meta(self, video_info: dict) -> Tuple[float, Optional[int], Optional[int], int, int]:
        """
        Returns (fps, width, height, duration_ms, extracted_duration_ms)
        original_meta takes precedence, then processing_info.
        """
        processing_info = video_info.get("processing_info", {})
        original_meta = video_info.get("original_meta", {})
        fps = original_meta.get("fps") or processing_info.get("original_fps") or H100_CONFIG["fps"]
        width = original_meta.get("width") or processing_info.get("width")
        height = original_meta.get("height") or processing_info.get("height")
        duration_ms = original_meta.get("duration_ms") or processing_info.get("original_duration_ms") or 0
        extracted_ms = processing_info.get("extracted_duration_ms", 0)
        try:
            fps = float(fps)
        except Exception:
            fps = float(H100_CONFIG["fps"])
        width = int(width) if width is not None else None
        height = int(height) if height is not None else None
        duration_ms = int(duration_ms)
        extracted_ms = int(extracted_ms)
        return fps, width, height, duration_ms, extracted_ms

    def create_tail_conditioning_clip(self, prev_output_path: Path, target_fps: float, tail_frames: int, tmp_path: Path) -> bool:
        """Extract the last real frames of the previous segment directly as conditioning input, without any resolution change
        
        Important: no resolution change here; the Cosmos model handles it internally, which keeps things consistent
        """
        try:
            print(f"    Creating conditioning input: extracting the last {tail_frames} real frames from {prev_output_path.name} (original resolution kept)")
            
            # Compute the extraction duration from the frame rate and the number of frames needed
            extract_duration = float(tail_frames) / target_fps
            print(f"    Extraction duration: {tail_frames} frames / {target_fps} fps = {extract_duration:.3f}s")
            
            # Extract the last frames directly, keep the original resolution, and let Cosmos handle it internally
            cmd = [
                "ffmpeg", "-y",
                "-sseof", f"-{extract_duration:.3f}",  # start at the computed duration before the end of the video
                "-i", str(prev_output_path),
                "-t", f"{extract_duration:.3f}",  # extract the computed duration
                "-an",  # remove audio
                "-r", str(target_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-avoid_negative_ts", "make_zero",
                str(tmp_path),
            ]
            
            print(f"    Extracting the last {tail_frames} real frames directly (duration: {extract_duration:.3f}s, original resolution kept)")
            
            # Run the extraction command
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"    Extraction failed: {result.stderr}")
                return False
            
            # Verify the extraction result
            if tmp_path.exists():
                print(f"    Conditioning input created: using the last {tail_frames} real frames (original resolution, Cosmos handles it internally)")
                return True
            else:
                print(f"    Conditioning input file was not created")
                return False
                
        except Exception as e:
            print(f"    Failed to create conditioning input: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def pad_conditioning_frames(self, video_path: Path, target_frames: int, target_fps: float) -> bool:
        """Pad the frame count of the conditioning input - disabled, real frames are used directly"""
        print(f"    Frame padding is disabled, real frames are used directly")
        return True

    def concat_full_video(self, video_info: dict, num_segments: int) -> Optional[Path]:
        """Concatenate the original prefix and all generated segments into one full video and finally enforce fps/duration/resolution to match the original metadata."""
        video_id = video_info.get("video_id")
        fps, width, height, duration_ms, extracted_ms = self.get_original_meta(video_info)
        try:
            print(f"  Starting to concatenate video: {video_id}")
            print(f"  Original duration: {duration_ms}ms ({duration_ms/1000:.1f}s)")
            print(f"  Extracted: {extracted_ms}ms ({extracted_ms/1000:.1f}s)")
            print(f"  To complete: {duration_ms - extracted_ms}ms ({(duration_ms - extracted_ms)/1000:.1f}s)")
            print(f"  Target FPS: {fps}, resolution: {width}x{height}")
            
            # 1) Pre-process the original prefix to the unified parameters
            input_prefix = Path(self.args.input_dir) / f"{video_id}.mp4"
            if not input_prefix.exists():
                print("  Original prefix does not exist, skipping the prefix and concatenating only the generated segments")
                preprocessed_prefix = None
            else:
                print(f"  Pre-processing the original prefix: {input_prefix.name}")
                preprocessed_prefix = self.output_dir / f"temp_{video_id}_prefix_processed.mp4"
                # Copy to a temporary path
                subprocess.run(["cp", str(input_prefix), str(preprocessed_prefix)], check=True)
                # Enforce the original metadata parameters and the prefix duration
                cmd_prefix = [
                    "python", "scripts/postprocess_enforce_duration_fps.py",
                    "--output_video", str(preprocessed_prefix),
                    "--target_fps", str(fps),
                    "--target_duration_ms", str(extracted_ms),
                    "--overwrite",
                ]
                if width and height:
                    cmd_prefix += ["--target_width", str(width), "--target_height", str(height)]
                subprocess.run(cmd_prefix, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                print(f"  Prefix pre-processing done: {extracted_ms}ms")

            # 2) Check that all segments exist
            seg_paths = [self.output_dir / f"{video_id}_completed_segment_{i+1:02d}.mp4" for i in range(num_segments)]
            missing_segments = [p for p in seg_paths if not p.exists()]
            if missing_segments:
                print(f"  Some segments are missing, cannot merge:")
                for i, seg_path in enumerate(seg_paths):
                    status = "✅" if seg_path.exists() else "❌"
                    size = f"({seg_path.stat().st_size / (1024*1024):.1f}MB)" if seg_path.exists() else ""
                    print(f"    Segment {i+1}: {seg_path.name} - {status} {size}")
                return None

            print(f"  Found {len(seg_paths)} segment files")
            for i, seg_path in enumerate(seg_paths):
                size_mb = seg_path.stat().st_size / (1024*1024)
                print(f"    Segment {i+1}: {seg_path.name} - {size_mb:.1f}MB")

            # 3) Build the concat list
            list_file = self.output_dir / f"temp_{video_id}_concat_list.txt"
            with open(list_file, "w", encoding="utf-8") as f:
                if preprocessed_prefix is not None:
                    f.write(f"file '{str(preprocessed_prefix)}'\n")
                for p in seg_paths:
                    f.write(f"file '{str(p)}'\n")

            final_path = self.output_dir / f"{video_id}_completed_full.mp4"
            print(f"  Concatenating into: {final_path.name}")
            
            # 4) Try merging without re-encoding
            cmd_copy = [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-c", "copy",
                str(final_path),
            ]
            res = subprocess.run(cmd_copy, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode != 0 or not final_path.exists():
                print("  Merging without re-encoding failed, trying with re-encoding")
                # Fall back to merging with re-encoding
                vf = []
                if width and height:
                    vf = ["-vf", f"scale={width}:{height}"]
                cmd_reenc = [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0",
                    "-i", str(list_file),
                    *vf,
                    "-r", str(fps),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "slow", "-crf", "18",
                    str(final_path),
                ]
                subprocess.run(cmd_reenc, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                print("  Merge with re-encoding done")

            # 5) One final global enforcement (safety: exact original duration)
            print(f"  Final adjustment: ensuring duration {duration_ms}ms, FPS {fps}")
            cmd_final = [
                "python", "scripts/postprocess_enforce_duration_fps.py",
                "--output_video", str(final_path),
                "--target_fps", str(fps),
                "--target_duration_ms", str(duration_ms),
                "--pad_last_frame", "--overwrite",
            ]
            if width and height:
                cmd_final += ["--target_width", str(width), "--target_height", str(height)]
            subprocess.run(cmd_final, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            # Verify the final result
            if final_path.exists():
                print(f"  Concatenation done: {final_path.name}")
                print(f"  Final file size: {final_path.stat().st_size / (1024*1024):.1f}MB")
            else:
                print(f"  Final file was not created")
                return None

            # Clean up
            list_file.unlink(missing_ok=True)
            if preprocessed_prefix is not None:
                preprocessed_prefix.unlink(missing_ok=True)
            return final_path
        except Exception as e:
            print(f"  Merge failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def calculate_completion_duration(self, video_info: dict) -> Tuple[int, bool]:
        """
        Compute the length of video that has to be completed
        
        Returns:
            (missing_duration_ms, needs_completion)
        """
        processing_info = video_info.get("processing_info", {})
        original_meta = video_info.get("original_meta", {})
        # original_meta.duration_ms takes precedence, then processing_info.original_duration_ms
        original_duration_ms = int(original_meta.get("duration_ms") or processing_info.get("original_duration_ms", 0) or 0)
        extracted_duration_ms = int(processing_info.get("extracted_duration_ms", 0) or 0)
        
        missing_duration_ms = max(0, original_duration_ms - extracted_duration_ms)
        needs_completion = missing_duration_ms > 0
        
        return missing_duration_ms, needs_completion
    
    def should_split_video(self, missing_duration_ms: int) -> bool:
        """Decide whether segmented processing is needed"""
        # If the user explicitly disabled segmentation (--no_split), do not split
        if hasattr(self.args, 'no_split') and self.args.no_split:
            return False
        # Default: split automatically when the maximum segment length is exceeded and reach the target length by chained generation
        return missing_duration_ms > H100_CONFIG["max_segment_duration_ms"]
    
    def split_video_segments(self, missing_duration_ms: int) -> List[int]:
        """Split a long video into several segments (every segment is <= max_segment_duration_ms)"""
        if not self.should_split_video(missing_duration_ms):
            return [missing_duration_ms]
        
        max_segment = H100_CONFIG["max_segment_duration_ms"]
        segments: List[int] = []
        remain = missing_duration_ms
        while remain > 0:
            d = min(remain, max_segment)
            segments.append(d)
            remain -= d
        
        return segments
    
    def get_video_view_from_annotation(self, video_id: str) -> str:
        """Get the view information of the video from the annotation file"""
        try:
            # Look up the matching annotation file
            annotation_dir = getattr(self.args, "annotation_dir", "contrastive_videos/QAs")
            annotation_pattern = f"{annotation_dir}/{video_id}/{video_id}_annotation.json"
            if os.path.exists(annotation_pattern):
                with open(annotation_pattern, "r", encoding="utf-8") as f:
                    annotation_data = json.load(f)
                    view = annotation_data.get("annotation_metadata", {}).get("annotator_info", {}).get("view")
                    if view:
                        return view
        except Exception as e:
            print(f"    Cannot read the annotation file: {e}")
        return None
    
    def generate_safe_prompt(self, video_info: dict, segment_idx: int = 0) -> str:
        """Generate the safe prompt"""
        video_id = video_info.get("video_id")
        
        # Prefer the view information from the annotation file
        view_from_annotation = self.get_video_view_from_annotation(video_id) if video_id else None
        if view_from_annotation:
            view = view_from_annotation
            print(f"    Using the view from the annotation file: {view}")
        else:
            # Fall back to the view in the metadata
            view = video_info.get("view", "driving")
            print(f"    Using the view from the metadata: {view}")
        
        prompts = SAFE_PROMPTS.get(view, SAFE_PROMPTS["driving"])
        return prompts[segment_idx % len(prompts)]
    
    def get_video_frame_count(self, video_path: str) -> int:
        """Get the actual frame count of the video"""
        try:
            cmd = [
                "ffprobe", "-v", "error", 
                "-select_streams", "v:0",
                "-count_frames",
                "-show_entries", "stream=nb_read_frames",
                "-of", "default=nokey=1:noprint_wrappers=1",
                video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                return int(result.stdout.strip())
        except Exception as e:
            print(f"    Cannot get the video frame count: {e}")
        return H100_CONFIG["num_conditional_frames"]  # return 5 frames by default
    
    def create_batch_json(self, video_info: dict, segments: List[int]) -> List[dict]:
        """Create the batch JSON entries for a single video (chained segments: later segments take the previous output as input)"""
        video_id = video_info.get("video_id")
        view = video_info.get("view", "driving")
        
        batch_entries = []
        
        # Target output fps: original_meta.fps first, then processing_info.original_fps, finally the model fps
        original_meta = video_info.get("original_meta", {})
        processing_info = video_info.get("processing_info", {})
        target_output_fps = original_meta.get("fps") or processing_info.get("original_fps") or H100_CONFIG["fps"]
        try:
            target_output_fps = float(target_output_fps)
        except Exception:
            target_output_fps = float(H100_CONFIG["fps"])

        for i, segment_duration_ms in enumerate(segments):
            # Segment 0: use the original input; later segments: use the previous output as input (keeps time/appearance continuous)
            if i == 0:
                input_path = os.path.join(self.args.input_dir, f"{video_id}.mp4")
            else:
                prev_output_filename = f"{video_id}_completed_segment_{i:02d}.mp4"
                input_path = str(self.output_dir / prev_output_filename)
            
            # For segment 0 check that the original input exists; later segments are not checked (they are created after the previous segment runs)
            if i == 0 and not os.path.exists(input_path):
                print(f"  Input video does not exist: {input_path}")
                continue
            
            # Build the output path
            if len(segments) == 1:
                output_filename = f"{video_id}_completed.mp4"
            else:
                output_filename = f"{video_id}_completed_segment_{i+1:02d}.mp4"
            
            output_path = self.output_dir / output_filename
            
            # Check whether the output file already exists
            if output_path.exists() and not self.args.force:
                print(f"  Output file already exists: {output_filename}")
                continue
            
            # Generate the prompt
            prompt = self.generate_safe_prompt(video_info, i)
            
            batch_entry = {
                "input_video": input_path,
                "prompt": prompt,
                "output_video": str(output_path),
                "negative_prompt": NEGATIVE_PROMPT,
                "task": "video_completion",
                "target_duration_ms": segment_duration_ms,
                "target_fps": target_output_fps,
                "segment_info": {
                    "segment_index": i,
                    "total_segments": len(segments),
                    "original_video_id": video_id,
                    "chained_input": i > 0
                }
            }
            
            batch_entries.append(batch_entry)
        
        return batch_entries
    
    def run_long_video_generation(self, video_info: dict, missing_duration_ms: int, num_chunks: int) -> bool:
        """Process a multi-segment video with long video generation (auto-regressive)"""
        video_id = video_info.get("video_id")
        input_path = os.path.join(self.args.input_dir, f"{video_id}.mp4")
        output_path = self.output_dir / f"{video_id}_completed.mp4"
        
        # Check whether the output file already exists
        if output_path.exists() and not self.args.force:
            print(f"    Skipping completed: {output_path.name}")
            return True
        
        # Get the original settings
        fps, width, height, duration_ms, extracted_ms = self.get_original_meta(video_info)
        
        # Map the original FPS to an FPS supported by the model
        if fps >= 16:
            target_fps = 16
        else:
            target_fps = 10
        
        # Map the original resolution to a resolution supported by the model
        if width and height:
            original_width_px = int(width)
            original_height_px = int(height)
            max_dimension = max(original_width_px, original_height_px)
            if max_dimension > 768:
                resolution = "720"
            else:
                resolution = "480"
            print(f"    Resolution mapping: {original_width_px}x{original_height_px} -> {resolution}p (max_dim={max_dimension})")
        else:
            resolution = H100_CONFIG["resolution"]
        
        # Detect the actual frame count of the input video to set the number of conditioning frames
        actual_frame_count = self.get_video_frame_count(input_path)
        if actual_frame_count >= H100_CONFIG["num_conditional_frames"]:
            num_conditional_frames = H100_CONFIG["num_conditional_frames"]  # 5
        else:
            num_conditional_frames = 1
            print(f"    Input video has only {actual_frame_count} frames (<5), using 1 conditioning frame")
        
        # Choose the model size
        model_size = getattr(self.args, "model_size", H100_CONFIG["model_size"]) or H100_CONFIG["model_size"]
        
        # Generate the prompt
        prompt = self.generate_safe_prompt(video_info, segment_idx=0)
        
        # Compute aspect_ratio (based on the original resolution)
        if width and height:
            # Compute the aspect ratio and map it to a ratio supported by the model
            aspect_ratio_value = width / height
            if abs(aspect_ratio_value - 16/9) < 0.1:
                aspect_ratio = "16:9"
            elif abs(aspect_ratio_value - 4/3) < 0.1:
                aspect_ratio = "4:3"
            elif abs(aspect_ratio_value - 1) < 0.1:
                aspect_ratio = "1:1"
            else:
                aspect_ratio = "16:9"  # default
        else:
            aspect_ratio = "16:9"  # default
        
        # Multi-GPU support (if available)
        num_gpus = getattr(self.args, "num_gpus", 1)
        
        # Build the long video generation command
        # Note: with torchrun, use -m directly instead of python -m
        if num_gpus > 1:
            # With torchrun, pass -m directly
            cmd = [
                "-m", "examples.video2world_lvg",
                "--model_size", model_size,
                "--num_chunks", str(num_chunks),
                "--input_path", input_path,
                "--prompt", prompt,
                "--save_path", str(output_path),
                "--num_conditional_frames", str(num_conditional_frames),
                "--aspect_ratio", aspect_ratio,
                "--guidance", str(H100_CONFIG["guidance"]),
                "--seed", str(H100_CONFIG["seed"]),
                "--negative_prompt", NEGATIVE_PROMPT,
                "--num_gpus", str(num_gpus),
            ]
            # Run multi-GPU with torchrun
            torchrun_cmd = [
                "torchrun", "--nproc_per_node", str(num_gpus),
            ] + cmd
            cmd = torchrun_cmd
            print(f"    Using {num_gpus} GPUs for Long Video Generation (context parallelism)")
        else:
            # With a single GPU use python -m
            cmd = [
                "python", "-m", "examples.video2world_lvg",
                "--model_size", model_size,
                "--num_chunks", str(num_chunks),
                "--input_path", input_path,
                "--prompt", prompt,
                "--save_path", str(output_path),
                "--num_conditional_frames", str(num_conditional_frames),
                "--aspect_ratio", aspect_ratio,
                "--guidance", str(H100_CONFIG["guidance"]),
                "--seed", str(H100_CONFIG["seed"]),
                "--negative_prompt", NEGATIVE_PROMPT,
            ]
        
        # Add the Guardrail control argument
        if hasattr(self.args, 'disable_guardrail') and self.args.disable_guardrail:
            cmd.append("--disable_guardrail")
            print(f"    Guardrail disabled")
        
        # Add the Prompt Refiner control argument
        if hasattr(self.args, 'disable_prompt_refiner') and self.args.disable_prompt_refiner:
            cmd.append("--disable_prompt_refiner")
            print(f"    Prompt Refiner disabled")
        else:
            print(f"    Long Video Generation: {model_size} model, {resolution}p, {target_fps}fps, {num_conditional_frames} conditioning frames, {num_chunks} chunks (original: {fps}fps, {width}x{height}), guidance={H100_CONFIG['guidance']}")
        
        print(f"    Running: {' '.join(cmd[:10])} ... (streaming logs)")
        start_ts = time.time()
        
        # Run the command (stream the log)
        try:
            # Set the environment variables: make sure PYTHONPATH is correct and set NUM_GPUS
            env = os.environ.copy()
            if "PYTHONPATH" not in env or env["PYTHONPATH"] == "":
                env["PYTHONPATH"] = os.getcwd()
            elif os.getcwd() not in env["PYTHONPATH"].split(":"):
                env["PYTHONPATH"] = os.getcwd() + ":" + env["PYTHONPATH"]
            
            # Set the NUM_GPUS environment variable (used for multi-GPU inference)
            if num_gpus > 1:
                env["NUM_GPUS"] = str(num_gpus)
                print(f"    Setting the environment variable NUM_GPUS={num_gpus}")
            
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            last_tick = start_ts
            error_lines = []  # collect error messages
            all_output = []  # collect all output for debugging
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                all_output.append(line)
                # Forward the downstream log directly; keep the key information
                if any(k in line for k in ["it/s", "steps", "progress", "ETA", "%", "Generating", "Saving", "Video2WorldPipeline", "chunk", "Initializing", "Context parallel"]):
                    print(f"      [inference] {line}")
                elif any(k in line for k in ["WARNING", "ERROR", "CRITICAL", "Traceback", "Exception", "Error", "Failed", "failed", "ChildFailedError", "NCCL", "CUDA", "distributed"]):
                    print(f"      {line}")
                    error_lines.append(line)
                # Also show important multi-GPU information
                elif num_gpus > 1 and any(k in line for k in ["rank", "world_size", "process", "GPU", "device"]):
                    print(f"      [distributed] {line}")
                    if any(k in line for k in ["ERROR", "Error", "Failed", "failed"]):
                        error_lines.append(line)
                # Print a heartbeat every ~10 s
                now = time.time()
                if now - last_tick > 10:
                    elapsed = int(now - start_ts)
                    print(f"      [heartbeat] elapsed={elapsed}s ...")
                    last_tick = now
            proc.wait(timeout=7200)  # 2 hour timeout (long video generation needs more time)
            returncode = proc.returncode
            
            # On failure, save the full output to a file for debugging
            if returncode != 0 and all_output:
                error_log_path = self.output_dir / f"error_{video_id}_lvg.log"
                with open(error_log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(all_output))
                print(f"    Full error log saved: {error_log_path}")
        except subprocess.TimeoutExpired:
            returncode = -1
            error_lines.append("Timeout: processing took longer than 2 hours")
        
        if returncode == 0:
            # Check that the output file really exists
            if os.path.exists(output_path):
                print(f"    Long Video Generation succeeded: {output_path}")
                
                # Post-processing: enforce the correct duration and frame rate and restore the original resolution
                # Create a temporary batch_entry for post-processing
                batch_entry = {
                    "output_video": str(output_path),
                    "target_fps": fps,
                    "target_duration_ms": missing_duration_ms,
                    "video_info": video_info,
                }
                batch_json_path = self.output_dir / f"temp_{video_id}_lvg.json"
                with open(batch_json_path, "w", encoding="utf-8") as f:
                    json.dump([batch_entry], f, indent=2, ensure_ascii=False)
                
                success = self.postprocess_video(batch_entry, batch_json_path)
                return success
            else:
                print(f"    Long Video Generation failed: output file does not exist {output_path}")
                print(f"    Possible cause: the Guardrail blocked the generation or an error occurred during generation")
                return False
        else:
            print(f"    Long Video Generation failed (returncode={returncode})")
            if error_lines:
                print(f"    Error summary (last 20 lines):")
                for err_line in error_lines[-20:]:  # show the last 20 error lines
                    print(f"      {err_line}")
            else:
                print(f"    No detailed error message was captured, please check the error log file")
            return False
    
    def run_cosmos_generation(self, batch_entry: dict) -> bool:
        """Run the Cosmos video generation"""
        try:
            # Create a temporary batch JSON
            batch_json_path = self.output_dir / f"temp_{batch_entry['segment_info']['original_video_id']}_segment_{batch_entry['segment_info']['segment_index']+1:02d}.json"
            
            with open(batch_json_path, "w", encoding="utf-8") as f:
                json.dump([batch_entry], f, indent=2, ensure_ascii=False)
            
            # Make sure all segments use the same processing logic
            # For segmented processing, later segments take the previous output as input, but the processing logic is identical
            seg_idx = batch_entry["segment_info"].get("segment_index", 0)
            video_id = batch_entry["segment_info"].get("original_video_id")
            
            # For segmented processing and not the first segment, a conditioning input has to be created
            if seg_idx > 0 and video_id:
                prev_out = self.output_dir / f"{video_id}_completed_segment_{seg_idx:02d}.mp4"
                conditioning_tmp = self.output_dir / f"temp_{video_id}_cond_tail_seg_{seg_idx+1:02d}.mp4"
                # Check the frame count of the previous segment and decide dynamically how many frames to extract
                # The previous segment normally has enough frames, so the default of 5 frames is used
                prev_frame_count = self.get_video_frame_count(str(prev_out))
                if prev_frame_count >= H100_CONFIG["num_conditional_frames"]:
                    tail_frames = H100_CONFIG["num_conditional_frames"]  # 5 frames
                else:
                    # If the previous segment has too few frames, extract all frames (1 conditioning frame is used later)
                    tail_frames = max(1, prev_frame_count)
                    print(f"    Previous segment has only {prev_frame_count} frames, extracting {tail_frames} frames")
                
                ok = self.create_tail_conditioning_clip(prev_out, float(batch_entry.get("target_fps", H100_CONFIG["fps"])), tail_frames, conditioning_tmp)
                if ok:
                    # Put the conditioning input into the batch json, keeping all other parameters unchanged
                    with open(batch_json_path, "w", encoding="utf-8") as f:
                        be = dict(batch_entry)
                        be["input_video"] = str(conditioning_tmp)
                        # Make sure all other parameters stay unchanged
                        json.dump([be], f, indent=2, ensure_ascii=False)

            # Build the command - use the original settings of each video
            original_fps = float(batch_entry.get("target_fps", H100_CONFIG["fps"]))
            
            # Map the original FPS to an FPS supported by the model
            if original_fps >= 16:
                target_fps = 16  # highest FPS supported by the model
            else:
                target_fps = 10  # lowest FPS supported by the model
            
            # Get the original resolution of the video from batch_entry
            video_info = batch_entry.get("video_info", {})
            original_meta = video_info.get("original_meta", {})
            processing_info = video_info.get("processing_info", {})
            
            # Use the original resolution, otherwise the H100 default
            original_width = original_meta.get("width") or processing_info.get("width")
            original_height = original_meta.get("height") or processing_info.get("height")
            
            # Map the original resolution to a resolution supported by the model
            # Cosmos supports: 480p (max 768x432), 720p (max 1280x704)
            if original_width and original_height:
                original_width_px = int(original_width)
                original_height_px = int(original_height)
                # Decide the resolution from the larger of width and height
                # If either dimension is > 768 use 720p, otherwise 480p
                max_dimension = max(original_width_px, original_height_px)
                if max_dimension > 768:
                    resolution = "720"  # 720p (max 1280x704)
                else:
                    resolution = "480"  # 480p (max 768x432)
                print(f"    Resolution mapping: {original_width_px}x{original_height_px} -> {resolution}p (max_dim={max_dimension})")
            else:
                resolution = H100_CONFIG["resolution"]
            
            # Detect the actual frame count of the input video to set the number of conditioning frames
            # The Cosmos model only supports 1 or 5 conditioning frames!
            input_video_path = batch_entry.get("input_video")
            actual_frame_count = self.get_video_frame_count(input_video_path)
            
            # Choose by the actual frame count: >=5 frames use 5 conditioning frames, <5 frames use 1
            if actual_frame_count >= H100_CONFIG["num_conditional_frames"]:
                num_conditional_frames = H100_CONFIG["num_conditional_frames"]  # 5
            else:
                num_conditional_frames = 1  # the model only supports 1 or 5
                print(f"    Input video has only {actual_frame_count} frames (<5), using 1 conditioning frame")
            
            # Choose the model size (CLI first, default from the H100 config)
            model_size = getattr(self.args, "model_size", H100_CONFIG["model_size"]) or H100_CONFIG["model_size"]

            cmd = [
                "python", "-m", "examples.video2world",
                "--model_size", model_size,
                "--resolution", resolution,
                "--fps", str(target_fps),
                "--num_conditional_frames", str(num_conditional_frames),
                "--batch_input_json", str(batch_json_path),
                "--save_path", str(self.output_dir),
                "--guidance", str(H100_CONFIG["guidance"]),
                "--seed", str(H100_CONFIG["seed"]),
                "--negative_prompt", NEGATIVE_PROMPT
            ]
            
            # Pass the NATTEN and CUDA Graphs switches
            if getattr(self.args, "natten", False):
                cmd.append("--natten")
            if getattr(self.args, "use_cuda_graphs", False):
                cmd.append("--use_cuda_graphs")

            # Add the Guardrail control argument
            if hasattr(self.args, 'disable_guardrail') and self.args.disable_guardrail:
                cmd.append("--disable_guardrail")
                print(f"    Guardrail disabled")
            
            # Add the memory optimization arguments
            cmd.append("--offload_guardrail")  # offload the Guardrail to the CPU
            cmd.append("--offload_prompt_refiner")  # offload the Prompt Refiner to the CPU
            # Note: the text_encoder is not offloaded, to avoid device mismatch errors
            print(f"    Memory optimization: Guardrail and Prompt Refiner are offloaded to the CPU (the text encoder stays on the GPU)")
            
            # Make sure all segments use the same processing logic
            print(f"    Segment {seg_idx+1} uses the mapped settings: {model_size} model, {resolution}p, {target_fps}fps, {num_conditional_frames} conditioning frames (original: {original_fps}fps, {original_width}x{original_height}), guidance={H100_CONFIG['guidance']}")
            
            print(f"    Running: {' '.join(cmd[:8])} ... (streaming logs)")
            start_ts = time.time()
            
            # Run the command (stream the log, show the inference progress)
            try:
                # Set the environment variables: make sure PYTHONPATH is correct
                env = os.environ.copy()
                if "PYTHONPATH" not in env or env["PYTHONPATH"] == "":
                    env["PYTHONPATH"] = os.getcwd()
                elif os.getcwd() not in env["PYTHONPATH"].split(":"):
                    env["PYTHONPATH"] = os.getcwd() + ":" + env["PYTHONPATH"]
                
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                last_tick = start_ts
                for line in proc.stdout:
                    line = line.rstrip()
                    if not line:
                        continue
                    # Forward the downstream log directly; keep the key information
                    if any(k in line for k in ["it/s", "steps", "progress", "ETA", "%", "Generating", "Saving", "Video2WorldPipeline"]):
                        print(f"      [inference] {line}")
                    elif any(k in line for k in ["WARNING", "ERROR", "CRITICAL"]):
                        print(f"      {line}")
                    # Print a heartbeat every ~10 s
                    now = time.time()
                    if now - last_tick > 10:
                        elapsed = int(now - start_ts)
                        print(f"      [heartbeat] elapsed={elapsed}s ...")
                        last_tick = now
                proc.wait(timeout=3600)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                returncode = -1
            
            if returncode == 0:
                # Check that the output file really exists
                output_file = batch_entry['output_video']
                if os.path.exists(output_file):
                    print(f"    Generation succeeded: {output_file}")
                    
                    # Post-processing: enforce the correct duration and frame rate
                    success = self.postprocess_video(batch_entry, batch_json_path)
                    return success
                else:
                    print(f"    Generation failed: output file does not exist {output_file}")
                    print(f"    Possible cause: the Guardrail blocked the generation")
                    return False
            else:
                print(f"    Generation failed (returncode={returncode})")
                
                # Provide a more detailed error diagnosis
                input_video_path = batch_entry.get("input_video")
                try:
                    frame_count = self.get_video_frame_count(input_video_path)
                    file_size = os.path.getsize(input_video_path)
                    print(f"    Diagnostics:")
                    print(f"      Input video: {frame_count} frames, {file_size/1024:.1f}KB")
                    print(f"      Conditioning frames: {num_conditional_frames}")
                    print(f"      Target duration: {batch_entry['target_duration_ms']}ms")
                    
                    if frame_count < 2:
                        print(f"    Suggestion: the input video has too few frames ({frame_count}), generation may not work")
                    elif file_size < 50000:
                        print(f"    Suggestion: the input video file is too small ({file_size/1024:.1f}KB), its quality may be an issue")
                    elif returncode == 1:
                        print(f"    Suggestion: model loading failed, out of memory, or a configuration error")
                    elif returncode == 2:
                        print(f"    Suggestion: wrong arguments or unsupported input format")
                    else:
                        print(f"    Suggestion: unknown error, please check the model log")
                        
                except Exception as e:
                    print(f"    Suggestion: the exact cause cannot be diagnosed: {e}")
                
                return False
                
        except subprocess.TimeoutExpired:
            print(f"    Timeout: generation took longer than 1 hour")
            return False
        except Exception as e:
            print(f"    Exception: {e}")
            return False
        finally:
            # Clean up the temporary files
            if batch_json_path.exists():
                batch_json_path.unlink()
    
    def postprocess_video(self, batch_entry: dict, batch_json_path: Path) -> bool:
        """Post-process the video: enforce the correct duration and frame rate and restore the original resolution"""
        try:
            # Get the original settings
            video_info = batch_entry.get("video_info", {})
            original_meta = video_info.get("original_meta", {})
            processing_info = video_info.get("processing_info", {})
            
            original_fps = original_meta.get("fps") or processing_info.get("original_fps")
            original_width = original_meta.get("width") or processing_info.get("width")
            original_height = original_meta.get("height") or processing_info.get("height")
            
            # Update batch_entry and add the original settings
            batch_entry_with_original = dict(batch_entry)
            if original_fps:
                batch_entry_with_original["original_fps"] = float(original_fps)
            if original_width:
                batch_entry_with_original["original_width"] = int(original_width)
            if original_height:
                batch_entry_with_original["original_height"] = int(original_height)
            
            # Write the updated information to a temporary JSON
            with open(batch_json_path, "w", encoding="utf-8") as f:
                json.dump([batch_entry_with_original], f, indent=2, ensure_ascii=False)
            
            # Decide whether the last frame has to be padded
            # Middle segments of a segmented video are not padded; keep whatever the model generated
            # Only single-segment videos or the last segment are padded to reach the target duration
            segment_info = batch_entry.get("segment_info", {})
            is_last_segment = (segment_info.get("segment_index", 0) + 1) == segment_info.get("total_segments", 1)
            use_pad = is_last_segment  # pad only the last segment
            
            # Build the post-processing command
            cmd = [
                "python", "scripts/postprocess_enforce_duration_fps.py",
                "--batch_json", str(batch_json_path),
                "--target_width", str(original_width) if original_width else "720",
                "--target_height", str(original_height) if original_height else "480",
                "--overwrite"
            ]
            
            # Only add padding for the last segment or single-segment videos
            if use_pad:
                cmd.append("--pad_last_frame")
                print(f"    Post-processing: restoring the original resolution {original_width}x{original_height}, original FPS {original_fps} (padding the last frame)")
            else:
                print(f"    Post-processing: restoring the original resolution {original_width}x{original_height}, original FPS {original_fps} (no padding, keeping the actually generated length)")
            
            # Run the post-processing command
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                print(f"    Post-processing succeeded: {batch_entry['output_video']}")
                return True
            else:
                print(f"    Post-processing failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print(f"    Post-processing timed out")
            return False
        except Exception as e:
            print(f"    Post-processing exception: {e}")
            return False
    
    def process_video_completion(self, video_info: dict) -> bool:
        """Complete a single video"""
        video_id = video_info.get("video_id")
        
        # Note: the completed check is already done in the main loop, no need to repeat it here
        
        print(f"\nProcessing video: {video_id}")
        
        # Compute the completion parameters
        missing_duration_ms, needs_completion = self.calculate_completion_duration(video_info)
        processing_info = video_info.get("processing_info", {})
        original_duration_ms = processing_info.get("original_duration_ms", 0)
        extracted_duration_ms = processing_info.get("extracted_duration_ms", 0)
        
        print(f"  Original duration: {original_duration_ms}ms ({original_duration_ms/1000:.1f}s)")
        print(f"  Extracted: {extracted_duration_ms}ms ({extracted_duration_ms/1000:.1f}s)")
        print(f"  Missing duration: {missing_duration_ms}ms ({missing_duration_ms/1000:.1f}s)")
        
        if not needs_completion:
            print(f"  No completion needed")
            self.completed_videos.add(video_id)
            return True
        
        # Check that the input video exists and is valid
        input_path = os.path.join(self.args.input_dir, f"{video_id}.mp4")
        if not os.path.exists(input_path):
            print(f"  Input video does not exist: {input_path}")
            return False
        
        # Check the frame count and quality of the input video (for information only)
        try:
            actual_frame_count = self.get_video_frame_count(input_path)
            file_size = os.path.getsize(input_path)
            print(f"  Input video: {actual_frame_count} frames, {file_size/1024:.1f}KB")
        except Exception as e:
            print(f"  Cannot check the input video: {e}")
            # Continue anyway and let the model decide
        
        # Decide whether segmentation is needed
        segments = self.split_video_segments(missing_duration_ms)
        
        if len(segments) > 1:
            # Process the multi-segment video with long video generation (auto-regressive)
            # Long Video Generation works auto-regressively:
            # - generate the first chunk, then iteratively use the last num_conditional_frames frames of the previous chunk as the conditioning input of the next chunk
            # - this is more coherent than processing segments independently; multi-GPU acceleration is recommended
            num_chunks = len(segments)
            print(f"  Long Video Generation: {num_chunks} chunks (auto-regressive)")
            print(f"  Missing duration: {missing_duration_ms}ms ({missing_duration_ms/1000:.1f}s)")
            print(f"  Duration per segment: {H100_CONFIG['max_segment_duration_ms']}ms ({H100_CONFIG['max_segment_duration_ms']/1000:.1f}s)")
            for i, seg_duration in enumerate(segments):
                print(f"    Chunk {i+1}: {seg_duration}ms ({seg_duration/1000:.1f}s)")
            
            # Use long video generation
            success = self.run_long_video_generation(video_info, missing_duration_ms, num_chunks)
            if success:
                self.completed_videos.add(video_id)
                self.save_progress()
            return success
        else:
            # Single-segment videos use the regular processing
            print(f"  Single segment: {segments[0]}ms ({segments[0]/1000:.1f}s)")
            
            # Create the batch entry
            batch_entries = self.create_batch_json(video_info, segments)
            
            if not batch_entries:
                print(f"  No valid batch entry")
                return True
            
            # Process the single segment
            batch_entry = batch_entries[0]
            output_path = Path(batch_entry['output_video'])
            
            if output_path.exists() and not self.args.force:
                print(f"    Skipping completed: {output_path.name}")
                self.completed_videos.add(video_id)
                self.save_progress()
                return True
            
            if not self.args.dry_run:
                success = self.run_cosmos_generation(batch_entry)
                if success:
                    self.completed_videos.add(video_id)
                    self.save_progress()
                return success
            else:
                print(f"    Dry run: single segment")
                print(f"      Target duration: {batch_entry['target_duration_ms']}ms ({batch_entry['target_duration_ms']/1000:.1f}s)")
                print(f"      Target frame rate: {batch_entry['target_fps']}fps")
                print(f"      Output file: {batch_entry['output_video']}")
                return True
    
    def run(self):
        """Run the video completion pipeline"""
        print(f"Starting to process {len(self.videos)} videos")
        print(f"Output directory: {self.output_dir}")
        model_size = getattr(self.args, "model_size", H100_CONFIG["model_size"]) or H100_CONFIG["model_size"]
        print(f"H100 config: {model_size} model, {H100_CONFIG['resolution']}p, {H100_CONFIG['fps']}fps")
        
        # Show the segmentation mode
        if hasattr(self.args, 'no_split') and self.args.no_split:
            print(f"Segmentation mode: automatic segmentation disabled (long videos may be padded with still frames)")
        else:
            print(f"Segmentation mode: automatic chained generation (videos longer than {H100_CONFIG['max_segment_duration_ms']}ms are generated in several segments to avoid still-frame padding)")
        
        if self.args.resume:
            print(f"Resume: {len(self.completed_videos)} videos already completed")
            # With --force, first remove the specified videos, then update the progress
            if self.args.force and hasattr(self.args, 'video_ids') and self.args.video_ids:
                # Normalize video_ids
                force_video_ids = set()
                for vid in self.args.video_ids:
                    base = os.path.basename(vid)
                    base = os.path.splitext(base)[0]
                    base = re.sub(r"_completed_segment_\d+$", "", base)
                    base = re.sub(r"_completed$", "", base)
                    force_video_ids.add(base)
                
                # Remove these videos from the completed list
                for vid in force_video_ids:
                    if vid in self.completed_videos:
                        self.completed_videos.discard(vid)
                        print(f"  Forced re-processing: {vid} (removed from the completed list)")
                
                # Delete the output files of these videos
                for vid in force_video_ids:
                    for pattern in [f"{vid}_completed.mp4", f"{vid}_completed_full.mp4"]:
                        output_file = self.output_dir / pattern
                        if output_file.exists():
                            output_file.unlink()
                            print(f"  Deleting old file: {pattern}")
                    # Delete the segment files
                    for seg_file in self.output_dir.glob(f"{vid}_completed_segment_*.mp4"):
                        seg_file.unlink()
                        print(f"  Deleting segment file: {seg_file.name}")
                
                if force_video_ids:
                    self.save_progress()
            
            # Automatically detect completed files in the output directory
            self.update_progress_from_files()
        
        success_count = 0
        skip_count = 0
        processed_count = 0
        
        # Compute the number of videos that actually have to be processed
        total_videos = len(self.videos)
        
        # Pre-compute the list of videos to process (excluding completed single-segment videos)
        videos_to_process = []
        for video_info in self.videos:
            video_id = video_info.get("video_id")
            if not video_id:
                continue
            
            # Check whether multi-segment processing is needed
            missing_duration_ms, needs_completion = self.calculate_completion_duration(video_info)
            if needs_completion:
                segments = self.split_video_segments(missing_duration_ms)
                needs_multi_segment = len(segments) > 1
            else:
                needs_multi_segment = False
            
            # If completed, check whether re-processing is needed
            if video_id in self.completed_videos:
                # With --force, force re-processing (remove from completed_videos)
                if self.args.force:
                    # Remove from the completed list to force re-processing
                    self.completed_videos.discard(video_id)
                    videos_to_process.append(video_info)
                else:
                    # Without --force, skip completed videos
                    continue
            else:
                # Not completed yet, needs processing
                videos_to_process.append(video_info)
        
        remaining_count = len(videos_to_process)
        print(f"Processing plan: {remaining_count} videos to process (of {total_videos})")
        if self.args.force:
            print(f"  Force mode: multi-segment videos will be re-processed (using Long Video Generation)")
        
        for i, video_info in enumerate(videos_to_process):
            video_id = video_info.get("video_id", f"video_{i+1}")
            
            # Check whether multi-segment processing is needed
            missing_duration_ms, needs_completion = self.calculate_completion_duration(video_info)
            if needs_completion:
                segments = self.split_video_segments(missing_duration_ms)
                needs_multi_segment = len(segments) > 1
            else:
                needs_multi_segment = False
            
            # Completed and multi-segment means a forced re-processing
            if video_id in self.completed_videos and needs_multi_segment:
                print(f"\nForced re-processing of multi-segment video: {video_id} (using Long Video Generation)")
            
            processed_count += 1
            progress_percent = (processed_count / remaining_count) * 100 if remaining_count > 0 else 100
            print(f"\nProgress: {processed_count}/{remaining_count} ({progress_percent:.1f}%) - {video_id}")
            
            try:
                success = self.process_video_completion(video_info)
                if success:
                    success_count += 1
                else:
                    skip_count += 1
            except Exception as e:
                print(f"Error while processing the video: {e}")
                skip_count += 1
        
        print(f"\nDone:")
        print(f"  Succeeded: {success_count}")
        print(f"  Skipped/failed: {skip_count}")
        print(f"  Total: {len(self.videos)}")
        print(f"  Progress saved: {self.progress_file}")


class RoundRobinAccelerator:
    """Schedule round-robin by segment index and reuse loaded models as much as possible to increase throughput."""
    def __init__(self, manager: SimpleVideoCompletion):
        self.m = manager

    def _map_model_fps(self, original_fps: float) -> int:
        return 16 if float(original_fps) >= 16 else 10

    def _map_model_resolution(self, video_info: dict) -> str:
        original_meta = video_info.get("original_meta", {})
        processing_info = video_info.get("processing_info", {})
        width = original_meta.get("width") or processing_info.get("width")
        height = original_meta.get("height") or processing_info.get("height")
        try:
            width = int(width) if width is not None else None
            height = int(height) if height is not None else None
        except Exception:
            width, height = None, None
        if width and height:
            max_dimension = max(width, height)
            return "720" if max_dimension > 768 else "480"
        return H100_CONFIG["resolution"]

    def _build_setup_args(self, resolution: str, fps: int):
        class Args:
            pass
        a = Args()
        a.model_size = getattr(self.m.args, "model_size", H100_CONFIG["model_size"]) or H100_CONFIG["model_size"]
        a.resolution = resolution
        a.fps = int(fps)
        a.aspect_ratio = "16:9"
        a.disable_guardrail = getattr(self.m.args, "disable_guardrail", False)
        a.disable_prompt_refiner = False
        a.offload_guardrail = True
        a.offload_prompt_refiner = True
        a.offload_text_encoder = False
        a.downcast_text_encoder = False
        a.save_path = str(self.m.output_dir)
        a.num_gpus = 1
        a.seed = H100_CONFIG["seed"]
        a.load_ema = False
        a.dit_path = None
        # Optional features
        a.natten = getattr(self.m.args, "natten", False)
        return a

    def _ensure_conditioning_for_segment(self, batch_entry: dict) -> Tuple[str, int, Optional[Path]]:
        seg_idx = batch_entry["segment_info"]["segment_index"]
        video_id = batch_entry["segment_info"]["original_video_id"]
        # By default use the input provided by batch_entry
        input_path = batch_entry.get("input_video")
        tmp_cond = None
        # Choose the number of conditioning frames
        # For later segments, create a conditioning input from the tail frames of the previous output
        if seg_idx > 0 and video_id:
            prev_out = self.m.output_dir / f"{video_id}_completed_segment_{seg_idx:02d}.mp4"
            # Use the target frame rate as the frame sampling reference
            target_fps = float(batch_entry.get("target_fps", H100_CONFIG["fps"]))
            # Choose the number of tail frames: 5 preferred; otherwise all frames, and 1 frame is chosen downstream
            prev_frame_count = self.m.get_video_frame_count(str(prev_out))
            tail_frames = H100_CONFIG["num_conditional_frames"] if prev_frame_count >= H100_CONFIG["num_conditional_frames"] else max(1, prev_frame_count)
            tmp_cond = self.m.output_dir / f"temp_{video_id}_cond_tail_seg_{seg_idx+1:02d}.mp4"
            ok = self.m.create_tail_conditioning_clip(prev_out, target_fps, tail_frames, tmp_cond)
            if ok:
                input_path = str(tmp_cond)
        # Decide whether to use 1 or 5 conditioning frames
        actual_frames = self.m.get_video_frame_count(str(input_path))
        num_conditional_frames = H100_CONFIG["num_conditional_frames"] if actual_frames >= H100_CONFIG["num_conditional_frames"] else 1
        return str(input_path), num_conditional_frames, tmp_cond

    def run_round_robin(self):
        videos = self.m.videos
        print(f"Round-robin mode: {len(videos)} videos")
        # Pre-compute the segments and entries of every video
        per_video_entries: Dict[str, List[dict]] = {}
        max_segments = 0
        total_planned_segments = 0
        total_existing_segments = 0
        fully_completed_videos: List[str] = []
        for video in videos:
            vid = video.get("video_id")
            if not vid:
                continue
            if vid in self.m.completed_videos and not self.m.args.force:
                continue
            missing_ms, needs = self.m.calculate_completion_duration(video)
            if not needs:
                self.m.completed_videos.add(vid)
                continue
            segments = self.m.split_video_segments(missing_ms)
            entries = self.m.create_batch_json(video, segments)
            per_video_entries[vid] = entries
            max_segments = max(max_segments, len(entries))
            # Count existing segments and total segments
            total_planned_segments += len(entries)
            exist_flags = []
            for e in entries:
                exists = Path(e["output_video"]).exists()
                if exists and not self.m.args.force:
                    total_existing_segments += 1
                exist_flags.append(exists)
            if all(exist_flags) and not self.m.args.force:
                fully_completed_videos.append(vid)

        # Pre-round summary: print the videos to skip and the overall progress
        if total_planned_segments > 0:
            print(f"Pre-round statistics: {total_planned_segments} segments planned, {total_existing_segments} existing, {total_planned_segments - total_existing_segments} to generate")
        if fully_completed_videos:
            preview = ", ".join(fully_completed_videos[:20])
            more = "" if len(fully_completed_videos) <= 20 else f" and {len(fully_completed_videos)} videos in total"
            print(f"Will skip (all segments exist): {preview}{more}")

        # Process in rounds: round k only processes segment k of every video (if it exists)
        # Cache the pipelines loaded for each configuration; each is loaded only once during the whole job
        pipe_cache: Dict[Tuple[str, int], any] = {}
        processed_segments = total_existing_segments
        for seg_idx in range(max_segments):
            print(f"\nStarting round {seg_idx+1}: processing segment {seg_idx+1} of all videos")
            # Group by (resolution, fps) to load as few models as possible
            groups: Dict[Tuple[str, int], List[Tuple[dict, dict]]] = {}
            for video in videos:
                vid = video.get("video_id")
                if not vid or vid not in per_video_entries:
                    continue
                entries = per_video_entries[vid]
                if seg_idx >= len(entries):
                    continue
                be = entries[seg_idx]
                # Skip if it already exists
                if Path(be["output_video"]).exists() and not self.m.args.force:
                    continue
                # Infer the model configuration
                model_fps = self._map_model_fps(be.get("target_fps", H100_CONFIG["fps"]))
                model_res = self._map_model_resolution(video)
                key = (model_res, model_fps)
                groups.setdefault(key, []).append((be, video))

            if not groups:
                print("  No pending segments in this round, skipping")
                continue

            # Load the model group by group and process
            for (res, fps) in sorted(groups.keys()):
                print(f"  Using model: {H100_CONFIG['model_size']} @ {res}p/{fps}fps (loaded on first use)")
                pipe = pipe_cache.get((res, fps))
                if pipe is None:
                    setup_args = self._build_setup_args(resolution=res, fps=fps)
                    pipe = setup_pipeline(setup_args)
                    pipe_cache[(res, fps)] = pipe
                try:
                    for (batch_entry, video_info) in groups[(res, fps)]:
                        vid = batch_entry["segment_info"]["original_video_id"]
                        out_path = Path(batch_entry["output_video"])    
                        if out_path.exists() and not self.m.args.force:
                            print(f"    Skipping completed: {out_path.name}")
                            processed_segments += 1
                            # Simple progress bar
                            if total_planned_segments > 0:
                                done = processed_segments
                                pct = int((done / total_planned_segments) * 100)
                                bar_len = 30
                                filled = int(bar_len * done / total_planned_segments)
                                bar = "█" * filled + "·" * (bar_len - filled)
                                print(f"    Progress: [{bar}] {done}/{total_planned_segments} ({pct}%)")
                            continue
                        # Make sure chained segments have a conditioning input
                        input_path, num_cf, tmp_cond = self._ensure_conditioning_for_segment(batch_entry)
                        # Run one generation
                        if not self.m.args.dry_run:
                            ok = process_single_generation(
                                pipe=pipe,
                                input_path=input_path,
                                prompt=batch_entry.get("prompt", ""),
                                output_path=batch_entry["output_video"],
                                negative_prompt=batch_entry.get("negative_prompt", NEGATIVE_PROMPT),
                                aspect_ratio="16:9",
                                num_conditional_frames=num_cf,
                                guidance=H100_CONFIG["guidance"],
                                seed=H100_CONFIG["seed"],
                                benchmark=False,
                                use_cuda_graphs=getattr(self.m.args, "use_cuda_graphs", False),
                            )
                            if not ok:
                                print(f"    Segment generation failed: {out_path.name}")
                                continue
                            # Post-process to align fps/duration/resolution
                            # For consistency, create a temporary JSON path and pass it to the existing post-processing logic
                            tmp_json = self.m.output_dir / f"temp_{vid}_segment_{batch_entry['segment_info']['segment_index']+1:02d}.json"
                            with open(tmp_json, "w", encoding="utf-8") as f:
                                json.dump([batch_entry], f, indent=2, ensure_ascii=False)
                            self.m.postprocess_video(batch_entry, tmp_json)
                            tmp_json.unlink(missing_ok=True)
                            processed_segments += 1
                            if total_planned_segments > 0:
                                done = processed_segments
                                pct = int((done / total_planned_segments) * 100)
                                bar_len = 30
                                filled = int(bar_len * done / total_planned_segments)
                                bar = "█" * filled + "·" * (bar_len - filled)
                                print(f"    Progress: [{bar}] {done}/{total_planned_segments} ({pct}%)")
                        else:
                            print(f"    Dry run: {out_path.name}")
                        # Clean up the temporary conditioning clips
                        if tmp_cond is not None:
                            Path(tmp_cond).unlink(missing_ok=True)
                finally:
                    # Keep the cached pipes until all rounds are finished, then release them together
                    pass

        # Merge the multi-segment videos that need merging
        for video in videos:
            vid = video.get("video_id")
            if not vid or vid not in per_video_entries:
                continue
            entries = per_video_entries[vid]
            if len(entries) > 1:
                # Check whether all segments are complete
                all_done = all(Path(e["output_video"]).exists() for e in entries)
                if all_done and not self.m.args.dry_run:
                    final = self.m.concat_full_video(video, num_segments=len(entries))
                    if final is not None:
                        self.m.completed_videos.add(vid)
                        self.m.save_progress()

        # Release the cached pipelines and GPU memory together
        try:
            for key, p in pipe_cache.items():
                del p
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

def parse_args():
    parser = argparse.ArgumentParser(description="Simple video completion script - H100 optimized")
    parser.add_argument("--model_size", default=H100_CONFIG["model_size"], help="Model size, e.g. 2B or 14B")
    parser.add_argument("--metadata_json", required=True, help="Path of the processing metadata JSON file")
    parser.add_argument("--input_dir", required=True, help="Input video directory")
    parser.add_argument("--output_dir", required=True, help="Output video directory")
    parser.add_argument("--resume", action="store_true", help="Resume mode")
    parser.add_argument("--force", action="store_true", help="Force re-generation of existing files")
    parser.add_argument("--dry_run", action="store_true", help="Only create the batch JSON, do not run the model")
    parser.add_argument("--no_split", action="store_true", help="Disable automatic segmentation (by default videos longer than 5 s are generated chained in several segments)")
    parser.add_argument("--video_ids", nargs="*", help="List of video IDs to process")
    parser.add_argument("--disable_guardrail", action="store_true", help="Disable the Guardrail safety check")
    parser.add_argument("--round_robin", action="store_true", help="Round-robin scheduling by segment index (segment 1 of all videos first, then segment 2, ...), reusing loaded models for speed")
    parser.add_argument("--natten", action="store_true", help="Enable the NATTEN sparse attention variant")
    parser.add_argument("--use_cuda_graphs", action="store_true", help="Enable CUDA Graphs during inference")
    parser.add_argument("--annotation_dir", default="contrastive_videos/QAs", help="Directory with <video_id>/<video_id>_annotation.json (used to read the camera view)")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use (multi-GPU acceleration, default 1)")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Validate the input files
    if not os.path.exists(args.metadata_json):
        print(f"Metadata file does not exist: {args.metadata_json}")
        return 1
    
    if not os.path.exists(args.input_dir):
        print(f"Input directory does not exist: {args.input_dir}")
        return 1
    
    # Create the manager and run
    manager = SimpleVideoCompletion(args)
    
    # If specific video IDs/file names were given, filter (several input forms are supported)
    if args.video_ids:
        # Pre-build a video_id -> video_info index
        id_to_video = {v.get("video_id"): v for v in manager.videos}

        def to_canonical_id(token: str) -> Optional[str]:
            # 1) take the basename
            base = os.path.basename(token)
            # 2) strip the extension
            base = os.path.splitext(base)[0]
            # 3) strip common suffixes: _completed, _completed_segment_XX
            base = re.sub(r"_completed_segment_\d+$", "", base)
            base = re.sub(r"_completed$", "", base)
            # 4) if it still does not match, try it unchanged
            if base in id_to_video:
                return base
            # 5) try the original token directly (without basename; the user may pass the video_id directly)
            if token in id_to_video:
                return token
            return None

        requested = []
        resolved: List[dict] = []
        for tok in args.video_ids:
            requested.append(tok)
            cid = to_canonical_id(tok)
            if cid is not None:
                resolved.append(id_to_video[cid])

        if not resolved:
            # Suggest possible candidates with a simple startswith guess
            sample_ids = list(id_to_video.keys())[:10]
            print("No matching video ID found. Please pass a video_id from the metadata, or the corresponding output/input file name.")
            print("Example available IDs (first 10):", ", ".join(sample_ids))
            print("You passed:", ", ".join(requested))
            return 1

        manager.videos = resolved
        print(f"Processing {len(manager.videos)} specified videos after filtering")
    
    if getattr(args, "round_robin", False):
        # Use round-robin scheduling by segment index and a persistent pipeline for speed
        RoundRobinAccelerator(manager).run_round_robin()
    else:
        manager.run()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

