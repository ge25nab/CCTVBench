#!/usr/bin/env python3
"""
Batch Video Processing Script

This script processes all videos in a specified input directory and organizes
outputs by creating individual folders for each video.

Usage:
    python batch_video_processor.py --input /path/to/videos --output /path/to/results
"""

import os
import argparse
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

def get_video_files(input_dir: str) -> List[str]:
    """Get all video files from input directory"""
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.flv', '.wmv'}
    video_files = []
    
    for file_path in Path(input_dir).rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in video_extensions:
            video_files.append(str(file_path))
    
    return sorted(video_files)

def create_video_output_structure(output_base: str, video_path: str) -> Dict[str, str]:
    """Create output directory structure for a single video"""
    video_name = Path(video_path).stem
    video_output_dir = os.path.join(output_base, video_name)
    
    structure = {
        "video_dir": video_output_dir,
        "yolo_results": os.path.join(video_output_dir, "yolo_results"),
        "annotations": os.path.join(video_output_dir, "annotations"),
        "frames_cache": os.path.join(video_output_dir, "frames_cache"),
        "logs": os.path.join(video_output_dir, "logs")
    }
    
    # Create all directories
    for dir_path in structure.values():
        os.makedirs(dir_path, exist_ok=True)
    
    return structure

def process_single_video(video_path: str, output_structure: Dict[str, str], 
                        confidence: float = 0.5, interval_ms: int = 1000,
                        enable_tracking: bool = True, process_every_frame: bool = False) -> Dict[str, Any]:
    """Process a single video with YOLO detection and tracking"""
    
    video_name = Path(video_path).stem
    log_file = os.path.join(output_structure["logs"], f"{video_name}_processing.log")
    
    print(f"🎥 Processing: {video_name}")
    
    # Build YOLO command
    cmd = [
        "python", "yolo_detection_tracking.py",
        video_path,
        "-o", output_structure["yolo_results"],
        "-c", str(confidence),
        "-i", str(interval_ms)
    ]
    
    if not enable_tracking:
        cmd.append("--no-tracking")
    
    if process_every_frame:
        cmd.append("--every-frame")
    
    # Run YOLO processing
    start_time = time.time()
    
    try:
        with open(log_file, "w") as log:
            log.write(f"Processing started: {datetime.now().isoformat()}\n")
            log.write(f"Command: {' '.join(cmd)}\n\n")
            log.flush()
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=3600  # 1 hour timeout per video
            )
            
            processing_time = time.time() - start_time
            
            log.write(f"Processing completed: {datetime.now().isoformat()}\n")
            log.write(f"Processing time: {processing_time:.2f} seconds\n")
            log.write(f"Return code: {result.returncode}\n\n")
            log.write("STDOUT:\n")
            log.write(result.stdout)
            log.write("\nSTDERR:\n")
            log.write(result.stderr)
        
        if result.returncode == 0:
            print(f"✅ {video_name} - Completed in {processing_time:.1f}s")
            
            # Try to load and return statistics
            yolo_result_file = os.path.join(output_structure["yolo_results"], f"{video_name}_yolo_results.json")
            if os.path.exists(yolo_result_file):
                with open(yolo_result_file, "r") as f:
                    yolo_data = json.load(f)
                return {
                    "status": "success",
                    "processing_time": processing_time,
                    "statistics": yolo_data.get("statistics", {}),
                    "log_file": log_file
                }
            else:
                return {
                    "status": "success",
                    "processing_time": processing_time,
                    "statistics": {},
                    "log_file": log_file,
                    "note": "YOLO results file not found"
                }
        else:
            print(f"❌ {video_name} - Failed (see log: {log_file})")
            return {
                "status": "failed",
                "processing_time": processing_time,
                "error": result.stderr,
                "log_file": log_file
            }
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {video_name} - Timeout (1 hour limit)")
        return {
            "status": "timeout",
            "processing_time": 3600,
            "error": "Processing timeout (1 hour limit)",
            "log_file": log_file
        }
    except Exception as e:
        print(f"💥 {video_name} - Error: {str(e)}")
        return {
            "status": "error",
            "processing_time": time.time() - start_time,
            "error": str(e),
            "log_file": log_file
        }

def save_batch_summary(output_base: str, results: Dict[str, Any]) -> str:
    """Save batch processing summary"""
    summary_file = os.path.join(output_base, "batch_processing_summary.json")
    
    summary_data = {
        "batch_info": {
            "processing_timestamp": datetime.now().isoformat(),
            "total_videos": len(results),
            "successful": len([r for r in results.values() if r["status"] == "success"]),
            "failed": len([r for r in results.values() if r["status"] == "failed"]),
            "timeout": len([r for r in results.values() if r["status"] == "timeout"]),
            "error": len([r for r in results.values() if r["status"] == "error"])
        },
        "results": results
    }
    
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)
    
    return summary_file

def main():
    parser = argparse.ArgumentParser(description="Batch process videos with YOLO detection and tracking")
    parser.add_argument("--input", "-i", default="./videos", help="Input directory containing videos")
    parser.add_argument("--output", "-o", default="./traffic_annotations/", help="Output base directory")
    parser.add_argument("--confidence", "-c", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--interval", type=int, default=1000, help="Detection interval in ms")
    parser.add_argument("--no-tracking", action="store_true", help="Disable object tracking")
    parser.add_argument("--every-frame", action="store_true", help="Process every frame (overrides interval)")
    parser.add_argument("--max-videos", type=int, help="Maximum number of videos to process (for testing)")
    parser.add_argument("--start-from", type=int, default=0, help="Start from video index (for resuming)")
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.input):
        print(f"❌ Input directory not found: {args.input}")
        return
    
    # Get all video files
    video_files = get_video_files(args.input)
    if not video_files:
        print(f"❌ No video files found in: {args.input}")
        return
    
    # Apply start-from and max-videos filters
    if args.start_from > 0:
        video_files = video_files[args.start_from:]
        print(f"📍 Starting from video index {args.start_from}")
    
    if args.max_videos:
        video_files = video_files[:args.max_videos]
        print(f"🔢 Limited to {args.max_videos} videos")
    
    print(f"🎬 Found {len(video_files)} videos to process")
    print(f"📁 Input: {args.input}")
    print(f"📁 Output: {args.output}")
    
    # Create base output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Process each video
    results = {}
    total_start_time = time.time()
    
    for i, video_path in enumerate(video_files, 1):
        video_name = Path(video_path).stem
        print(f"\n[{i}/{len(video_files)}] Processing: {video_name}")
        
        # Create output structure for this video
        output_structure = create_video_output_structure(args.output, video_path)
        
        # Process the video
        result = process_single_video(
            video_path, 
            output_structure,
            confidence=args.confidence,
            interval_ms=args.interval,
            enable_tracking=not args.no_tracking,
            process_every_frame=args.every_frame
        )
        
        results[video_name] = {
            "video_path": video_path,
            "output_directory": output_structure["video_dir"],
            **result
        }
        
        # Print progress
        successful = len([r for r in results.values() if r["status"] == "success"])
        print(f"📊 Progress: {i}/{len(video_files)} | Success: {successful} | Failed: {i-successful}")
    
    # Calculate total time
    total_time = time.time() - total_start_time
    
    # Save summary
    summary_file = save_batch_summary(args.output, results)
    
    # Print final statistics
    successful = len([r for r in results.values() if r["status"] == "success"])
    failed = len([r for r in results.values() if r["status"] != "success"])
    
    print(f"\n{'='*60}")
    print(f"🎉 BATCH PROCESSING COMPLETED")
    print(f"{'='*60}")
    print(f"📊 Total videos: {len(results)}")
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📄 Summary saved: {summary_file}")
    
    if failed > 0:
        print(f"\n❌ Failed videos:")
        for name, result in results.items():
            if result["status"] != "success":
                print(f"   - {name}: {result['status']} ({result.get('error', 'Unknown error')})")

if __name__ == "__main__":
    main()
