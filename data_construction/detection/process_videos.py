import argparse
import os
import sys
from pathlib import Path
import subprocess

ap = argparse.ArgumentParser(description="Run yolo_detection_tracking.py on every video in a directory.")
ap.add_argument("--videos-dir", required=True, help="directory with the input videos")
ap.add_argument("--output-dir", required=True, help="directory for the detection/tracking JSON results")
ap.add_argument("--model", default="rtdetr-l.pt", help="detector weights (ultralytics downloads rtdetr-l.pt automatically)")
ap.add_argument("--reid", default="yolo11n-cls.pt", help="ReID weights")
ap.add_argument("--conf", default="0.2", help="detection confidence threshold")
ap.add_argument("--hz", default="10", help="sampling rate in Hz")
ap.add_argument("--tracker", default="bytetrack")
args = ap.parse_args()

videos_dir = args.videos_dir
output_dir = args.output_dir
script = Path(__file__).resolve().parent / "yolo_detection_tracking.py"

# Make sure the output directory exists
os.makedirs(output_dir, exist_ok=True)

# Collect all video files
video_extensions = {'.mp4', '.mov', '.avi', '.mkv'}
video_files = [
    f for f in os.listdir(videos_dir)
    if Path(f).suffix.lower() in video_extensions
]

print(f"🎬 Found {len(video_files)} videos to process")

# Process each video
for i, video_name in enumerate(video_files, 1):
    video_path = os.path.join(videos_dir, video_name)
    print(f"\n📹 Processing video {i}/{len(video_files)}: {video_name}")
    
    cmd = [
        sys.executable, str(script),
        video_path,
        "-o", output_dir,
        "-m", args.model,
        "-c", args.conf,
        "--hz", args.hz,
        "--tracker", args.tracker,
        "--reid", args.reid
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ Processed: {video_name}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to process {video_name}: {e}")
