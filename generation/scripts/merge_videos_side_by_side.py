#!/usr/bin/env python3
"""
Merge the corresponding videos of the two classes (positive/negative) into one video, stacked vertically and played simultaneously
"""
import os
import subprocess
from pathlib import Path

def get_basename(filename):
    """Extract the base name of a file (strip the _cosmos_full suffix and the .mp4 extension)"""
    basename = filename.replace('_cosmos_full.mp4', '').replace('.mp4', '')
    return basename

def get_basename_from_video_full(filename):
    """Extract the basename from a video_full file name (strip _positive/_negative and .mp4)"""
    basename = filename.replace('_positive.mp4', '').replace('_negative.mp4', '').replace('.mp4', '')
    return basename

def show_video_pairs(video_full_dir):
    """Show the video pairs (positive and negative) in the video_full directory and their file names"""
    from collections import defaultdict
    
    video_full_path = Path(video_full_dir)
    
    if not video_full_path.exists():
        print(f"Error: directory does not exist {video_full_path}")
        return
    
    # Collect all video files
    video_files = list(video_full_path.glob('*.mp4'))
    
    # Group by basename
    videos_by_basename = defaultdict(dict)
    
    for video_file in video_files:
        basename = get_basename_from_video_full(video_file.name)
        
        if '_positive' in video_file.name:
            videos_by_basename[basename]['positive'] = video_file
        elif '_negative' in video_file.name:
            videos_by_basename[basename]['negative'] = video_file
    
    # Statistics
    complete_pairs = []  # complete pairs with both positive and negative
    incomplete_pairs = []  # only positive or only negative
    
    for basename, videos in sorted(videos_by_basename.items()):
        if 'positive' in videos and 'negative' in videos:
            complete_pairs.append((basename, videos))
        else:
            incomplete_pairs.append((basename, videos))
    
    print("=" * 100)
    print(f"{video_full_dir} video pair information")
    print("=" * 100)
    print(f"Total videos: {len(video_files)}")
    print(f"Complete pairs: {len(complete_pairs)}")
    print(f"Incomplete pairs: {len(incomplete_pairs)}")
    print()
    
    # Show complete pairs
    if complete_pairs:
        print("=" * 100)
        print("Complete pairs (positive + negative):")
        print("=" * 100)
        for idx, (basename, videos) in enumerate(complete_pairs, 1):
            positive_file = videos['positive']
            negative_file = videos['negative']
            
            print(f"\n{'=' * 100}")
            print(f"[{idx}/{len(complete_pairs)}] {basename}")
            print(f"{'=' * 100}")
            print(f"  Positive: {positive_file.name}")
            print(f"  Negative: {negative_file.name}")
    
    # Show incomplete pairs
    if incomplete_pairs:
        print("\n" + "=" * 100)
        print("Incomplete pairs:")
        print("=" * 100)
        for idx, (basename, videos) in enumerate(incomplete_pairs, 1):
            print(f"\n{'=' * 100}")
            print(f"[{idx}/{len(incomplete_pairs)}] {basename}")
            print(f"{'=' * 100}")
            if 'positive' in videos:
                print(f"  Positive: {videos['positive'].name}")
            if 'negative' in videos:
                print(f"  Negative: {videos['negative'].name}")
            if 'positive' not in videos and 'negative' not in videos:
                print(f"  (no matching video)")
    
    print("\n" + "=" * 100)
    print("Done")
    print("=" * 100)

def get_video_info(video_path):
    """Get the resolution and duration of a video"""
    # First try ffprobe
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,duration',
            '-of', 'csv=p=0',
            str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = result.stdout.strip().split(',')
        if len(parts) >= 3:
            width = int(parts[0])
            height = int(parts[1])
            duration = float(parts[2]) if parts[2] else None
            return width, height, duration
    except:
        pass
    
    # If ffprobe is unavailable, try ffmpeg
    try:
        cmd = [
            'ffmpeg', '-i', str(video_path), '-f', 'null', '-'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, stderr=subprocess.STDOUT)
        # Parse the resolution from the output
        import re
        for line in result.stdout.split('\n'):
            if 'Stream' in line and 'Video' in line:
                match = re.search(r'(\d+)x(\d+)', line)
                if match:
                    width = int(match.group(1))
                    height = int(match.group(2))
                    return width, height, None
    except:
        pass
    
    return None, None, None

def merge_videos_vertically(video1_path, video2_path, output_path, temp_dir=None):
    """
    Merge two videos vertically with ffmpeg
    """
    video1_path = Path(video1_path)
    video2_path = Path(video2_path)
    output_path = Path(output_path)
    
    # Make sure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get the information of both videos
    w1, h1, d1 = get_video_info(video1_path)
    w2, h2, d2 = get_video_info(video2_path)
    
    # If the video information is unavailable, use scale2ref to match the widths automatically
    if w1 is None or w2 is None:
        # Let scale2ref scale the second video to the width of the first
        cmd = [
            'ffmpeg', '-y',
            '-i', str(video1_path),
            '-i', str(video2_path),
            '-filter_complex',
            '[0:v][1:v]scale2ref[v1_scaled][v0];'
            '[v0][v1_scaled]vstack=inputs=2[v]',
            '-map', '[v]',
            '-c:v', 'libx264',
            '-preset', 'medium',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            str(output_path)
        ]
    else:
        # Unify the width (use the larger width)
        target_width = max(w1, w2)
        
        # Compute the scaled height, keeping the aspect ratio
        scale1_h = int(h1 * target_width / w1)
        scale2_h = int(h2 * target_width / w2)
        
        # Make sure the heights are even (required by ffmpeg)
        if scale1_h % 2 != 0:
            scale1_h += 1
        if scale2_h % 2 != 0:
            scale2_h += 1
        if target_width % 2 != 0:
            target_width += 1
        
        # Build the ffmpeg command
        cmd = [
            'ffmpeg', '-y',
            '-i', str(video1_path),
            '-i', str(video2_path),
            '-filter_complex', 
            f'[0:v]scale={target_width}:{scale1_h}[v0];'
            f'[1:v]scale={target_width}:{scale2_h}[v1];'
            f'[v0][v1]vstack=inputs=2[v]',
            '-map', '[v]',
            '-c:v', 'libx264',
            '-preset', 'medium',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            str(output_path)
        ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Error: ffmpeg failed")
        if e.stderr:
            # Show the last lines of the error message
            error_lines = e.stderr.strip().split('\n')
            print(f"  Error message: {error_lines[-5:]}")
        return False

def merge_videos_horizontally(video1_path, video2_path, output_path):
    """
    Merge two videos side by side with ffmpeg (alternative)
    """
    video1_path = Path(video1_path)
    video2_path = Path(video2_path)
    output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    w1, h1, d1 = get_video_info(video1_path)
    w2, h2, d2 = get_video_info(video2_path)
    
    if w1 is None or w2 is None:
        print(f"  Warning: cannot get video information, skipping")
        return False
    
    # Unify the height
    target_height = max(h1, h2)
    
    # Compute the scaled width
    scale1_w = int(w1 * target_height / h1)
    scale2_w = int(w2 * target_height / h2)
    
    # Make sure the values are even
    if scale1_w % 2 != 0:
        scale1_w += 1
    if scale2_w % 2 != 0:
        scale2_w += 1
    if target_height % 2 != 0:
        target_height += 1
    
    cmd = [
        'ffmpeg', '-y',
        '-i', str(video1_path),
        '-i', str(video2_path),
        '-filter_complex',
        f'[0:v]scale={scale1_w}:{target_height}[v0];'
        f'[1:v]scale={scale2_w}:{target_height}[v1];'
        f'[v0][v1]hstack=inputs=2[v]',
        '-map', '[v]',
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        str(output_path)
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Error: ffmpeg failed: {e.stderr}")
        return False

def main(video_full_dir, output_dir):
    
    # Check that ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: ffmpeg not found, please install it first")
        print("Install with: sudo apt-get install ffmpeg or conda install ffmpeg")
        return
    
    video_full_path = Path(video_full_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not video_full_path.exists():
        print(f"Error: directory does not exist {video_full_path}")
        return
    
    # Collect all video files and group them by basename
    from collections import defaultdict
    videos_by_basename = defaultdict(dict)
    
    for video_file in video_full_path.glob('*.mp4'):
        basename = get_basename_from_video_full(video_file.name)
        
        if '_positive' in video_file.name:
            videos_by_basename[basename]['positive'] = video_file
        elif '_negative' in video_file.name:
            videos_by_basename[basename]['negative'] = video_file
    
    # Only process complete pairs (both positive and negative present)
    complete_pairs = []
    for basename, videos in sorted(videos_by_basename.items()):
        if 'positive' in videos and 'negative' in videos:
            complete_pairs.append((basename, videos))
    
    print("=" * 80)
    print("Video merge tool")
    print("=" * 80)
    print(f"Video directory: {video_full_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Pairs to merge: {len(complete_pairs)}")
    print()
    
    success_count = 0
    fail_count = 0
    
    for idx, (basename, videos) in enumerate(complete_pairs, 1):
        positive_file = videos['positive']
        negative_file = videos['negative']
        output_file = output_path / f"{basename}_merged.mp4"
        
        print(f"[{idx}/{len(complete_pairs)}] Processing: {basename}")
        print(f"  Positive: {positive_file.name}")
        print(f"  Negative: {negative_file.name}")
        
        if output_file.exists():
            print(f"  Skipping existing files")
            success_count += 1
            continue
        
        # positive on top, negative below
        if merge_videos_vertically(positive_file, negative_file, output_file):
            print(f"  OK")
            success_count += 1
        else:
            print(f"  Failed")
            fail_count += 1
    
    print("\n" + "=" * 80)
    print("Merge finished")
    print("=" * 80)
    print(f"Succeeded: {success_count}/{len(complete_pairs)}")
    print(f"Failed: {fail_count}/{len(complete_pairs)}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Stack positive/negative videos vertically for visual inspection")
    parser.add_argument("--video_full_dir", required=True, help="Directory with the *_positive.mp4 / *_negative.mp4 videos")
    parser.add_argument("--output_dir", default="video_contrastive_vertical", help="Output directory for the stacked videos")
    parser.add_argument("--show-pairs", "--show_video_pairs", dest="show_pairs", action="store_true",
                        help="Only list the video pairs instead of merging")
    args = parser.parse_args()

    # With --show-pairs, only print the pair information
    if args.show_pairs:
        show_video_pairs(args.video_full_dir)
    else:
        main(args.video_full_dir, args.output_dir)

