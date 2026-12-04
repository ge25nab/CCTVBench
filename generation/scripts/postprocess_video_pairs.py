#!/usr/bin/env python3
"""
Post-process video pairs:
1. Check that resolution, fps and duration are consistent
2. If the durations differ, trim the last frames of the longer video so that they match
3. Write the processed videos to the output directory
4. Output names get a suffix: _positive for the original (accident) video, _negative for the generated counterfactual video
"""
import os
import subprocess
import re
from pathlib import Path
from typing import Tuple, Optional


def get_video_info_detailed(video_path: Path) -> Optional[dict]:
    """
    Get detailed video information: resolution, fps, duration, frame count
    Returns: {
        'width': int,
        'height': int,
        'fps': float,
        'duration': float,  # seconds
        'frame_count': int
    }
    """
    width, height, fps, duration, frame_count = None, None, None, None, None
    
    # First try ffprobe for resolution and frame rate
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate',
            '-of', 'csv=p=0',
            str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = result.stdout.strip().split(',')
        
        if len(parts) >= 3:
            width = int(parts[0])
            height = int(parts[1])
            r_frame_rate = parts[2]  # e.g. "25/1"
            
            # Parse the frame rate
            if r_frame_rate and '/' in r_frame_rate:
                num, den = map(int, r_frame_rate.split('/'))
                fps = num / den if den != 0 else None
            elif r_frame_rate:
                try:
                    fps = float(r_frame_rate)
                except:
                    pass
    except Exception:
        pass
    
    # Get the duration (from the format level)
    try:
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        duration_str = result.stdout.strip()
        if duration_str:
            duration = float(duration_str)
    except Exception:
        pass
    
    # If ffprobe fails, fall back to ffmpeg
    if width is None or height is None or fps is None or duration is None:
        try:
            cmd = [
                'ffmpeg', '-i', str(video_path), '-f', 'null', '-'
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, stderr=subprocess.STDOUT)
            
            # Parse the output
            for line in result.stdout.split('\n') + result.stderr.split('\n'):
                if 'Stream' in line and 'Video' in line:
                    # Parse the resolution
                    if width is None or height is None:
                        match = re.search(r'(\d+)x(\d+)', line)
                        if match:
                            width = int(match.group(1))
                            height = int(match.group(2))
                    
                    # Parse the fps
                    if fps is None:
                        fps_match = re.search(r'(\d+(?:\.\d+)?)\s*fps', line)
                        if fps_match:
                            fps = float(fps_match.group(1))
                
                # Parse the duration
                if duration is None and 'Duration:' in line:
                    duration_match = re.search(r'Duration:\s*(\d+):(\d+):(\d+\.\d+)', line)
                    if duration_match:
                        hours = int(duration_match.group(1))
                        minutes = int(duration_match.group(2))
                        seconds = float(duration_match.group(3))
                        duration = hours * 3600 + minutes * 60 + seconds
        except Exception:
            pass
    
    # Compute the frame count (if fps and duration are both known)
    if fps and duration:
        frame_count = int(fps * duration)
    
    if width and height:
        return {
            'width': width,
            'height': height,
            'fps': fps,
            'duration': duration,
            'frame_count': frame_count
        }
    
    return None


def get_basename(filename: str) -> str:
    """Extract the base name of a file (strip the _cosmos_full suffix and the .mp4 extension)"""
    basename = filename.replace('_cosmos_full.mp4', '').replace('.mp4', '')
    return basename


def process_single_video(
    input_path: Path,
    output_path: Path,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    target_fps: Optional[float] = None,
    target_duration: Optional[float] = None
) -> bool:
    """
    Process a single video: unify resolution, fps and duration
    """
    # Make sure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build the filter
    filters = []
    if target_width and target_height:
        filters.append(f'scale={target_width}:{target_height}')
    if target_fps:
        filters.append(f'fps={target_fps}')
    
    # Build the command
    cmd = ['ffmpeg', '-y', '-i', str(input_path)]
    
    if target_duration:
        cmd.extend(['-t', str(target_duration)])
    
    if filters:
        filter_str = ','.join(filters)
        cmd.extend(['-vf', filter_str])
    
    cmd.extend([
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        str(output_path)
    ])
    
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
            error_lines = e.stderr.strip().split('\n')
            print(f"  Error message: {error_lines[-5:]}")
        return False


def process_video_pair(
    video1_path: Path,
    video2_path: Path,
    output1_path: Path,
    output2_path: Path,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    target_fps: Optional[float] = None,
    target_duration: Optional[float] = None
) -> bool:
    """
    Process a video pair: unify resolution, fps and duration
    If the durations differ, truncate the longer video
    """
    # Process the two videos separately
    success1 = process_single_video(
        video1_path, output1_path,
        target_width, target_height, target_fps, target_duration
    )
    
    success2 = process_single_video(
        video2_path, output2_path,
        target_width, target_height, target_fps, target_duration
    )
    
    return success1 and success2


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Post-process original/generated video pairs")
    parser.add_argument("--generated_dir", required=True, help="Directory with the generated *_cosmos_full.mp4 videos (written as _negative)")
    parser.add_argument("--original_dir", required=True, help="Directory with the original full-length videos (written as _positive)")
    parser.add_argument("--output_dir", required=True, help="Output video_full directory")
    args = parser.parse_args()
    dir1 = args.generated_dir  # generated videos -> _negative
    dir2 = args.original_dir  # original videos -> _positive
    output_dir = args.output_dir
    
    # Check that ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: ffmpeg or ffprobe not found, please install it first")
        print("Install with: sudo apt-get install ffmpeg or conda install ffmpeg")
        return
    
    dir1_path = Path(dir1)
    dir2_path = Path(dir2)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Build the file maps
    files1 = {get_basename(f.name): f for f in dir1_path.glob('*.mp4')}
    files2 = {get_basename(f.name): f for f in dir2_path.glob('*.mp4')}
    
    common_basenames = sorted(set(files1.keys()) & set(files2.keys()))
    
    print("=" * 80)
    print("Video pair post-processing")
    print("=" * 80)
    print(f"Directory 1 (generated, written as _negative): {dir1}")
    print(f"Directory 2 (original, written as _positive): {dir2}")
    print(f"Output directory: {output_dir}")
    print(f"Pairs to process: {len(common_basenames)}")
    print()
    
    success_count = 0
    fail_count = 0
    inconsistent_count = 0
    
    for idx, basename in enumerate(common_basenames, 1):
        file1 = files1[basename]
        file2 = files2[basename]
        output_file1 = output_path / f"{basename}_negative.mp4"
        output_file2 = output_path / f"{basename}_positive.mp4"
        
        print(f"[{idx}/{len(common_basenames)}] Processing: {basename}")
        
        # Check whether the output files already exist
        if output_file1.exists() and output_file2.exists():
            print(f"  Skipping existing files")
            success_count += 1
            continue
        
        # Get the video information
        info1 = get_video_info_detailed(file1)
        info2 = get_video_info_detailed(file2)
        
        if info1 is None or info2 is None:
            print(f"  Failed: cannot get video information")
            fail_count += 1
            continue
        
        # Check consistency
        width_match = info1['width'] == info2['width']
        height_match = info1['height'] == info2['height']
        fps_match = abs(info1['fps'] - info2['fps']) < 0.01 if (info1['fps'] and info2['fps']) else False
        duration_match = abs(info1['duration'] - info2['duration']) < 0.1 if (info1['duration'] and info2['duration']) else False
        
        print(f"  Video 1: {info1['width']}x{info1['height']}, fps={info1['fps']:.2f}, duration={info1['duration']:.2f}s")
        print(f"  Video 2: {info2['width']}x{info2['height']}, fps={info2['fps']:.2f}, duration={info2['duration']:.2f}s")
        
        if not (width_match and height_match and fps_match and duration_match):
            inconsistent_count += 1
            print(f"  Warning: inconsistency detected:")
            if not width_match:
                print(f"    Width differs: {info1['width']} vs {info2['width']}")
            if not height_match:
                print(f"    Height differs: {info1['height']} vs {info2['height']}")
            if not fps_match:
                print(f"    FPS differs: {info1['fps']:.2f} vs {info2['fps']:.2f}")
            if not duration_match:
                print(f"    Duration differs: {info1['duration']:.2f}s vs {info2['duration']:.2f}s")
        
        # Choose the target parameters (the larger value or the value of the first video)
        target_width = max(info1['width'], info2['width'])
        target_height = max(info1['height'], info2['height'])
        target_fps = info1['fps'] if info1['fps'] else info2['fps']
        # Use the shorter duration
        if info1['duration'] and info2['duration']:
            target_duration = min(info1['duration'], info2['duration'])
        else:
            target_duration = info1['duration'] or info2['duration']
        
        # Make sure the values are even (required by ffmpeg)
        if target_width % 2 != 0:
            target_width += 1
        if target_height % 2 != 0:
            target_height += 1
        
        print(f"  Target: {target_width}x{target_height}, fps={target_fps:.2f}, duration={target_duration:.2f}s")
        
        # Process the video pair
        if process_video_pair(
            file1, file2,
            output_file1, output_file2,
            target_width, target_height, target_fps, target_duration
        ):
            print(f"  OK")
            success_count += 1
        else:
            print(f"  Failed")
            fail_count += 1
        
        print()
    
    print("=" * 80)
    print("Post-processing finished")
    print("=" * 80)
    print(f"Succeeded: {success_count}/{len(common_basenames)}")
    print(f"Failed: {fail_count}/{len(common_basenames)}")
    print(f"Inconsistent pairs: {inconsistent_count}/{len(common_basenames)}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()

