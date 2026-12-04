#!/usr/bin/env python3
"""
Post-processing: unify generated videos to the target duration and fps.

Approach:
- Read the batch JSON (target_duration_ms and target_fps were written at generation time)
- Resample every output video with ffmpeg:
  1) set the frame rate to target_fps
  2) trim/extend exactly with -t (optionally freeze the last frame if the video is too short)

Notes:
- Truly "completing" content must come from the generation model; this script only aligns container duration and fps.
- To pad a too-short video with a frozen last frame, pass --pad_last_frame; otherwise it is only trimmed to the shortest valid length.
"""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Postprocess generated videos to enforce target duration and fps")
    # Batch mode: read multiple entries from the JSON
    p.add_argument("--batch_json", required=False, help="Batch JSON used for generation (contains output_video, target_duration_ms, target_fps)")
    # Single-file mode: pass one file and its parameters directly
    p.add_argument("--output_video", required=False, help="Single output video path to postprocess")
    p.add_argument("--target_fps", type=float, required=False, help="Target FPS for the output video")
    p.add_argument("--target_duration_ms", type=int, required=False, help="Target duration in milliseconds for the output video")
    p.add_argument("--work_dir", default="", help="Directory prefix if paths in JSON are relative")
    p.add_argument("--target_width", type=int, default=None, help="Optional: force output width before concat")
    p.add_argument("--target_height", type=int, default=None, help="Optional: force output height before concat")
    p.add_argument("--pad_last_frame", action="store_true", help="Pad with last frame if output is shorter than target duration")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    p.add_argument("--dry_run", action="store_true", help="Print planned operations without running ffmpeg")
    return p.parse_args()


def run_ffmpeg(cmd: list) -> None:
    """Run an ffmpeg command and raise on failure"""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        error_msg = result.stderr or result.stdout or "Unknown error"
        raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout, stderr=error_msg)


def enforce_video(output_path: str, target_fps: float, target_duration_ms: int, pad_last_frame: bool, overwrite: bool, target_width: int | None = None, target_height: int | None = None, original_fps: float | None = None, original_width: int | None = None, original_height: int | None = None) -> None:
    # Check that the input file exists
    if not os.path.exists(output_path):
        print(f"    Skipping post-processing: file does not exist {output_path}")
        return
    
    # Write to a temporary file and replace the original on success
    out_tmp = f"{output_path}.tmp_enforce.mp4"

    # Read the actual duration of the input video (seconds)
    try:
        import json as _json
        import subprocess as _sp
        probe = _sp.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "format=duration", "-of", "json", output_path
        ], capture_output=True, text=True, check=True)
        dur_json = _json.loads(probe.stdout or '{}')
        input_seconds = float(dur_json.get("format", {}).get("duration", 0.0))
    except Exception:
        input_seconds = 0.0

    # In seconds
    target_seconds = max(0.0, float(target_duration_ms) / 1000.0)
    extra_seconds = max(0.0, target_seconds - input_seconds)

    # Smart resolution handling: conservative strategy, only remove black bars that Cosmos clearly added, keep black bars that belong to the original video
    # Key principle: black bars in the original video are kept; only extra black bars added by Cosmos are removed
    crop_filter = ""
    scale_filter = ""
    if target_width and target_height:
        # Read the actual resolution of the input video (Cosmos output, may contain black bars)
        try:
            probe_stream = _sp.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "json",
                output_path
            ], capture_output=True, text=True, check=True)
            stream_json = _json.loads(probe_stream.stdout or '{}')
            stream = stream_json.get("streams", [{}])[0]
            input_w = stream.get("width", 0)
            input_h = stream.get("height", 0)
            
            if input_w > 0 and input_h > 0:
                input_aspect = input_w / input_h
                target_aspect = target_width / target_height  # target aspect ratio
                aspect_diff = abs(input_aspect - target_aspect)
                
                if aspect_diff < 0.01:  # aspect ratio matches: no black bars, or they belong to the original, just scale
                    scale_filter = f"scale={target_width}:{target_height}:flags=lanczos"
                    crop_filter = ""  # no crop, keep the original black bars
                    print(f"    Resolution adjustment: {input_w}x{input_h} -> {target_width}x{target_height} (aspect ratio matches, keeping original black bars, scaling only)")
                else:
                    # Aspect ratio differs: Cosmos may have added black bars, or the original video may have them
                    # Conservative strategy: do not crop, scale directly to the target resolution and keep all black bars
                    # This ensures that black bars of the original video are never removed by mistake
                    scale_filter = f"scale={target_width}:{target_height}:force_original_aspect_ratio=disable:flags=lanczos"
                    crop_filter = ""  # no crop, conservative strategy: keep all black bars
                    print(f"    Resolution adjustment: {input_w}x{input_h} -> {target_width}x{target_height} (aspect ratio differs, conservative strategy: no crop, keeping all black bars)")
            else:
                # Input resolution unreadable, use simple scaling
                scale_filter = f"scale={target_width}:{target_height}:flags=lanczos"
                print(f"    Resolution adjustment: output to {target_width}x{target_height} (input resolution unreadable)")
        except Exception:
            # Reading failed, use simple scaling
            scale_filter = f"scale={target_width}:{target_height}:flags=lanczos"
            print(f"    Resolution adjustment: output to {target_width}x{target_height} (read failed)")
    
    # Smart frame-rate handling: if the original frame rate is given, use a smoother conversion
    if original_fps and original_fps != target_fps:
        # Use a smoother frame-rate conversion
        fps_filter = f"fps={target_fps}:round=up"
        print(f"    Frame rate adjustment: {original_fps}fps -> {target_fps}fps")
    else:
        fps_filter = f"fps={target_fps}"

    # Build the optimized filter chain
    filters = []
    if crop_filter:
        filters.append(crop_filter)  # remove black bars first
    if scale_filter:
        filters.append(scale_filter)  # then scale to the target resolution
    
    # Add deinterlace and deflicker filters
    filters.extend([
        "yadif=0:-1:0",  # deinterlace
        "deflicker=mode=pm",  # deflicker
        fps_filter  # frame-rate adjustment
    ])
    
    # If the video needs to be extended, repeat the last frame
    if pad_last_frame and extra_seconds > 0.0001:
        filters.append(f"tpad=stop_mode=clone:stop_duration={extra_seconds}")
        print(f"    Duration padding: extending by {extra_seconds:.3f}s")
    
    vf = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i", output_path,
        "-vf", vf,
        "-an",  # remove audio
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "slow",  # high-quality encoding
        "-crf", "18",  # high quality
        "-tune", "film",  # film tuning
        "-t", str(target_seconds),
        out_tmp,
    ]
    
    print(f"    Running post-processing: {target_width}x{target_height}, {target_fps}fps, {target_seconds:.2f}s")
    try:
        run_ffmpeg(cmd)
        # Check that the temporary file was created and is non-empty
        if not os.path.exists(out_tmp) or os.path.getsize(out_tmp) == 0:
            raise RuntimeError(f"Post-processing failed: temporary file {out_tmp} is empty or missing")
        # Replace the original file
        os.replace(out_tmp, output_path)
        print(f"    Post-processing done: {output_path}")
    except Exception as e:
        # Clean up the failed temporary file
        if os.path.exists(out_tmp):
            try:
                os.remove(out_tmp)
            except Exception:
                pass
        print(f"    Post-processing failed: {e}")
        raise


def main():
    args = parse_args()
    # Assemble the entries: single-file mode first, otherwise read from batch_json
    items = []
    if args.output_video and args.target_fps is not None and args.target_duration_ms is not None:
        items = [{
            "output_video": args.output_video,
            "target_fps": args.target_fps,
            "target_duration_ms": args.target_duration_ms,
        }]
    else:
        if not args.batch_json:
            print("Error: provide --batch_json, or --output_video, --target_fps and --target_duration_ms together")
            return
        with open(args.batch_json, "r", encoding="utf-8") as f:
            items = json.load(f)

    total = len(items)
    if total == 0:
        print("Warning: no entries to process")
        return

    for idx, it in enumerate(items):
        output_video = it.get("output_video")
        target_fps = it.get("target_fps")
        target_duration_ms = it.get("target_duration_ms")
        if not output_video or target_fps is None or target_duration_ms is None:
            print(f"[{idx+1}/{total}] Warning: entry is missing required fields, skipped")
            continue

        # Robust path resolution: if output_video is absolute or already under work_dir, use as-is
        if args.work_dir:
            if os.path.isabs(output_video) or output_video.startswith(os.path.join(args.work_dir, "")):
                out_path = output_video
            else:
                out_path = os.path.join(args.work_dir, output_video)
        else:
            out_path = output_video
        Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

        print(f"[{idx+1}/{total}] Enforcing fps={target_fps}, duration_ms={target_duration_ms} on {out_path}")
        if args.dry_run:
            print("  (dry-run) ffmpeg is not run, only the plan is shown")
            continue
        
        # Get the original settings from the batch entry
        original_fps = it.get("original_fps")
        original_width = it.get("original_width")
        original_height = it.get("original_height")
        
        enforce_video(
            output_path=out_path,
            target_fps=float(target_fps),
            target_duration_ms=int(target_duration_ms),
            pad_last_frame=args.pad_last_frame,
            overwrite=True if args.overwrite else False,
            target_width=args.target_width,
            target_height=args.target_height,
            original_fps=float(original_fps) if original_fps else None,
            original_width=int(original_width) if original_width else None,
            original_height=int(original_height) if original_height else None,
        )


if __name__ == "__main__":
    main()


