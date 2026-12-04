#!/usr/bin/env python3
"""
Concatenate original video with generated segment parts and enforce original duration.

- Reads originals from contrastive_videos/videos_processed_normal_part_1
- Reads generated parts from output_contrastive_videos (e.g., *_completed_segment_XX.mp4),
  or falls back to a single *_completed.mp4 when no parts exist
- Concats: [original] + [parts in numeric order] (or [original] + [completed])
- Removes leading conditioning frames from generated clips/segments before concat (auto from generation logic)
- Uses metadata JSON to enforce target fps and duration (original_frames/fps)
- First normalizes each input to target fps/size
- Try concat demuxer with stream copy; on failure, fallback to concat filter with re-encode
- Enforce final frames and duration: trim or pad last frame to match exactly original_frames at original_fps
- Verifies final duration/FPS/frames against reference original/meta
- Writes to contrastive_videos/videos_cosmos_full
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio


SEGMENT_PATTERN = re.compile(r"^(?P<vid>.+?)_completed_segment_(?P<idx>\d{2,})\.mp4$")


def get_video_meta(video_path: Path) -> Optional[Tuple[float, float, int, int]]:
    try:
        reader = imageio.get_reader(str(video_path))
        meta = reader.get_meta_data()
        duration = float(meta.get("duration", 0.0))
        fps = float(meta.get("fps", 30.0))
        first = reader.get_data(0)
        h, w = first.shape[:2]
        reader.close()
        return duration, fps, w, h
    except Exception:
        return None


def ffprobe_frame_count(video_path: Path) -> Optional[int]:
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "default=nokey=1:noprint_wrappers=1",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return None
        val = proc.stdout.strip()
        if not val:
            return None
        return int(val)
    except Exception:
        return None


def find_segment_parts(parts_dir: Path, video_id: str) -> List[Path]:
    candidates = []
    for p in parts_dir.glob(f"{video_id}_completed_segment_*.mp4"):
        m = SEGMENT_PATTERN.match(p.name)
        if not m:
            continue
        if m.group("vid") != video_id:
            continue
        try:
            idx = int(m.group("idx"))
        except ValueError:
            continue
        candidates.append((idx, p))
    candidates.sort(key=lambda x: x[0])
    return [p for _, p in candidates]


def build_concat_list_file(paths: List[Path], list_file: Path) -> None:
    with open(list_file, "w", encoding="utf-8") as f:
        for p in paths:
            abs_path = p.resolve()
            f.write(f"file '{str(abs_path)}'\n")


def normalize_one(input_path: Path, output_path: Path, fps: float, width: int, height: int, drop_leading_frames: int = 0, is_generated: bool = False, origin_full_path: Optional[Path] = None) -> None:
    """Normalize video to target fps and resolution.
    
    - For generated videos (is_generated=True): detect and crop extra black bars (only when the generated video has more black bars than the original full video)
    - For original videos (is_generated=False): if resolution or aspect ratio does not match, scale to the target resolution (keep aspect ratio, add letterbox/pillarbox)
    
    Args:
        origin_full_path: path of the original full video (optional), used to decide whether the original video has black bars
    """
    # Get input video resolution
    input_meta = get_video_meta(input_path)
    crop_filter = None
    scale_filter = None
    
    # Get the aspect ratio and resolution of the original full video (if provided)
    origin_full_aspect = None
    origin_full_meta = None
    origin_w = None
    origin_h = None
    if origin_full_path and origin_full_path.exists():
        origin_full_meta = get_video_meta(origin_full_path)
        if origin_full_meta:
            _, _, origin_w, origin_h = origin_full_meta
            if origin_h > 0:
                origin_full_aspect = origin_w / origin_h
                print(f"    Original full video resolution: {origin_w}x{origin_h}, aspect ratio: {origin_full_aspect:.4f}")
    
    if input_meta:
        _, _, input_w, input_h = input_meta
        input_aspect = input_w / input_h if input_h > 0 else 1.0
        target_aspect = width / height if height > 0 else 1.0
        aspect_diff = abs(input_aspect - target_aspect)
        
        if is_generated:
            # For generated videos, most conservative strategy: never crop, scale directly to the target resolution
            # This keeps all black bars that belong to the original video
            # If the original full video has black bars, the generated video should have the same ones; scaling handles this automatically
            if origin_w is not None and origin_h is not None:
                print(f"    Generated video resolution: {input_w}x{input_h}, original full video resolution: {origin_w}x{origin_h}")
                print(f"    Conservative strategy: no crop, keep all original black bars, scale directly to the target resolution {width}x{height}")
            else:
                print(f"    Generated video resolution: {input_w}x{input_h}")
                print(f"    Conservative strategy: no crop, scale directly to the target resolution {width}x{height}")
            
            # Scale directly to the exact target resolution, no crop
            if input_w != width or input_h != height:
                scale_filter = f"scale={width}:{height}:force_original_aspect_ratio=disable:flags=lanczos"
                print(f"    Exact scaling of generated video: {input_w}x{input_h} -> {width}x{height} (forced exact match, keeping original black bars)")
            else:
                # Resolution already matches, but the video still needs processing to make sure the FPS is correct
                print(f"    Generated video resolution already matches: {input_w}x{input_h} = {width}x{height}")
        else:
            # For original videos, if resolution or aspect ratio does not match, scale to the target resolution (keep aspect ratio, add letterbox/pillarbox)
            if input_w != width or input_h != height or aspect_diff >= 0.01:
                # Compute the scale parameters: keep the aspect ratio, scale into the target resolution
                scale_ratio = min(width / input_w, height / input_h)
                scaled_w = int(input_w * scale_ratio)
                scaled_h = int(input_h * scale_ratio)
                pad_x = (width - scaled_w) // 2
                pad_y = (height - scaled_h) // 2
                # Use scale and pad: scale first, then pad to the target resolution
                scale_filter = f"scale={scaled_w}:{scaled_h},pad={width}:{height}:{pad_x}:{pad_y}:black"
                print(f"    Original video scale: {input_w}x{input_h} -> scale {scaled_w}x{scaled_h} -> pad {width}x{height} (keeping aspect ratio)")
    
    vf_chain = []
    if drop_leading_frames > 0:
        vf_chain.append(f"select='gte(n,{drop_leading_frames})',setpts=PTS-STARTPTS")
    if crop_filter:
        vf_chain.append(crop_filter)  # remove black bars first
    if scale_filter:
        vf_chain.append(scale_filter)  # then scale to the exact target resolution
    # For generated videos, make sure the final resolution matches exactly (add setsar so the pixel aspect ratio is correct)
    if is_generated:
        vf_chain.append("setsar=1:1")  # set the pixel aspect ratio to 1:1 so the resolution is exact
    vf_chain.append(f"fps={fps}")
    vf = ["-vf", ",".join(vf_chain)] if vf_chain else []
    
    # Build the ffmpeg command
    # Note: the scale filter uses force_original_aspect_ratio=disable to scale exactly to width x height
    # The -s option is not used, to avoid a conflict with the scale in -vf
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_path),
        *vf,
        "-r", str(fps),
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def concat_stream_copy(list_file: Path, out_path: Path) -> Tuple[bool, str]:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file.resolve()),
        "-c", "copy",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    ok = proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
    return ok, (proc.stderr or "")


def concat_with_filter(inputs: List[Path], out_path: Path, fps: float, width: int, height: int) -> None:
    """Concat multiple videos with filter. Inputs should already be normalized to target resolution."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for p in inputs:
        cmd += ["-i", str(p)]
    n = len(inputs)
    streams = "".join([f"[{i}:v:0]" for i in range(n)])
    # No need to scale again since inputs are already normalized to target resolution
    # Just ensure fps is correct
    filter_str = f"{streams}concat=n={n}:v=1:a=0,fps={fps} [v]"
    cmd += [
        "-filter_complex", filter_str,
        "-map", "[v]",
        "-r", str(fps),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def enforce_frames_and_duration(in_path: Path, out_path: Path, target_frames: int, target_fps: float, pad_last_frame: bool = False) -> None:
    """Enforce target frames and duration.
    
    Args:
        pad_last_frame: If True, pad with last frame when video is shorter. 
                       If False, keep actual duration (don't pad).
    """
    current_frames = ffprobe_frame_count(in_path) or 0
    if current_frames <= 0:
        meta = get_video_meta(in_path)
        if meta:
            # Compute the frame count from the actual duration and actual FPS, not the target FPS
            est = int(round(meta[0] * meta[1]))  # duration * actual_fps
            current_frames = est
    
    # If pad_last_frame=False and the current frame count is below the target, keep the actual frame count
    # No padding or truncation, only make sure the FPS is correct
    if not pad_last_frame and current_frames < target_frames:
        # No padding: keep the actual duration and frame count (only make sure the FPS is correct)
        print(f"    Warning: video too short ({current_frames} < {target_frames} frames), keeping the actual duration, no padding")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(in_path),
            "-r", str(target_fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return
    
    # If there are too many frames, truncate to the target frame count
    if current_frames > target_frames:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(in_path),
            "-r", str(target_fps),
            "-vframes", str(target_frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    elif current_frames < target_frames:
        # Only pad when pad_last_frame=True
        if pad_last_frame:
            needed = target_frames - current_frames
            pad_seconds = float(needed) / max(target_fps, 1.0)
            vf = f"tpad=stop_mode=clone:stop_duration={pad_seconds:.6f},fps={target_fps}"
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(in_path),
                "-vf", vf,
                "-r", str(target_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)
            print(f"    Warning: video too short, padded {needed} frames (still frames)")
        else:
            # This case should already be handled above; kept for safety
            print(f"    Warning: video too short ({current_frames} < {target_frames} frames), keeping the actual duration, no padding")
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(in_path),
                "-r", str(target_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)
    else:
        # Frame count matches exactly, only adjust the fps
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(in_path),
            "-r", str(target_fps),
            "-c", "copy",
            str(out_path),
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(in_path),
                "-r", str(target_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)


def verify_output(final_path: Path, reference_original: Path, expect_frames: Optional[int] = None, duration_tol_sec: float = 1e-3, fps_tol: float = 1e-2) -> None:
    final_meta = get_video_meta(final_path)
    ref_meta = get_video_meta(reference_original)
    f_frames = ffprobe_frame_count(final_path)
    r_frames = ffprobe_frame_count(reference_original)
    if not final_meta or not ref_meta:
        print("  ⚠️ unable to read metadata for verification")
        return
    f_dur, f_fps, _, _ = final_meta
    r_dur, r_fps, _, _ = ref_meta
    if expect_frames is None:
        expect_frames = r_frames
    dur_ok = abs(f_dur - r_dur) <= max(duration_tol_sec, 1.0 / max(r_fps, 1.0))
    fps_ok = abs(f_fps - r_fps) <= fps_tol
    frames_ok = (f_frames == expect_frames) if (f_frames is not None and expect_frames is not None) else True
    status = "✅" if (dur_ok and fps_ok and frames_ok) else "⚠️"
    print(f"  {status} verify: duration {f_dur:.3f}s vs {r_dur:.3f}s, fps {f_fps:.3f} vs {r_fps:.3f}, frames {f_frames} vs {expect_frames}")


def load_meta_map(meta_json_path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if meta_json_path is None or not meta_json_path.exists():
        return {}
    try:
        with open(meta_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        result: Dict[str, Dict[str, float]] = {}
        for item in data.get("videos", []):
            vid = item.get("video_id")
            proc = item.get("processing_info", {})
            orig = item.get("original_meta", {})
            if not vid:
                continue
            duration_ms = proc.get("original_duration_ms") or orig.get("duration_ms")
            fps = proc.get("original_fps") or orig.get("fps")
            width = proc.get("width") or orig.get("width")
            height = proc.get("height") or orig.get("height")
            frames = proc.get("original_frames") or orig.get("frames")
            if duration_ms and fps:
                result[vid] = {
                    "duration_ms": float(duration_ms),
                    "fps": float(fps),
                    "width": int(width) if width else None,
                    "height": int(height) if height else None,
                    "frames": int(frames) if frames else None,
                }
        return result
    except Exception:
        return {}


def infer_cond_frames_for_generated(video_id: str, generated_path: Path, original_path: Path, parts_dir: Path) -> int:
    """Infer how many leading conditioning frames to drop for a generated clip based on generation logic.
    
    Based on the generation logic of simple_video_completion.py:
    - First segment (segment_01): the original video is the conditioning input; 5 conditioning frames if the original has >=5 frames, otherwise 1
    - Later segments (segment_02+): conditioning frames are taken from the end of the previous segment; 5 frames if the previous segment has >=5 frames, otherwise all frames (in practice 1 or 5 conditioning frames are used depending on the frame count)
    - A generated video contains these conditioning frames at its start, so these duplicated frames must be dropped when concatenating
    
    Note: the number of conditioning frames at the start of a generated video = the number actually used (usually 5, or possibly 1 if the input has fewer than 5 frames)
    """
    m = SEGMENT_PATTERN.match(generated_path.name)
    if m:
        idx = int(m.group("idx"))
        if idx <= 1:
            # First segment: conditioning from original input
            # Check how many frames the original video has to decide how many conditioning frames were used
            orig_frames = ffprobe_frame_count(original_path) or 0
            if orig_frames >= 5:
                # Original video has >=5 frames: 5 conditioning frames
                cond_frames = 5
            else:
                # Original video has <5 frames: 1 conditioning frame (but all frames may have been extracted)
                cond_frames = max(1, orig_frames)
            print(f"    Inferred conditioning frames of the first segment: {cond_frames} (original video: {orig_frames} frames)")
            return cond_frames
        else:
            # Subsequent segment: conditioning from previous segment tail
            prev_path = parts_dir / f"{video_id}_completed_segment_{idx-1:02d}.mp4"
            if not prev_path.exists():
                print(f"    Warning: previous segment file does not exist: {prev_path}, using the default of 5 frames")
                return 5
            
            prev_frames = ffprobe_frame_count(prev_path) or 0
            if prev_frames >= 5:
                # Previous segment has >=5 frames: 5 frames were extracted as conditioning frames
                cond_frames = 5
            else:
                # Previous segment has <5 frames: all frames were extracted (in practice only 1 conditioning frame may be used)
                # To be safe, drop all frames to avoid duplicates
                cond_frames = max(1, prev_frames)
            print(f"    Inferred conditioning frames of segment {idx}: {cond_frames} (previous segment: {prev_frames} frames)")
            return cond_frames
    else:
        # Single completed file (the full video produced by Long Video Generation)
        # Logic of Long Video Generation:
        # - First chunk: the original video is the input; the generated video starts with the conditioning frames (usually 5, if the original has >=5 frames)
        # - Later chunks: the leading conditioning frames were already removed (in video2world_lvg.py: chunk = video[:, :, num_conditional_frames:, :, :])
        # So for a _completed.mp4 file, the start of the first chunk contains conditioning frames that must be dropped
        orig_frames = ffprobe_frame_count(original_path) or 0
        
        # Check how many frames the generated video actually has
        gen_frames = ffprobe_frame_count(generated_path) or 0
        if gen_frames <= 0:
            gen_meta = get_video_meta(generated_path)
            if gen_meta:
                gen_frames = int(round(gen_meta[0] * gen_meta[1]))
        
        # Decide the number of conditioning frames from the frame count of the original video
        # Note: the first chunk of Long Video Generation contains the conditioning frames
        # If the original has >=5 frames use 5 conditioning frames, otherwise 1
        if orig_frames >= 5:
            # Original video has >=5 frames: 5 conditioning frames
            cond_frames = 5
        elif orig_frames >= 1:
            # Original video has 1-4 frames: 1 conditioning frame
            cond_frames = 1
        else:
            cond_frames = 1
        
        # However, to make sure the duplicated frames are fully removed, we need to check
        # If the last frame of the original video and the first frame of the generated video are duplicates, more frames may have to be dropped
        # We use a conservative strategy here: for LVG videos, drop at least the number of conditioning frames
        # If the original video has few frames (<5), more frames may have to be dropped to avoid duplicates
        
        # If the original video has very few frames (<5) but the generated video is long, more frames may have to be dropped
        # because the model may reuse all frames of the original video as conditioning
        if orig_frames < 5 and orig_frames > 0:
            # For originals with few frames, drop all original frames to be safe
            # This guarantees that the duplicates are fully removed
            cond_frames = orig_frames
            print(f"    Warning: original video has few frames ({orig_frames}), dropping all frames to avoid duplicates")
        
        print(f"    Inferred conditioning frames for the single LVG file: {cond_frames} (original video {orig_frames} frames, generated video {gen_frames} frames)")
        return cond_frames


def process_one(video_id: str, original_dir: Path, parts_dir: Path, output_dir: Path, overwrite: bool, origin_full_dir: Optional[Path], meta_map: Dict[str, Dict[str, float]], cond_frames: Optional[int], extra_drop_frames: int = 0) -> bool:
    original = original_dir / f"{video_id}.mp4"
    if not original.exists():
        print(f"  ❌ original not found: {original}")
        return False

    # Check whether there is a full video (*_completed.mp4)
    single_completed = parts_dir / f"{video_id}_completed.mp4"
    if single_completed.exists():
        # Check whether completed.mp4 is a truly complete video or only the completion part
        # Decided by comparing durations: if the duration of completed.mp4 is close to the original full video, use it directly
        # Otherwise the original prefix and the completion part need to be concatenated
        
        completed_meta = get_video_meta(single_completed)
        original_meta = get_video_meta(original)
        
        # Get the duration of the target full video (used for the decision)
        mm = meta_map.get(video_id)
        if mm:
            target_duration_sec = (mm.get("duration_ms", 0.0) or 0.0) / 1000.0
        else:
            if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists():
                full_probe = get_video_meta(origin_full_dir / f"{video_id}.mp4")
                target_duration_sec = full_probe[0] if full_probe else (original_meta[0] if original_meta else 0)
            else:
                target_duration_sec = original_meta[0] if original_meta else 0
        
        completed_duration = completed_meta[0] if completed_meta else 0
        original_duration = original_meta[0] if original_meta else 0
        
        # Decide whether completed.mp4 is a full video (duration close to the target full video)
        # If the completed duration is >= 90% of the target duration, treat it as a full video
        is_full_video = completed_duration >= target_duration_sec * 0.9
        
        if is_full_video:
            # A full video is used directly (no concatenation needed)
            print(f"  Found full video: {single_completed.name} (duration: {completed_duration:.3f}s, target: {target_duration_sec:.3f}s), using it directly")
            
            # Get the target resolution and other information
            if mm:
                target_fps = mm.get("fps", 30.0)
                target_w = int(mm["width"]) if mm.get("width") else None
                target_h = int(mm["height"]) if mm.get("height") else None
            else:
                probe = get_video_meta(original)
                if not probe:
                    print("  ❌ unable to read original for targets")
                    return False
                _, target_fps, target_w, target_h = probe
            
            final_path = output_dir / f"{video_id}_cosmos_full.mp4"
            
            if final_path.exists() and not overwrite:
                print(f"  ⏭️ exists: {final_path.name}")
                ref = (origin_full_dir / f"{video_id}.mp4") if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists() else original
                target_frames = int(mm.get("frames") or round((mm.get("duration_ms", 0.0) or 0.0) / 1000.0 * target_fps)) if mm else None
                verify_output(final_path, ref, expect_frames=target_frames)
                return True
            
            # Copy the full video to the output directory and post-process it (adjust fps, duration, resolution)
            print(f"  Copying and post-processing the full video...")
            
            # Create a temporary file for post-processing
            work_dir = output_dir / f".{video_id}__tmp"
            work_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = work_dir / "full_tmp.mp4"
            
            # Normalize first (adjust fps, crop black bars, ...)
            # Get the path of the original full video (if it exists)
            origin_full_video = None
            if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists():
                origin_full_video = origin_full_dir / f"{video_id}.mp4"
            normalize_one(single_completed, tmp_path, target_fps, target_w or 1280, target_h or 720, drop_leading_frames=0, is_generated=True, origin_full_path=origin_full_video)
            
            # Then enforce frames and duration
            if mm:
                target_duration_sec = (mm.get("duration_ms", 0.0) or 0.0) / 1000.0
                target_frames = int(mm.get("frames") or round(target_fps * target_duration_sec))
            else:
                probe = get_video_meta(original)
                if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists():
                    full_probe = get_video_meta(origin_full_dir / f"{video_id}.mp4")
                    full_frames = ffprobe_frame_count(origin_full_dir / f"{video_id}.mp4")
                    target_duration_sec = full_probe[0] if full_probe else probe[0]
                    target_frames = full_frames if full_frames else int(round(target_duration_sec * target_fps))
                else:
                    target_duration_sec = probe[0]
                    target_frames = int(round(target_duration_sec * target_fps))
            
            print(f"  🔧 enforcing frames {target_frames} @ {target_fps:.2f}fps (duration ~ {target_duration_sec:.3f}s)")
            # Full video case: check the actual frame count
            current_full_frames = ffprobe_frame_count(tmp_path) or 0
            if current_full_frames <= 0:
                meta = get_video_meta(tmp_path)
                if meta:
                    current_full_frames = int(round(meta[0] * meta[1]))
            
            if current_full_frames < target_frames:
                print(f"    Warning: Full video too short ({current_full_frames} < {target_frames} frames), difference: {target_frames - current_full_frames} frames")
                print(f"    Note: this may be caused by a generated video that is too short")
            # No still-frame padding, keep the actually generated duration
            enforce_frames_and_duration(tmp_path, final_path, target_frames, target_fps, pad_last_frame=False)
            
            # Clean up the temporary files
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
                if work_dir.exists() and not any(work_dir.iterdir()):
                    work_dir.rmdir()
            except Exception:
                pass
            
            ok = final_path.exists() and final_path.stat().st_size > 0
            if ok:
                print(f"  ✅ written: {final_path}")
                ref = (origin_full_dir / f"{video_id}.mp4") if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists() else original
                verify_output(final_path, ref, expect_frames=target_frames)
            else:
                print(f"  ❌ failed: {final_path}")
            
            return ok
        else:
            # If it is only the completion part, concatenate the original prefix and the completion part
            print(f"  Found completion part: {single_completed.name} (duration: {completed_duration:.3f}s)")
            print(f"  Original prefix duration: {original_duration:.3f}s")
            print(f"  Target full video duration: {target_duration_sec:.3f}s")
            print(f"  Concatenation needed: original prefix + completion part")
            # Continue with the concatenation logic below, treating single_completed as one of the parts

    # Check whether there are segment parts or a completion part to concatenate
    parts = find_segment_parts(parts_dir, video_id)
    if not parts:
        # If there are no segment parts, check for completed.mp4 (the completion part)
        if single_completed.exists():
            # Use completed.mp4 as the completion part; the original prefix needs to be prepended
            parts = [single_completed]
            print(f"  Using completion part: {single_completed.name}, the original prefix will be prepended")
        else:
            print(f"  ⚠️ no full video or segment parts found for {video_id}, skipping")
            return False
    else:
        # If there are segment parts, check whether completed.mp4 also exists (should not happen together)
        if single_completed.exists():
            print(f"  Warning: both segment parts and completed.mp4 exist, preferring the segment parts")

    target_fps: float
    target_w: int
    target_h: int
    target_duration_sec: float
    target_frames: int

    mm = meta_map.get(video_id)
    if mm:
        target_fps = mm.get("fps", 30.0)
        target_duration_sec = (mm.get("duration_ms", 0.0) or 0.0) / 1000.0
        target_frames = int(mm.get("frames") or round(target_fps * target_duration_sec))
        probe = get_video_meta(original)
        if mm.get("width") and mm.get("height"):
            target_w = int(mm["width"])  # type: ignore[arg-type]
            target_h = int(mm["height"])  # type: ignore[arg-type]
        else:
            if probe:
                _, _, w_p, h_p = probe
                target_w, target_h = w_p, h_p
            else:
                target_w, target_h = 1280, 720
    else:
        probe = get_video_meta(original)
        if not probe:
            print("  ❌ unable to read original for targets")
            return False
        d, f, w_p, h_p = probe
        target_fps = f
        target_w, target_h = w_p, h_p
        if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists():
            full_probe = get_video_meta(origin_full_dir / f"{video_id}.mp4")
            full_frames = ffprobe_frame_count(origin_full_dir / f"{video_id}.mp4")
            target_duration_sec = full_probe[0] if full_probe else d
            target_frames = full_frames if full_frames else int(round(target_duration_sec * target_fps))
        else:
            target_duration_sec = d
            target_frames = int(round(target_duration_sec * target_fps))

    # Determine conditioning frames per generated clip
    work_dir = output_dir / f".{video_id}__tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    tmp_list_file = work_dir / "concat_list.txt"
    tmp_concat_path = work_dir / "concat_tmp.mp4"
    final_path = output_dir / f"{video_id}_cosmos_full.mp4"

    if final_path.exists() and not overwrite:
        print(f"  ⏭️ exists: {final_path.name}")
        ref = (origin_full_dir / f"{video_id}.mp4") if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists() else original
        verify_output(final_path, ref, expect_frames=target_frames)
        return True

    inputs: List[Tuple[Path, bool, int]] = []  # (path, is_generated, drop_leading)
    inputs.append((original, False, 0))
    
    # Compute the frame count of the original video
    orig_frames = ffprobe_frame_count(original) or 0
    if orig_frames <= 0:
        orig_meta = get_video_meta(original)
        if orig_meta:
            orig_frames = int(round(orig_meta[0] * orig_meta[1]))
    
    for p in parts:
        if cond_frames is not None:
            drop = max(0, int(cond_frames))
        else:
            drop = infer_cond_frames_for_generated(video_id, p, original, parts_dir)
        
        # Add extra frames to drop (for the duplicated-frame problem of LVG videos)
        if extra_drop_frames > 0:
            is_lvg_completed = p.name.endswith("_completed.mp4") and not SEGMENT_PATTERN.match(p.name)
            if is_lvg_completed:
                drop += extra_drop_frames
                print(f"    Adding extra frames to drop: +{extra_drop_frames} frames (total drop: {drop} frames)")
        
        # Check how many frames the generated video actually has
        gen_frames = ffprobe_frame_count(p) or 0
        if gen_frames <= 0:
            gen_meta = get_video_meta(p)
            if gen_meta:
                gen_frames = int(round(gen_meta[0] * gen_meta[1]))
        
        # Compute the expected number of frames of the completion part (target total frames - original prefix frames)
        expected_completion_frames = target_frames - orig_frames
        
        # For _completed.mp4 files produced by Long Video Generation, the first chunk contains conditioning frames
        # These conditioning frames must be dropped even if the generated video has too few frames
        # If the generated video has too few frames, the conditioning frames are still dropped but the target frame count may need adjusting
        is_lvg_completed = p.name.endswith("_completed.mp4") and not SEGMENT_PATTERN.match(p.name)
        
        if gen_frames > 0 and expected_completion_frames > 0:
                # Compute the remaining frames after the drop
                frames_after_drop = gen_frames - drop
                
                # For full videos produced by Long Video Generation, the conditioning frames must be dropped
                # Even if there are too few frames, drop them, because the conditioning frames are duplicates
                if is_lvg_completed:
                    # For LVG videos, more frames may have to be dropped to remove duplicates more conservatively
                    # With >=5 original frames 5 conditioning frames are normally used, but to be safe more can be dropped
                    # Check the frame count of the original video; if it is large, more frames may have to be dropped
                    orig_frames_for_check = ffprobe_frame_count(original) or 0
                    if orig_frames_for_check >= 5:
                        # Original video has >=5 frames, normally 5 conditioning frames
                        # To be more conservative, if duplicates are still reported, try dropping more frames
                        # Here we keep dropping 5 frames; if duplicates remain, adjust manually
                        pass
                    elif orig_frames_for_check > 0:
                        # Original video has <5 frames: drop all original frames
                        drop = orig_frames_for_check
                        frames_after_drop = gen_frames - drop
                    
                    if frames_after_drop < expected_completion_frames:
                        # For LVG videos the conditioning frames must be removed (they are duplicates)
                        # If there are too few frames after the drop, the generated video itself is not long enough
                        print(f"    Warning: LVG video has too few frames ({gen_frames}), but {drop} conditioning frames must be dropped (to avoid duplicates), remaining: {frames_after_drop} frames (expected: {expected_completion_frames} frames)")
                        # Keep the drop, do not adjust
                    else:
                        print(f"    LVG video: dropped {drop} conditioning frames, remaining: {frames_after_drop} frames (expected: {expected_completion_frames} frames)")
                else:
                    # For segment-wise generated videos, if there are too few frames, the number of dropped frames may be adjusted
                    if frames_after_drop < expected_completion_frames:
                        # Adjust the number of dropped frames so that at least the expected completion frames remain after the drop
                        adjusted_drop = max(0, gen_frames - expected_completion_frames)
                        if adjusted_drop < drop:
                            print(f"    Warning: generated video has too few frames ({gen_frames}), adjusting the drop count: {drop} -> {adjusted_drop} (ensuring at least {expected_completion_frames} frames remain)")
                            drop = adjusted_drop
        
        inputs.append((p, True, drop))

    print(f"  📁 inputs: {len(inputs)} files (normalize to {target_w}x{target_h} @{target_fps:.2f}fps)")

    normalized_paths: List[Path] = []
    # Get the path of the original full video (if it exists)
    origin_full_video = None
    if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists():
        origin_full_video = origin_full_dir / f"{video_id}.mp4"
    
    for i, (p, is_generated, drop_n) in enumerate(inputs, start=1):
        norm_path = work_dir / f"{i:02d}_{p.stem}__norm.mp4"
        # Get the frame count of the original video
        orig_frames = ffprobe_frame_count(p) or 0
        if orig_frames <= 0:
            meta = get_video_meta(p)
            if meta:
                orig_frames = int(round(meta[0] * meta[1]))
        
        if is_generated and drop_n > 0:
            expected_frames_after_drop = max(0, orig_frames - drop_n)
            print(f"    -> normalize {i:02d}: {p.name} (original: {orig_frames} frames, drop {drop_n} frames, expected remaining: {expected_frames_after_drop} frames)")
        else:
            print(f"    -> normalize {i:02d}: {p.name} (original: {orig_frames} frames)")
        # For generated videos, pass the path of the original full video to decide whether a crop is needed
        normalize_one(p, norm_path, target_fps, target_w, target_h, drop_leading_frames=drop_n, is_generated=is_generated, origin_full_path=origin_full_video if is_generated else None)
        
        # Check the frame count after normalization
        norm_frames = ffprobe_frame_count(norm_path) or 0
        if norm_frames <= 0:
            meta = get_video_meta(norm_path)
            if meta:
                norm_frames = int(round(meta[0] * meta[1]))
        if is_generated and drop_n > 0:
            print(f"      -> after normalize: {norm_frames} frames (expected: {expected_frames_after_drop} frames)")
        
        normalized_paths.append(norm_path)

    # Compute the total frame count after normalization
    total_normalized_frames = 0
    for norm_path in normalized_paths:
        frames = ffprobe_frame_count(norm_path) or 0
        if frames <= 0:
            meta = get_video_meta(norm_path)
            if meta:
                frames = int(round(meta[0] * meta[1]))
        total_normalized_frames += frames
    print(f"  Total frames after normalize: {total_normalized_frames} frames (target: {target_frames} frames, difference: {target_frames - total_normalized_frames} frames)")
    
    build_concat_list_file(normalized_paths, tmp_list_file)
    print("  🔗 concatenating (stream copy)...")
    ok, err = concat_stream_copy(tmp_list_file, tmp_concat_path)
    if not ok:
        print("  ⚠️ stream copy concat failed, will retry with concat filter (re-encode)")
        if err.strip():
            print(f"    ffmpeg error: {err.strip()}")
        concat_with_filter(normalized_paths, tmp_concat_path, target_fps, target_w, target_h)

    print(f"  🔧 enforcing frames {target_frames} @ {target_fps:.2f}fps (duration ~ {target_duration_sec:.3f}s)")
    # Concatenation case: the frame count and duration of the original full video must be matched
    # If the concatenated total is below the target frame count, the generated part is too short and would need padding
    # But padding creates still frames, so the actual frame count is checked first
    current_concat_frames = ffprobe_frame_count(tmp_concat_path) or 0
    if current_concat_frames <= 0:
        meta = get_video_meta(tmp_concat_path)
        if meta:
            current_concat_frames = int(round(meta[0] * meta[1]))
    
    if current_concat_frames < target_frames:
        print(f"    Warning: concatenated video too short ({current_concat_frames} < {target_frames} frames), difference: {target_frames - current_concat_frames} frames")
        print(f"    Note: this may be caused by a generated video part that is too short")
        # No padding, keep the actual duration (avoids still frames)
        enforce_frames_and_duration(tmp_concat_path, final_path, target_frames, target_fps, pad_last_frame=False)
    else:
        # If the frame count is sufficient or too large, process normally (may truncate)
        enforce_frames_and_duration(tmp_concat_path, final_path, target_frames, target_fps, pad_last_frame=False)

    try:
        for p in normalized_paths:
            if p.exists():
                p.unlink()
        if tmp_list_file.exists():
            tmp_list_file.unlink()
        if tmp_concat_path.exists():
            tmp_concat_path.unlink()
        if work_dir.exists() and not any(work_dir.iterdir()):
            work_dir.rmdir()
    except Exception:
        pass

    ok = final_path.exists() and final_path.stat().st_size > 0
    if ok:
        print(f"  ✅ written: {final_path}")
    else:
        print(f"  ❌ failed: {final_path}")

    ref = (origin_full_dir / f"{video_id}.mp4") if origin_full_dir and (origin_full_dir / f"{video_id}.mp4").exists() else original
    verify_output(final_path, ref, expect_frames=target_frames)

    return ok


def discover_video_ids(original_dir: Path) -> List[str]:
    return sorted([p.stem for p in original_dir.glob("*.mp4")])


def summarize_parts_dir(parts_dir: Path) -> Dict[str, int]:
    """
    Summarize what generated artifacts exist in parts_dir.

    - completed: files like *_completed.mp4 (excluding *_completed_segment_XX.mp4)
    - segments:  files like *_completed_segment_XX.mp4
    """
    completed = 0
    segments = 0
    for p in parts_dir.glob("*.mp4"):
        name = p.name
        if SEGMENT_PATTERN.match(name):
            segments += 1
        elif name.endswith("_completed.mp4"):
            completed += 1
    return {"completed": completed, "segments": segments}


def parse_args():
    p = argparse.ArgumentParser(description="Concat original + parts and enforce original duration")
    p.add_argument("--original_dir", default="contrastive_videos/videos_processed_normal_part_1", help="Directory of original videos (*.mp4)")
    p.add_argument("--parts_dir", default="output_contrastive_videos", help="Directory containing *_completed_segment_XX.mp4 or *_completed.mp4")
    p.add_argument("--output_dir", default="contrastive_videos/videos_cosmos_full", help="Output directory")
    p.add_argument("--origin_full_dir", default="", help="Optional directory of full-length original videos for verification")
    p.add_argument("--meta_json", default="contrastive_videos/complete_processing_metadata.json", help="Path to metadata JSON with original_duration_ms and original_fps")
    p.add_argument("--cond_frames", type=int, default=None, help="Override: number of leading conditioning frames to drop from generated clips/segments")
    p.add_argument("--extra_drop_frames", type=int, default=0, help="Extra frames to drop beyond inferred conditioning frames (for LVG videos with frame repetition issues)")
    p.add_argument("--video_ids", nargs="*", help="Optional specific video ids (stems) to process")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    original_dir = Path(args.original_dir)
    parts_dir = Path(args.parts_dir)
    output_dir = Path(args.output_dir)
    origin_full_dir = Path(args.origin_full_dir) if args.origin_full_dir else None
    meta_json_path = Path(args.meta_json) if args.meta_json else None
    output_dir.mkdir(parents=True, exist_ok=True)

    if not original_dir.exists():
        print(f"❌ original_dir not found: {original_dir}")
        return 1
    if not parts_dir.exists():
        print(f"❌ parts_dir not found: {parts_dir}")
        return 1
    if origin_full_dir is not None and not origin_full_dir.exists():
        print(f"⚠️ origin_full_dir not found: {origin_full_dir} (will verify against original_dir instead)")
        origin_full_dir = None

    parts_summary = summarize_parts_dir(parts_dir)
    print(f"📁 parts_dir: {parts_dir} (completed: {parts_summary['completed']}, segments: {parts_summary['segments']})")
    if parts_summary["completed"] == 0 and parts_summary["segments"] == 0:
        print("⚠️ parts_dir has no *_completed.mp4 or *_completed_segment_XX.mp4; did you forget to pass --parts_dir ?")
    elif parts_summary["completed"] == 0 and parts_summary["segments"] > 0:
        print("⚠️ parts_dir has only segment parts. Note: this script currently skips videos that have segments but no *_completed.mp4.")

    meta_map = load_meta_map(meta_json_path)
    if not meta_map:
        print(f"⚠️ meta_json not found or empty: {meta_json_path}")

    video_ids = args.video_ids if args.video_ids else discover_video_ids(original_dir)
    if not video_ids:
        print("❌ no videos found to process")
        return 1

    print(f"🚀 processing {len(video_ids)} videos")
    ok_count = 0
    skipped_no_full = []  # video IDs without a full video
    
    for vid in video_ids:
        print(f"\n🎬 {vid}")
        try:
            # Check whether there is a full video
            single_completed = parts_dir / f"{vid}_completed.mp4"
            parts = find_segment_parts(parts_dir, vid)
            
            if not single_completed.exists() and not parts:
                # Neither a full video nor segment parts
                print(f"  Warning: skipped: no full video and no segment parts")
                skipped_no_full.append(vid)
                continue
            
            if not single_completed.exists() and parts:
                # No full video but segment parts exist: skip (no concatenation)
                print(f"  Warning: skipped: no full video, only segment parts (no concatenation performed)")
                skipped_no_full.append(vid)
                continue
            
            # There is a full video or segment parts need to be concatenated
            if process_one(vid, original_dir, parts_dir, output_dir, args.overwrite, origin_full_dir, meta_map, args.cond_frames, args.extra_drop_frames):
                ok_count += 1
        except subprocess.CalledProcessError as e:
            print(f"  💥 ffmpeg failed with code {e.returncode}")
        except Exception as e:
            print(f"  💥 error: {e}")
    
    print(f"\n✅ done: {ok_count}/{len(video_ids)} succeeded")
    
    # Summary of videos without a full video
    if skipped_no_full:
        print(f"\nSummary: {len(skipped_no_full)} videos have no full video (skipped):")
        for vid in skipped_no_full[:20]:  # show only the first 20
            print(f"  - {vid}")
        if len(skipped_no_full) > 20:
            print(f"  ... {len(skipped_no_full) - 20} more")
    else:
        print(f"\nSummary: all videos have a full video or were concatenated successfully")
    
    return 0 if ok_count > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
