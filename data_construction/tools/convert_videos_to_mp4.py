#!/usr/bin/env python3
# coding: utf-8

import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import List


SUPPORTED_EXTS = {".mov", ".avi", ".mkv", ".flv", ".wmv", ".m4v", ".webm"}


def find_non_mp4_videos(root: str) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        return []
    out: List[Path] = []
    for p in root_path.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in SUPPORTED_EXTS:
            out.append(p)
    return sorted(out)


def convert_one(src: Path, overwrite: bool = False, remove_original: bool = False) -> bool:
    dst = src.with_suffix(".mp4")
    if dst.exists() and not overwrite:
        print(f"[Skip] exists: {dst}")
        return True

    # ffmpeg command: re-encode video/audio to broadly compatible settings
    # -y overwrite, -hide_banner quiets header, -loglevel warning
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-i", str(src),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "128k",
        *( ["-y"] if overwrite else [] ),
        str(dst)
    ]
    try:
        print(f"[Convert] {src.name} -> {dst.name}")
        res = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"[Error] ffmpeg failed for {src}: {res.stderr.strip()}")
            if dst.exists():
                try:
                    dst.unlink()
                except Exception:
                    pass
            return False
        if remove_original:
            try:
                src.unlink()
            except Exception as e:
                print(f"[Warn] remove original failed {src}: {e}")
        return True
    except FileNotFoundError:
        print("[Error] ffmpeg not found. Please install ffmpeg and ensure it is on PATH.")
        return False
    except Exception as e:
        print(f"[Error] unexpected error: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(description="Convert all non-mp4 videos under a directory to .mp4 using ffmpeg")
    ap.add_argument("--src", required=True, help="source videos directory (e.g., path/to/videos)")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing .mp4 outputs")
    ap.add_argument("--remove_original", action="store_true", help="remove original files after successful conversion")
    args = ap.parse_args()

    vids = find_non_mp4_videos(args.src)
    if not vids:
        print("No non-mp4 videos found.")
        return
    ok = 0
    for v in vids:
        if convert_one(v, overwrite=args.overwrite, remove_original=args.remove_original):
            ok += 1
    print(f"Done. Converted {ok}/{len(vids)} files to .mp4 under {args.src}.")


if __name__ == "__main__":
    main()


