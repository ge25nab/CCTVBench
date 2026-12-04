#!/usr/bin/env python3
"""
Move the videos from the Cosmos output directory (videos_cosmos_full) to the
benchmark video_full directory. Existing target files are replaced (overwritten).

Usage:
    python scripts/move_videos_to_video_full.py --source_dir path/to/videos_cosmos_full --target_dir path/to/video_full
"""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Move generated videos into the video_full directory")
    parser.add_argument("--source_dir", required=True, help="Directory with the generated *.mp4 files")
    parser.add_argument("--target_dir", required=True, help="Destination video_full directory")
    args = parser.parse_args()
    source_dir = Path(args.source_dir)
    target_dir = Path(args.target_dir)

    if not source_dir.exists():
        print(f"Error: source directory does not exist {source_dir}")
        return 1

    # Make sure the target directory exists
    target_dir.mkdir(parents=True, exist_ok=True)

    # Collect all video files
    video_files = list(source_dir.glob('*.mp4'))

    print("=" * 80)
    print(f"Moving video files to {target_dir}")
    print("=" * 80)
    print(f"Source directory: {source_dir}")
    print(f"Target directory: {target_dir}")
    print(f"Videos to move: {len(video_files)}")
    print()

    success_count = 0
    fail_count = 0
    replaced_count = 0

    for idx, video_file in enumerate(sorted(video_files), 1):
        target_file = target_dir / video_file.name

        print(f"[{idx}/{len(video_files)}] {video_file.name}")

        # Check whether the target file already exists
        if target_file.exists():
            print("  Target file already exists, it will be replaced")
            replaced_count += 1

        try:
            shutil.move(str(video_file), str(target_file))
            print("  Moved")
            success_count += 1
        except Exception as e:
            print(f"  Failed: {e}")
            fail_count += 1

    print("\n" + "=" * 80)
    print("Move finished")
    print("=" * 80)
    print(f"Succeeded: {success_count}/{len(video_files)}")
    print(f"Failed: {fail_count}/{len(video_files)}")
    print(f"Replaced files: {replaced_count}")
    print("=" * 80)
    return 1 if fail_count else 0


if __name__ == '__main__':
    raise SystemExit(main())
