#!/usr/bin/env python3
"""
Rename every video in a directory from *_cosmos_full.mp4 to *_negative.mp4.

Usage:
    python scripts/rename_cosmos_full_to_negative.py --video_dir path/to/videos_cosmos_full
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Rename *_cosmos_full.mp4 to *_negative.mp4")
    parser.add_argument("--video_dir", required=True, help="Directory containing *_cosmos_full.mp4 files")
    args = parser.parse_args()
    video_dir = Path(args.video_dir)

    if not video_dir.exists():
        print(f"Error: directory does not exist {video_dir}")
        return 1

    # Collect all matching video files
    video_files = list(video_dir.glob('*_cosmos_full.mp4'))

    print("=" * 80)
    print("Renaming video files: _cosmos_full -> _negative")
    print("=" * 80)
    print(f"Directory: {video_dir}")
    print(f"Videos to rename: {len(video_files)}")
    print()

    success_count = 0
    fail_count = 0

    for idx, video_file in enumerate(sorted(video_files), 1):
        old_name = video_file.name
        new_name = old_name.replace('_cosmos_full', '_negative')
        new_path = video_file.parent / new_name

        print(f"[{idx}/{len(video_files)}] {old_name}")

        # Check whether the new file name already exists
        if new_path.exists():
            print(f"  Skipped: target file already exists {new_name}")
            fail_count += 1
            continue

        try:
            video_file.rename(new_path)
            print(f"  Renamed to: {new_name}")
            success_count += 1
        except Exception as e:
            print(f"  Failed: {e}")
            fail_count += 1

    print("\n" + "=" * 80)
    print("Rename finished")
    print("=" * 80)
    print(f"Succeeded: {success_count}/{len(video_files)}")
    print(f"Failed: {fail_count}/{len(video_files)}")
    print("=" * 80)
    return 1 if fail_count else 0


if __name__ == '__main__':
    raise SystemExit(main())
