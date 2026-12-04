#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path
import shutil
from typing import Iterable, Set, List


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Select videos whose annotations contain a keyword and copy them to a target directory.")
	parser.add_argument(
		"--jsonl",
		type=Path,
		required=True,
		help="Path to the annotations JSONL file.",
	)
	parser.add_argument(
		"--source-root",
		type=Path,
		required=True,
		help="Directory to search for videos (searched recursively).",
	)
	parser.add_argument(
		"--dest",
		type=Path,
		required=True,
		help="Destination directory to copy selected videos to.",
	)
	parser.add_argument(
		"--keyword",
		type=str,
		default="accident",
		help="Keyword to search for (case-insensitive).",
	)
	parser.add_argument(
		"--limit",
		type=int,
		default=None,
		help="Optional limit on number of videos to copy.",
	)
	return parser.parse_args()


def is_header_row(row: Iterable) -> bool:
	# The header in the provided file is a list of strings like ["record_id", "vid_id", ...]
	return isinstance(row, list) and all(isinstance(x, str) for x in row)


def contains_keyword(row: List, keyword_lower: str) -> bool:
	for value in row:
		if isinstance(value, str) and keyword_lower in value.lower():
			return True
	return False


def collect_matching_filenames(jsonl_path: Path, keyword: str) -> Set[str]:
	keyword_lower = keyword.lower()
	matched_filenames: Set[str] = set()
	with jsonl_path.open("r", encoding="utf-8") as f:
		for line_num, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				row = json.loads(line)
			except json.JSONDecodeError as e:
				print(f"[WARN] Failed to parse JSON on line {line_num}: {e}", file=sys.stderr)
				continue
			if is_header_row(row):
				continue
			if not isinstance(row, list) or len(row) < 3:
				print(f"[WARN] Unexpected row format on line {line_num}", file=sys.stderr)
				continue
			if contains_keyword(row, keyword_lower):
				filename = row[2]
				if isinstance(filename, str) and filename:
					matched_filenames.add(filename)
	return matched_filenames


def find_file_recursive(root: Path, filename: str) -> Path | None:
	for path in root.rglob(filename):
		if path.is_file():
			return path
	return None


def copy_videos(filenames: Iterable[str], source_root: Path, dest: Path, limit: int | None = None) -> tuple[int, List[str]]:
	dest.mkdir(parents=True, exist_ok=True)
	copied = 0
	missing: List[str] = []
	for filename in filenames:
		if limit is not None and copied >= limit:
			break
		src_path = find_file_recursive(source_root, filename)
		if src_path is None:
			missing.append(filename)
			continue
		dst_path = dest / src_path.name
		if dst_path.exists():
			# Skip duplicates
			copied += 1
			continue
		shutil.copy2(src_path, dst_path)
		copied += 1
	return copied, missing


def main() -> None:
	args = parse_args()
	if not args.jsonl.exists():
		print(f"[ERROR] JSONL file not found: {args.jsonl}", file=sys.stderr)
		sys.exit(1)
	if not args.source_root.exists():
		print(f"[ERROR] Source root not found: {args.source_root}", file=sys.stderr)
		sys.exit(1)

	print(f"Reading: {args.jsonl}")
	matched = collect_matching_filenames(args.jsonl, args.keyword)
	print(f"Found {len(matched)} unique filenames containing '{args.keyword}'.")

	print(f"Searching under: {args.source_root}")
	print(f"Copying to: {args.dest}")
	copied, missing = copy_videos(sorted(matched), args.source_root, args.dest, args.limit)
	print(f"Copied: {copied}")
	if missing:
		print(f"Missing ({len(missing)}):")
		for m in missing[:20]:
			print(f" - {m}")
		if len(missing) > 20:
			print(f" ... and {len(missing) - 20} more missing files")


if __name__ == "__main__":
	main()
