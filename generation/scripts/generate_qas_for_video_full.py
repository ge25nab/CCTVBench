#!/usr/bin/env python3
"""
Generate QAs for the videos in video_full from the contrastive annotations (one QAs folder per scene).

For _positive videos: keep the original QAs unchanged

For _negative videos:
- event: all answers become "No"
- key_entity: all answers become "No"
- temporal: drop this category (not included in the result)
- spatial: all answers become "No"
- spatial_temporal: all answers become "No"
- causal: all answers become "No"
- counterfactual: all answers become "No"
"""
import json
from pathlib import Path
from typing import Dict, Any


def flip_answer(answer: str) -> str:
    """Flip the answer: Yes <-> No"""
    answer_lower = answer.lower().strip()
    if answer_lower == "yes":
        return "No"
    elif answer_lower == "no":
        return "Yes"
    else:
        # If the answer is not Yes/No, keep it unchanged
        return answer


def process_qa_for_negative(qa_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process the QA data for a negative video:
    - event: all answers become "No"
    - key_entity: all answers become "No"
    - temporal: drop this category (not included in the result)
    - spatial: all answers become "No"
    - spatial_temporal: all answers become "No"
    - causal: all answers become "No"
    - counterfactual: all answers become "No"
    """
    result = {}
    
    for category, qa_pair in qa_data.items():
        # temporal category: drop completely, not included in the result
        if category == "temporal":
            continue
        
        result[category] = {}
        
        # event: all answers become "No"
        if category == "event":
            if "positive" in qa_pair:
                result[category]["positive"] = {
                    "q": qa_pair["positive"]["q"],
                    "a": "No"
                }
            if "negative" in qa_pair:
                result[category]["negative"] = {
                    "q": qa_pair["negative"]["q"],
                    "a": "No"
                }
        # key_entity, spatial, spatial_temporal, causal, counterfactual: all answers become "No"
        elif category in ["key_entity", "spatial", "spatial_temporal", "causal", "counterfactual"]:
            if "positive" in qa_pair:
                result[category]["positive"] = {
                    "q": qa_pair["positive"]["q"],
                    "a": "No"
                }
            if "negative" in qa_pair:
                result[category]["negative"] = {
                    "q": qa_pair["negative"]["q"],
                    "a": "No"
                }
        # Other categories: flip the answers
        else:
            if "positive" in qa_pair:
                result[category]["positive"] = {
                    "q": qa_pair["positive"]["q"],
                    "a": flip_answer(qa_pair["positive"]["a"])
                }
            if "negative" in qa_pair:
                result[category]["negative"] = {
                    "q": qa_pair["negative"]["q"],
                    "a": flip_answer(qa_pair["negative"]["a"])
                }
    
    return result


def get_basename_from_video_filename(filename: str) -> str:
    """Extract the basename from a video file name (strip _positive/_negative and .mp4)"""
    basename = filename.replace('_positive.mp4', '').replace('_negative.mp4', '').replace('.mp4', '')
    return basename


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate QAs for positive/negative video pairs")
    parser.add_argument("--video_full_dir", required=True, help="Directory with the *_positive.mp4 / *_negative.mp4 videos")
    parser.add_argument("--source_qa_dir", required=True, help="Directory with one <scene>/contrasive_QAs.json per scene")
    parser.add_argument("--output_qa_file", required=True, help="Output QA json file")
    parser.add_argument("--video_base_path", default="video_full", help="Video path prefix written into the output entries")
    args = parser.parse_args()
    video_full_dir = Path(args.video_full_dir)
    source_qa_dir = Path(args.source_qa_dir)
    output_qa_file = Path(args.output_qa_file)
    
    # Create the output directory
    output_qa_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Collect all video files
    video_files = list(video_full_dir.glob('*.mp4'))
    
    print("=" * 80)
    print("Generating QAs for the videos in the video_full directory")
    print("=" * 80)
    print(f"Video directory: {video_full_dir}")
    print(f"Source QAs directory: {source_qa_dir}")
    print(f"Output QAs file: {output_qa_file}")
    print(f"Videos to process: {len(video_files)}")
    print()
    
    # QAs of all videos
    all_qas = {}
    
    success_count = 0
    fail_count = 0
    skipped_count = 0
    
    # Group by basename
    videos_by_basename = {}
    for video_file in video_files:
        basename = get_basename_from_video_filename(video_file.name)
        if basename not in videos_by_basename:
            videos_by_basename[basename] = []
        videos_by_basename[basename].append(video_file)
    
    for basename, video_files_list in sorted(videos_by_basename.items()):
        print(f"Processing: {basename}")
        
        # Look up the source QAs file
        source_qa_file = source_qa_dir / basename / 'contrasive_QAs.json'
        
        if not source_qa_file.exists():
            print(f"  Skipped: source QAs file not found {source_qa_file}")
            skipped_count += len(video_files_list)
            continue
        
        # Read the source QAs
        try:
            with open(source_qa_file, 'r', encoding='utf-8') as f:
                source_qa_data = json.load(f)
        except Exception as e:
            print(f"  Error: cannot read source QAs file: {e}")
            fail_count += len(video_files_list)
            continue
        
        # Generate QAs for each video
        for video_file in video_files_list:
            video_name = video_file.name
            
            # Decide whether this is a positive or a negative video
            if '_positive' in video_name:
                video_type = 'positive'
            elif '_negative' in video_name:
                video_type = 'negative'
            else:
                print(f"  Skipped: cannot determine video type {video_name}")
                skipped_count += 1
                continue
            
            # Process the QAs
            if video_type == 'positive':
                # positive video: keep unchanged
                processed_qa_data = source_qa_data.copy()
            else:
                # negative video: flip the answers
                processed_qa_data = {
                    "contrastive_QA": process_qa_for_negative(source_qa_data["contrastive_QA"])
                }
            
            # Store in all_qas, keyed by the video file name (without extension)
            video_key = video_file.stem  # file name without extension
            all_qas[video_key] = processed_qa_data
            
            print(f"  Processed: {video_name} ({video_type})")
            success_count += 1
    
    # Convert to the VLM evaluation format
    vlm_eval_format = []
    video_base_path = args.video_base_path
    
    # Group by basename so that the positive and negative videos of one scene share the index
    videos_by_basename = {}
    for video_key, qa_data in all_qas.items():
        basename = get_basename_from_video_filename(video_key)
        if basename not in videos_by_basename:
            videos_by_basename[basename] = {}
        videos_by_basename[basename][video_key] = qa_data
    
    # Process per basename so that the index is contiguous
    for basename in sorted(videos_by_basename.keys()):
        videos = videos_by_basename[basename]
        qa_index = 0  # starts at 0 for every basename
        
        # Process the positive video first, then the negative video
        # (positive before negative)
        sorted_video_keys = sorted(videos.keys(), key=lambda x: ('negative' in x, x))
        for video_key in sorted_video_keys:
            qa_data = videos[video_key]
            video_path = f"{video_base_path}/{video_key}.mp4"
            contrastive_qa = qa_data.get("contrastive_QA", {})
            
            # Split the categories: regular ones and spatial/spatial_temporal (placed last)
            regular_categories = {}
            spatial_categories = {}
            for category, qa_pair in contrastive_qa.items():
                if category in ["spatial", "spatial_temporal"]:
                    spatial_categories[category] = qa_pair
                else:
                    regular_categories[category] = qa_pair
            
            # Regular categories first
            for category, qa_pair in regular_categories.items():
                # positive QA
                if "positive" in qa_pair:
                    qa_id = f"{video_key}_{category}_positive"
                    vlm_eval_format.append({
                        "qa_id": qa_id,
                        "video_path": video_path,
                        "question": qa_pair["positive"]["q"],
                        "answer": qa_pair["positive"]["a"],
                        "category": category,
                        "video_id": video_key
                    })
                    qa_index += 1
                
                # negative QA
                if "negative" in qa_pair:
                    qa_id = f"{video_key}_{category}_negative"
                    vlm_eval_format.append({
                        "qa_id": qa_id,
                        "video_path": video_path,
                        "question": qa_pair["negative"]["q"],
                        "answer": qa_pair["negative"]["a"],
                        "category": category,
                        "video_id": video_key
                    })
                    qa_index += 1
            
            # Finally the spatial and spatial_temporal categories (keeps the ids of the earlier questions unchanged)
            for category in ["spatial", "spatial_temporal"]:
                if category in spatial_categories:
                    qa_pair = spatial_categories[category]
                    # positive QA
                    if "positive" in qa_pair:
                        qa_id = f"{video_key}_{category}_positive"
                        vlm_eval_format.append({
                            "qa_id": qa_id,
                            "video_path": video_path,
                            "question": qa_pair["positive"]["q"],
                            "answer": qa_pair["positive"]["a"],
                            "category": category,
                            "video_id": video_key
                        })
                        qa_index += 1
                    
                    # negative QA
                    if "negative" in qa_pair:
                        qa_id = f"{video_key}_{category}_negative"
                        vlm_eval_format.append({
                            "qa_id": qa_id,
                            "video_path": video_path,
                            "question": qa_pair["negative"]["q"],
                            "answer": qa_pair["negative"]["a"],
                            "category": category,
                            "video_id": video_key
                        })
                        qa_index += 1
    
    # Save in the VLM evaluation format
    if vlm_eval_format:
        try:
            with open(output_qa_file, 'w', encoding='utf-8') as f:
                json.dump(vlm_eval_format, f, indent=2, ensure_ascii=False)
            print()
            print("=" * 80)
            print("Done")
            print("=" * 80)
            print(f"Succeeded: {success_count}")
            print(f"Failed: {fail_count}")
            print(f"Skipped: {skipped_count}")
            print(f"Output file: {output_qa_file}")
            print(f"QAs of {len(all_qas)} videos included")
            print(f"Converted to {len(vlm_eval_format)} VLM evaluation entries")
            print("=" * 80)
        except Exception as e:
            print(f"  Error: cannot save QAs file: {e}")
            fail_count += 1
    else:
        print()
        print("=" * 80)
        print("Done")
        print("=" * 80)
        print("Warning: no QAs data was generated")
        print("=" * 80)


if __name__ == '__main__':
    main()

