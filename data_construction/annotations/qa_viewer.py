#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gradio QA Viewer for Traffic Video Hallucination Benchmark

Show video pairs together with their QA data
"""

import gradio as gr
import json
import os
from typing import Dict, List, Tuple, Any
from collections import defaultdict

def load_qa_data(qa_jsonl_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load the QA data and organize it by video pair
    
    Returns:
        Dict[pair_id, List[qa_items]]
    """
    pairs = defaultdict(list)
    
    with open(qa_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            qa = json.loads(line.strip())
            # Extract the base pair identifier
            video_id = qa['video_id']
            base_video_id = video_id.replace('_base', '')
            pairs[base_video_id].append(qa)
    
    return pairs

def fix_video_path(video_path: str) -> str:
    """
    Fix the video path to handle path mismatches
    """
    # If the path exists, return it directly
    if os.path.exists(video_path):
        return video_path
    
    # Extract the file name
    filename = os.path.basename(video_path)
    
    # Try different possible paths
    possible_paths = [
        video_path,  # original path
        filename,    # file name only
        f"videos/{filename}",  # videosdirectory
        f"videos_normal_base/{filename}",  # basevideo directory
        f"videos_normal_cosmos/{filename}",  # old cosmos directory (if present)
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    # If none exists, return the original path (an error will be shown)
    return video_path

def get_video_pair_info(pair_data: List[Dict[str, Any]]) -> Tuple[str, str, List[Dict], List[Dict]]:
    """
    Extract the original video path, the base video path and the matchingQA
    
    Returns:
        (original_video_path, base_video_path, original_qas, base_qas)
    """
    original_qas = []
    base_qas = []
    original_video_path = ""
    base_video_path = ""
    
    for qa in pair_data:
        if qa['video_id'].endswith('_base'):
            base_qas.append(qa)
            if not base_video_path:
                base_video_path = fix_video_path(qa['video_path'])
        else:
            original_qas.append(qa)
            if not original_video_path:
                original_video_path = fix_video_path(qa['video_path'])
    
    return original_video_path, base_video_path, original_qas, base_qas

def format_qa_display(qas: List[Dict[str, Any]]) -> str:
    """
    Format the QA display
    """
    if not qas:
        return "No questions available"
    
    display_text = ""
    for i, qa in enumerate(qas, 1):
        display_text += f"**Q{i}:** {qa['question']}\n"
        display_text += f"**Answer:** {qa['answer']}\n"
        display_text += f"**Task:** {qa['task']}\n"
        if qa.get('unanswerable', False):
            display_text += f"**Unanswerable:** Yes ({qa.get('reason', 'N/A')})\n"
        display_text += "\n---\n\n"
    
    return display_text

def create_qa_viewer(qa_jsonl_path: str = "qa.jsonl"):
    """
    Create the Gradio QA viewer
    """
    # Load the data
    pairs_data = load_qa_data(qa_jsonl_path)
    
    # Keep only data with a complete video pair
    valid_pairs = {}
    for pair_id, pair_data in pairs_data.items():
        original_video, base_video, original_qas, base_qas = get_video_pair_info(pair_data)
        
        # Check that both video files exist
        if os.path.exists(original_video) and os.path.exists(base_video):
            valid_pairs[pair_id] = pair_data
        else:
            print(f"[SKIP] Pair {pair_id}: Missing videos")
            print(f"  Original: {original_video} (exists: {os.path.exists(original_video)})")
            print(f"  Base: {base_video} (exists: {os.path.exists(base_video)})")
    
    pair_ids = list(valid_pairs.keys())
    
    if not pair_ids:
        raise ValueError(f"No valid QA pairs with existing videos found in {qa_jsonl_path}")
    
    print(f"Found {len(pair_ids)} valid video pairs")
    
    # Preload the first video pair
    first_pair_id = pair_ids[0]
    first_pair_data = valid_pairs[first_pair_id]
    initial_original_video, initial_base_video, initial_original_qas, initial_base_qas = get_video_pair_info(first_pair_data)
    initial_original_qa_text = format_qa_display(initial_original_qas)
    initial_base_qa_text = format_qa_display(initial_base_qas)
    
    def update_display(selected_pair_id: str):
        """
        Update the displayed content
        """
        if not selected_pair_id or selected_pair_id not in valid_pairs:
            return None, None, "No data", "No data"
        
        pair_data = valid_pairs[selected_pair_id]
        original_video, base_video, original_qas, base_qas = get_video_pair_info(pair_data)
        
        original_qa_text = format_qa_display(original_qas)
        base_qa_text = format_qa_display(base_qas)
        
        print(f"Loading pair: {selected_pair_id}")
        print(f"  Original video: {original_video}")
        print(f"  Base video: {base_video}")
        
        return original_video, base_video, original_qa_text, base_qa_text
    
    # Create the Gradio interface
    with gr.Blocks(title="QA Video Pair Viewer") as demo:
        gr.Markdown("# Traffic Video QA Pair Viewer")
        gr.Markdown("Select a video pair to view the original and base videos with their corresponding Q&A")
        
        # selector
        pair_selector = gr.Dropdown(
            choices=pair_ids,
            value=first_pair_id,
            label="Select Video Pair",
            interactive=True
        )
        
        # Video display area - preload the first video pair
        with gr.Row():
            with gr.Column():
                gr.Markdown("## Original Video (with events)")
                original_video = gr.Video(
                    value=initial_original_video,
                    label="Original Video",
                    autoplay=True,
                    show_label=False
                )
                original_qa = gr.Markdown(
                    value=initial_original_qa_text,
                    label="Questions & Answers"
                )
            
            with gr.Column():
                gr.Markdown("## Base Video (without events)")
                base_video = gr.Video(
                    value=initial_base_video,
                    label="Base Video", 
                    autoplay=True,
                    show_label=False
                )
                base_qa = gr.Markdown(
                    value=initial_base_qa_text,
                    label="Questions & Answers"
                )
        
        # Bind events
        pair_selector.change(
            fn=update_display,
            inputs=[pair_selector],
            outputs=[original_video, base_video, original_qa, base_qa]
        )
    
    return demo

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="QA Video Pair Viewer")
    parser.add_argument("--qa_file", default="qa.jsonl", help="Path to QA JSONL file")
    parser.add_argument("--port", type=int, default=7860, help="Port to run Gradio server")
    parser.add_argument("--share", action="store_true", help="Create shareable link")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.qa_file):
        print(f"Error: QA file {args.qa_file} not found")
        return
    
    demo = create_qa_viewer(args.qa_file)
    demo.launch(
        server_port=args.port,
        share=args.share,
        inbrowser=True
    )

if __name__ == "__main__":
    main()
