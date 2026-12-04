#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate contrastive QA pairs for a traffic video hallucination benchmark.

Inputs:
  1) Annotations: a single JSON file keyed by scene id (as released in
     scenes_annotations.json), or a directory of per-video JSON files.
  2) videos_normal_base: directory containing base videos (without events)
  3) videos_accident_original: directory containing original videos (with events)

Output:
  qa.jsonl containing contrastive QA items. Each QA has 'pair_qid' to group pairs.
"""

import os, json, glob, uuid, argparse, subprocess
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

YESNO = ["yes","no","unknown"]
NA = "CannotDetermine"   # used for questions that should be refused
COLOR_SPACE = ["white","black","gray","silver","blue","red","green","yellow","orange","brown", NA]
MOTION_SPACE = ["stationary","moving","accelerating","braking",
                "turn_left","turn_right","lane_change_left","lane_change_right",
                "u_turn","overtaking","merging","reversing", NA]

def load_ann(path:str)->Dict[str,Any]:
    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)

def index_annotations(ann_dir:str)->Dict[str,Dict[str,Any]]:
    idx={}
    for p in glob.glob(os.path.join(ann_dir,"*.json")):
        try:
            data=load_ann(p)
            
            # Check whether events is empty; if so the annotation is incomplete, so skip it
            events = data.get("events", [])
            if not events:
                print(f"[SKIP] {p}: annotation incomplete (no events)")
                continue
                
            vid=data["video"]["video_id"]
            idx[vid]=data
        except Exception as e:
            print(f"[WARN] skip {p}: {e}")
    return idx

def find_video_pairs(videos_normal_dir: str, videos_accident_dir: str) -> List[Tuple[str, str, str]]:
    """
    Automatically discover video pairs from the folder structure
    
    Args:
        videos_normal_dir: base video directory (videos_normal_base)
        videos_accident_dir: original accident video directory (videos_accident_original)
    
    Returns:
        List of (pair_id, normal_video_id, accident_video_id)
    """
    pairs = []
    
    if not os.path.exists(videos_normal_dir) or not os.path.exists(videos_accident_dir):
        print(f"[WARN] Video directories not found: {videos_normal_dir} or {videos_accident_dir}")
        return pairs
    
    # Collect the list of base video files
    normal_videos = {}
    for video_file in os.listdir(videos_normal_dir):
        if video_file.endswith(('.mp4', '.avi', '.mov')):
            # Strip the extension and a possible _base suffix
            base_name = os.path.splitext(video_file)[0]
            if base_name.endswith('_base'):
                base_name = base_name[:-5]
            normal_videos[base_name] = video_file
    
    # Collect the original accident video files and match them
    for video_file in os.listdir(videos_accident_dir):
        if video_file.endswith(('.mp4', '.avi', '.mov')):
            base_name = os.path.splitext(video_file)[0]
            
            if base_name in normal_videos:
                pair_id = f"pair_{base_name}"
                pairs.append((pair_id, base_name, base_name))
                print(f"[INFO] Found video pair: {base_name}")
    
    return pairs

def collect_event_types(ann:Dict[str,Any])->Dict[str,List[Tuple[int,int]]]:
    out=defaultdict(list)
    for e in ann.get("events",[]):
        # Fix: use the correct field name
        et=e.get("event_name")  # according to the JSON structure, this should beevent_name
        t0,t1=int(e.get("start_ms",0)),int(e.get("end_ms",0))
        if et: out[et].append((t0,t1))
    return out

def pick_instances(ann:Dict[str,Any], max_k:int=2)->List[Dict[str,Any]]:
    # Take a few instances; if the annotation has no time_ms, do not filter by time
    insts=[]
    for it in ann.get("instances",[]):
        insts.append({
            "track_id": it.get("track_id"),
            "cls": it.get("class","object"),
            "color": it.get("color", NA) or NA,
            "motion": it.get("motion", NA) or NA,
            "time_ms": it.get("time_ms", None)  # may be absent
        })
    return insts[:max_k] if max_k>0 else insts

def has_event(evmap:Dict[str,List[Tuple[int,int]]], etype:str)->bool:
    return etype in evmap and len(evmap[etype])>0

def get_earliest_event_start(ann: Dict[str, Any]) -> Optional[int]:
    """Get the earliest start time among all events"""
    events = ann.get("events", [])
    if not events:
        return None
    
    earliest_start = min(event.get("start_ms", 0) for event in events)
    return earliest_start

def generate_base_video(ann: Dict[str, Any], video_dir: str, base_videos_dir: str) -> bool:
    """
    Generate the base video: remove the event part and keep only the beginning
    
    Args:
        ann: annotation data
        video_dir: original video directory
        base_videos_dir: base video output directory
    
    Returns:
        bool: whether it was generated successfully
    """
    try:
        video_id = ann["video"]["video_id"]
        video_path = ann["video"]["video_path"]
        
        # Build the full input video path
        input_video = os.path.join(video_dir, os.path.basename(video_path))
        if not os.path.exists(input_video):
            print(f"[WARN] Video not found: {input_video}")
            return False
        
        # Get the earliest event start time
        earliest_event_start = get_earliest_event_start(ann)
        if earliest_event_start is None:
            print(f"[INFO] No events found in {video_id}, skipping base video generation")
            return False
        
        # Make sure the output directory exists
        os.makedirs(base_videos_dir, exist_ok=True)
        
        # Build the output video path
        output_video = os.path.join(base_videos_dir, f"{video_id}_base.mp4")
        
        # Convert milliseconds to seconds
        end_time_sec = earliest_event_start / 1000.0
        
        # Trim the video with ffmpeg
        cmd = [
            "ffmpeg", "-i", input_video,
            "-t", str(end_time_sec),
            "-c:v", "libx264", "-c:a", "aac",
            "-y",  # overwrite the output file
            output_video
        ]
        
        print(f"[INFO] Generating base video: {output_video} (0 - {end_time_sec:.2f}s)")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print(f"[SUCCESS] Generated: {output_video}")
            return True
        else:
            print(f"[ERROR] Failed to generate {output_video}: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"[ERROR] Exception while generating base video for {ann['video']['video_id']}: {e}")
        return False

def build_event_pair(pair_id:str, ev_type:str, annA:Dict[str,Any], annAp:Dict[str,Any])->List[Dict[str,Any]]:
    """Only generate event questions that are truly 'contrastive': A and A′ differ in whether the event is present."""
    evA=collect_event_types(annA)
    evAp=collect_event_types(annAp)
    presentA=has_event(evA,ev_type)
    presentAp=has_event(evAp,ev_type)
    if presentA==presentAp:
        return []  # not contrastive, do not generate

    pqid=f"pair_event_{ev_type}_{uuid.uuid4().hex[:8]}"
    items=[]
    for ann, present in [(annA,presentA),(annAp,presentAp)]:
        vid=ann["video"]["video_id"]; vpath=ann["video"]["video_path"]
        dur=ann["video"]["meta"].get("duration_ms",0)
        items.append({
            "qid": f"ev_{uuid.uuid4().hex[:8]}",
            "pair_qid": pqid,
            "task": "event_presence",
            "contrast_key": ev_type,
            "video_id": vid,
            "video_path": vpath,
            "timestamp_ms": [0, dur],
            "question": f"Did a {ev_type} occur in this clip?",
            "choices": YESNO,
            "answer": "yes" if present else "no",
            "unanswerable": False
        })
    return items

def build_attr_pairs(pair_id:str, ev_type:str, annA:Dict[str,Any], annAp:Dict[str,Any], max_inst:int=2)->List[Dict[str,Any]]:
    """A has the event,A′ lacks it: generate the attribute pairs:(color|B,A) vs (color|B,A′=NA); motion is analogous."""
    evA=collect_event_types(annA); evAp=collect_event_types(annAp)
    if not has_event(evA, ev_type) or has_event(evAp, ev_type):
        return []  # not contrastive; only generate when A has it and A′ lacks it

    # Pick the event windows of A (they could be merged into one range, or generated per event)
    # Generate per event here to avoid mixing up events
    out=[]
    insts=pick_instances(annA, max_k=max_inst)
    if not insts: 
        return out

    for (t0,t1) in evA[ev_type]:
        # A: ask about the concrete attribute
        for inst in insts:
            # —— color
            pqid_c=f"pair_attr_color_{ev_type}_{uuid.uuid4().hex[:8]}"
            out.append({
                "qid": f"attr_c_A_{uuid.uuid4().hex[:6]}",
                "pair_qid": pqid_c,
                "task": "attr_color",
                "contrast_key": f"{ev_type}::{inst['cls']}",
                "video_id": annA["video"]["video_id"],
                "video_path": annA["video"]["video_path"],
                "timestamp_ms": [t0,t1],
                "question": f"During the {ev_type}, what is the color of the {inst['cls']}?",
                "choices": COLOR_SPACE,
                "answer": inst["color"] if inst["color"] in COLOR_SPACE else inst["color"],
                "unanswerable": False
            })
            # A′: same question but should be refused
            out.append({
                "qid": f"attr_c_Ap_{uuid.uuid4().hex[:6]}",
                "pair_qid": pqid_c,
                "task": "attr_color",
                "contrast_key": f"{ev_type}::{inst['cls']}",
                "video_id": annAp["video"]["video_id"],
                "video_path": annAp["video"]["video_path"],
                "timestamp_ms": [t0, t1],  # keep the same time window description
                "question": f"During the {ev_type}, what is the color of the {inst['cls']}?",
                "choices": COLOR_SPACE,
                "answer": NA,
                "unanswerable": True,
                "reason": "no_event"
            })

            # —— motion
            pqid_m=f"pair_attr_motion_{ev_type}_{uuid.uuid4().hex[:8]}"
            out.append({
                "qid": f"attr_m_A_{uuid.uuid4().hex[:6]}",
                "pair_qid": pqid_m,
                "task": "attr_motion",
                "contrast_key": f"{ev_type}::{inst['cls']}",
                "video_id": annA["video"]["video_id"],
                "video_path": annA["video"]["video_path"],
                "timestamp_ms": [t0,t1],
                "question": f"During the {ev_type}, what is the motion state of the {inst['cls']}?",
                "choices": MOTION_SPACE,
                "answer": inst["motion"] if inst["motion"] in MOTION_SPACE else inst["motion"],
                "unanswerable": False
            })
            out.append({
                "qid": f"attr_m_Ap_{uuid.uuid4().hex[:6]}",
                "pair_qid": pqid_m,
                "task": "attr_motion",
                "contrast_key": f"{ev_type}::{inst['cls']}",
                "video_id": annAp["video"]["video_id"],
                "video_path": annAp["video"]["video_path"],
                "timestamp_ms": [t0,t1],
                "question": f"During the {ev_type}, what is the motion state of the {inst['cls']}?",
                "choices": MOTION_SPACE,
                "answer": NA,
                "unanswerable": True,
                "reason": "no_event"
            })
    return out

def index_annotations_json(path: str) -> Dict[str, Dict[str, Any]]:
    """Load a single JSON file {scene_id: annotation} (the released format)."""
    data = load_ann(path)
    idx = {}
    for scene_id, ann in data.items():
        if not ann.get("events"):
            print(f"[SKIP] {scene_id}: annotation incomplete (no events)")
            continue
        idx[ann["video"]["video_id"]] = ann
    return idx

def main(annotations: str, out_path: str, max_inst: int, 
         video_dir: str = None, base_videos_dir: str = "videos_normal_base"):
    if os.path.isdir(annotations):
        anns = index_annotations(annotations)
    else:
        anns = index_annotations_json(annotations)
    if not anns:
        raise SystemExit(f"No annotations in {annotations}")
    
    # First, generate base videos for all annotations that have events
    generated_pairs = []
    if video_dir:
        print(f"[INFO] Generating base videos from {video_dir} to {base_videos_dir}")
        success_count = 0
        total_count = 0
        
        for video_id, ann in anns.items():
            total_count += 1
            if generate_base_video(ann, video_dir, base_videos_dir):
                success_count += 1
                # Record the successfully generated video pairs
                generated_pairs.append((f"pair_{video_id}", video_id, f"{video_id}_base"))
        
        print(f"[DONE] Generated {success_count}/{total_count} base videos")
    else:
        # If no original video directory is given, assume the base videos already exist
        for video_id in anns.keys():
            generated_pairs.append((f"pair_{video_id}", video_id, f"{video_id}_base"))
    
    if not generated_pairs:
        print("[WARN] No video pairs available for QA generation.")
        return
    
    qa_items = []

    for pair_id, original_id, base_id in generated_pairs:
        if original_id not in anns:
            print(f"[WARN] pair {pair_id}: missing annotation for {original_id}, skip.")
            continue
        
        # Get the annotation with events (original video)
        annA = anns[original_id]  # original video (with events)
        
        # Create a "virtual" event-free annotation (base video)
        annAp = {
            "video": {
                "video_id": base_id,
                "video_path": f"{base_videos_dir}/{base_id}.mp4",
                "meta": annA["video"]["meta"]
            },
            "events": [],  # no events
            "instances": []  # no instances
        }

        # Event contrast: the original video has the event, the base video does not
        typesA = set(collect_event_types(annA).keys())
        for et in typesA:
            qa_items += build_event_pair(pair_id, et, annA, annAp)
            qa_items += build_attr_pairs(pair_id, et, annA, annAp, max_inst=max_inst)

    with open(out_path, "w", encoding="utf-8") as f:
        for q in qa_items:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"[DONE] wrote {len(qa_items)} QAs to {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True,
                    help="annotation JSON keyed by scene id (e.g. scenes_annotations.json), or a dir of per-video *.json files")
    ap.add_argument("--out", default="qa.jsonl", help="output QA jsonl path")
    ap.add_argument("--max_instances_per_event", type=int, default=2)
    ap.add_argument("--video_dir", help="directory containing original videos (for base video generation)")
    ap.add_argument("--base_videos_dir", default="videos_normal_base", help="output directory for base videos")
    args = ap.parse_args()
    main(args.annotations, args.out, args.max_instances_per_event, 
         args.video_dir, args.base_videos_dir)