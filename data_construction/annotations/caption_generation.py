#!/usr/bin/env python3
# coding: utf-8

import os
import cv2
import json
import base64
import argparse
import shutil
from typing import List, Dict, Any

# --------------- Basic utilities ---------------

def list_videos(videos_dir: str) -> List[str]:
    exts = {".mp4", ".mov", ".avi", ".mkv"}
    out = []
    for fn in os.listdir(videos_dir):
        if os.path.splitext(fn)[1].lower() in exts:
            out.append(os.path.join(videos_dir, fn))
    return sorted(out)

def list_videos_recursive(videos_dir: str) -> List[str]:
    exts = {".mp4", ".mov", ".avi", ".mkv", ".flv", ".wmv"}
    out = []
    for root, _dirs, files in os.walk(videos_dir):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in exts:
                out.append(os.path.join(root, fn))
    return sorted(out)

def resolve_video_path(video_id: str, videos_dir: str, annotation_data: Dict[str, Any]) -> str:
    """Resolve a video path for a given video_id using GT first, then common extensions.
    - Prefer GT's video.video_path if it exists.
    - Otherwise, try videos_dir/video_id with common extensions (.mp4, .mov, .avi, .mkv).
    Returns absolute or relative path that exists, or empty string if none found.
    """
    # 1) Try GT-provided path
    vpath = (annotation_data or {}).get("video", {}).get("video_path")
    if vpath and os.path.exists(vpath):
        return vpath
    # If GT path is relative, try resolve relative to videos_dir
    if vpath and not os.path.isabs(vpath):
        cand = os.path.join(videos_dir, vpath)
        if os.path.exists(cand):
            return cand
    # 2) Try common extensions by stem (include more formats used by the app)
    exts_try = [".mp4", ".mov", ".avi", ".mkv", ".flv", ".wmv"]
    for ext in exts_try:
        cand = os.path.join(videos_dir, f"{video_id}{ext}")
        if os.path.exists(cand):
            return cand
    # 3) Recursive search by stem in videos_dir (handles nested folders and unusual extensions)
    try:
        target_stem = str(video_id).lower()
        for root, _dirs, files in os.walk(videos_dir):
            for fn in files:
                stem, ext = os.path.splitext(fn)
                if stem.lower() == target_stem and ext.lower() in set(exts_try):
                    return os.path.join(root, fn)
    except Exception:
        pass
    return ""

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path: str, data: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def read_frame_ms(video_path: str, t_ms: int):
    """
    Extract the frame at the given millisecond from the video and return a BGR image (not written to disk).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_time_ms = int(max(0, (total_frames - 1) / max(1e-6, fps) * 1000))
    safe_time_ms = max(0, min(int(t_ms), max_time_ms))
    ok = cap.set(cv2.CAP_PROP_POS_MSEC, safe_time_ms)
    if not ok:
        target_frame = int((safe_time_ms / 1000.0) * fps)
        target_frame = max(0, min(target_frame, max(0, total_frames - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
        ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Cannot read frame from video")
    return frame

def extract_frames(video_path, output_dir, fps=1):
    """
    Extract key frames from the video
    :param video_path: input video path
    :param output_dir: output frame directory
    :param fps: number of frames extracted per second
    """
    os.makedirs(output_dir, exist_ok=True)
    vidcap = cv2.VideoCapture(video_path)
    video_fps = int(vidcap.get(cv2.CAP_PROP_FPS))
    interval = max(1, video_fps // fps)

    frame_count = 0
    saved_count = 0
    last_image = None
    last_saved_index = -1
    success, image = vidcap.read()

    while success:
        last_image = image
        if frame_count % interval == 0:
            frame_path = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_path, image)
            saved_count += 1
            last_saved_index = frame_count
        success, image = vidcap.read()
        frame_count += 1

    vidcap.release()
    # ensure the very last frame is included
    if last_image is not None and last_saved_index != (frame_count - 1):
        frame_path = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
        cv2.imwrite(frame_path, last_image)
        saved_count += 1

    return [os.path.join(output_dir, f) for f in sorted(os.listdir(output_dir))]

def clamp_box(x1, y1, x2, y2, w, h, pad=8, scale=1.1):
    # Compute the center and size of the bounding box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    box_w = x2 - x1
    box_h = y2 - y1
    
    # Apply the scale factor
    new_w = box_w * scale
    new_h = box_h * scale
    
    # Compute the new bounding box coordinates
    new_x1 = center_x - new_w / 2
    new_y1 = center_y - new_h / 2
    new_x2 = center_x + new_w / 2
    new_y2 = center_y + new_h / 2
    
    # Add extra padding and make sure it stays within the image
    x1 = max(0, int(new_x1) - pad)
    y1 = max(0, int(new_y1) - pad)
    x2 = min(w - 1, int(new_x2) + pad)
    y2 = min(h - 1, int(new_y2) + pad)
    
    return [x1, y1, x2, y2]

def find_nearest_frame(frames_meta: List[str], target_sec: int) -> str:
    """
    Given frames sampled at 1 fps, choose the frame path nearest to target second.
    """
    if not frames_meta:
        raise ValueError("frames_meta is empty")
    idx = max(0, min(int(target_sec), len(frames_meta) - 1))
    return frames_meta[idx]

def crop_by_detections(video_path: str,
                       frames_meta: List[str],
                       detections_json: Dict[str, Any],
                       out_dir: str,
                       max_crops_per_track: int = 5) -> Dict[str, Any]:
    """
    Only collect candidate crop info without writing to disk. Returns the candidate segments sampled uniformly per track;
    each segment contains the source frame path and the crop box, and the caller decides which ones to save for GPT.
    """
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    by_frame = detections_json["detections"]

    per_track: Dict[str, Dict[str, Any]] = {}
    for _, rec in by_frame.items():
        t_ms = rec.get("time_ms")
        objs = rec.get("objects", [])
        if t_ms is None or not objs:
            continue
        # Use the video resolution for boundary checks and expansion (no frames written to disk)
        h, w = height, width
        for obj in objs:
            bbox = obj.get("bbox_xyxy")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = clamp_box(*bbox, w, h, pad=8)
            if x2 <= x1 or y2 <= y1:
                continue
            tid = str(obj.get("track_id", obj.get("detection_id", "na")))
            cls_name = obj.get("class", "unknown")
            per_track.setdefault(tid, {"class": cls_name, "segments": []})
            per_track[tid]["segments"].append({
                "time_ms": int(t_ms),
                "video_path": video_path,
                "bbox": [x1, y1, x2, y2]
            })

    # Uniformly sample the candidate segments of each track
    crops = []
    for tid, rec in per_track.items():
        segs = sorted(rec["segments"], key=lambda x: x["time_ms"])
        if len(segs) > max_crops_per_track:
            picked = []
            n = len(segs)
            for k in range(max_crops_per_track):
                pos = int(round(k * (n - 1) / max(1, max_crops_per_track - 1)))
                picked.append(segs[pos])
            segs = picked
        crops.append({"track_id": tid, "class": rec["class"], "segments": segs})

    return {"crops": crops}

def build_scene_prompt(gt_annotation: Dict[str, Any], crop_info: List[Dict[str, Any]] = None) -> str:
    def filter_gt_for_prompt(raw_gt: Dict[str, Any]) -> Dict[str, Any]:
        # Keep only the fields needed for identity, events and relations; drop redundant info about file paths, timestamps and video ids
        filtered: Dict[str, Any] = {}
        if isinstance(raw_gt, dict):
            # events
            if "events" in raw_gt and isinstance(raw_gt["events"], list):
                cleaned_events = []
                for ev in raw_gt["events"]:
                    if isinstance(ev, dict):
                        ev2 = {k: v for k, v in ev.items() if k != "timestamp"}
                        # Keep the notes field because it contains important context
                        if "notes" in ev:
                            ev2["notes"] = ev["notes"]
                        cleaned_events.append(ev2)
                filtered["events"] = cleaned_events
            # instances
            if "instances" in raw_gt and isinstance(raw_gt["instances"], list):
                cleaned_insts = []
                for inst in raw_gt["instances"]:
                    if isinstance(inst, dict):
                        inst2 = {k: v for k, v in inst.items() if k not in ("annotated_at",)}
                        # Keep the track_id field because relations need it to establish the correspondence
                        if "track_id" in inst:
                            inst2["track_id"] = inst["track_id"]
                        # Keep the notes field because it contains important context
                        if "notes" in inst:
                            inst2["notes"] = inst["notes"]
                        cleaned_insts.append(inst2)
                filtered["instances"] = cleaned_insts
            # relations(old field names also supported)
            relations = raw_gt.get("relations") or raw_gt.get("relationships")
            if isinstance(relations, list):
                cleaned_rels = []
                for rel in relations:
                    if isinstance(rel, dict):
                        rel2 = {
                            "subject_id": rel.get("subject_id"),
                            "object_id": rel.get("object_id"),
                            "temporal_relations": rel.get("temporal_relations") or rel.get("temporal_relation") or [],
                            "spatial_relations": rel.get("spatial_relations") or rel.get("spatial_relation") or [],
                            "notes": rel.get("notes", "")
                        }
                        # Normalize to a list
                        if isinstance(rel2["temporal_relations"], str):
                            rel2["temporal_relations"] = [rel2["temporal_relations"]]
                        if isinstance(rel2["spatial_relations"], str):
                            rel2["spatial_relations"] = [rel2["spatial_relations"]]
                        cleaned_rels.append(rel2)
                filtered["relations"] = cleaned_rels
            
            # causes(causal annotations)
            causes = raw_gt.get("causes") or raw_gt.get("causals")
            if isinstance(causes, list):
                cleaned_causes = []
                for cause in causes:
                    if isinstance(cause, dict):
                        cause2 = {
                            "event_name": cause.get("event_name", ""),
                            "cause_reasons": cause.get("cause_reasons") or cause.get("causal_reasons") or [],
                            "notes": cause.get("notes", "")
                        }
                        # Normalize to a list
                        if isinstance(cause2["cause_reasons"], str):
                            cause2["cause_reasons"] = [cause2["cause_reasons"]]
                        cleaned_causes.append(cause2)
                filtered["causes"] = cleaned_causes
        return filtered

    # Build the crop object description
    crop_descriptions = ""
    if crop_info:
        crop_descriptions = "\nThe object crops provided are from key events in the video and show:\n"
        for i, crop in enumerate(crop_info):
            # The ego vehicle is no longer labeled specially because it is never cropped; also avoid including thetrack_id
            time_sec = round(crop.get("time_ms", 0) / 1000.0, 1)
            crop_descriptions += f"- Crop {i+1}: {crop.get('class', 'unknown')} at {time_sec}s\n"
    # Filter the GT first so categories can be pruned on demand later
    filtered_gt = filter_gt_for_prompt(gt_annotation)
    has_relations = bool(filtered_gt.get("relations"))
    has_causes = any(c.get("cause_reasons") for c in filtered_gt.get("causes", []))
    # Whether any instance exists
    has_instances_list = isinstance(filtered_gt.get("instances"), list) and len(filtered_gt.get("instances", [])) > 0

    # Decide whether to include key_entity based on whether instances exist; if instances is empty, it is not generated key_entity
    include_categories = ["event"]
    if has_instances_list:
        include_categories += ["key_entity"]
    if has_relations:
        include_categories += ["temporal", "spatial", "spatial_temporal"]
    if has_causes:
        include_categories += ["causal", "counterfactual"]
    all_categories = [
        "event", "key_entity", "temporal", "spatial", "spatial_temporal", "causal", "counterfactual"
    ]
    omit_categories = [c for c in all_categories if c not in include_categories]

    # Build the instance_grounding example dynamically depending on whether the GT has instances
    has_instances_list = isinstance(filtered_gt.get("instances"), list) and len(filtered_gt.get("instances", [])) > 0
    instances_schema_example = '"instances": {}' if not has_instances_list else '"instances": {"102": "the black car", "3": "the white truck", "ego": "the ego vehicle"}'

    base_instruction = """
You will receive three inputs:
1) A human-created GT annotation JSON (the sole source of object, event, and relation identities).
2) A set of scene frames sampled at 1 fps from the video.
3) Multiple object crops involved in the traffic event in the video.

Goal:
Produce a structured caption JSON for generating contrastive captions. 
Generate intermediate instance grounding mapping from GT track_id to a natural description. 
For each category, generate one positive caption (true fact) and one negative caption (false fact).  

Output JSON schema:
"instance_grounding": {
""" + "\n  " + instances_schema_example + "\n" + """
},
"caption_pairs": {
  "event": {
    "positive": "Factual description of the event as annotated in GT.",
    "negative": "False description with event type changed only."
  },
  "key_entity": {
    "positive": "Factual description of the specific vehicles/objects that were directly involved in the collision/accident event.",
    "negative": "False description where one vehicle/object involved in the collision/accident is replaced with a different one."
  },
  "temporal": {
    "positive": "Factual description of temporal actions and timing between participants (what actions happened when, who was doing what at what time, etc.). If GT says 'simultaneously', rephrase as 'A was doing X while B was doing Y' rather than using 'simultaneously'.",
    "negative": "False description with different temporal actions or timing (e.g., if A was reversing while B was moving forward, say A was reversing after B moved forward)."
  },
  "spatial": {
    "positive": "Factual description of spatial relation between participants.",
    "negative": "False description with spatial relation changed."
  },
  "spatial_temporal": {
    "positive": "Factual description combining spatial position and temporal event.",
    "negative": "False description with spatial or temporal part altered."
  },
  "causal": {
    "positive": "Factual description of the specific unsafe action or failure that caused the event, based on GT causes field.",
    "negative": "False description with a different, unsupported cause for the same event."
  },
  "counterfactual": {
    "positive": "Factual counterfactual consistent with GT and visual evidence.",
    "negative": "False counterfactual with unsupported hypothetical condition."
  }
}

Rules:
1) Each category must have one positive and negative caption pair.
2) Positive captions must be strictly grounded in GT and visible evidence.
3) If GT contains 'notes' fields, prioritize this information as it contains human-annotated context and additional details.
4) Negative captions must be BOTH: (a) minimal contrastive variations of the positive and (b) unequivocally FALSE given the GT and visible evidence. Do not produce negatives that could also be true, uncertain, or unverified. The variation must correspond only to the category: 
   - Event: change event type only (not objects).
   - Key entity: change objects/participants only, but keep the event context clear.
   - Temporal: change temporal actions or timing only (e.g., "A was reversing while B was moving forward" → "A was reversing after B moved forward"). If GT says 'simultaneously', rephrase as natural action descriptions rather than using 'simultaneously'.
   - Spatial: change spatial relation only. For negatives, choose a relation that is mutually exclusive with the GT relation. DO NOT use ambiguous relations like "beside", "near". Prefer strict opposites: behind ↔ in front of; left ↔ right; same lane ↔ different lane.
   - Spatial-temporal: change combined relation only.
   - Causal: change cause only. Use the 'causes' field from GT to ground causal descriptions; for negatives, keep the SAME participants and minimally negate or swap the SAME causal factor/dimension to make it mutually exclusive and clearly unsupported by GT/evidence. Do NOT reassign responsibility to different participants unless GT explicitly lists them as causal.
   - Counterfactual: change hypothetical condition only and keep it tied to actions/timing of annotated participants. Anchor the counterfactual subject to the participant(s) implicated in GT 'causes' (do NOT switch to ego unless ego is explicitly causal). The negative counterfactual must be a minimal, mutually exclusive alternative that is clearly unsupported by GT/evidence (e.g., if positive says "slowing down could have avoided the loss of control", a valid negative is "speeding up could have avoided the loss of control").
5) Build a participants mapping: for every GT instance, create a key as its track_id string and a value that is a natural description (color + type + optional role). Use ONLY this mapping when referring to objects in relations/causes and final captions.
6) Use natural disambiguation for instances descriptions (color + type + relative position or timing). The GT contains track_id for grounding only; DO NOT include IDs in captions. Ensure uniqueness of instance descriptions: avoid identical phrases for different objects. If two objects would both be "the black car", minimally disambiguate using stable cues visible in GT/frames (e.g., "the front black car" vs "the rear black car").
7) Captions must be phrased so they can be directly turned into Yes/No questions later.
8) Return valid JSON only, no explanations or extra text.

GT annotation JSON:
"""    


    # Add the filtered GT JSON
    gt_json_str = json.dumps(filtered_gt, ensure_ascii=False, indent=2)
    instruction = base_instruction + "\n" + gt_json_str
    instruction = instruction.strip()
    
    # Add the crop description
    if crop_descriptions:
        # Insert the crop description before the base annotation JSON
        insert_pos = instruction.find("Base annotation JSON")
        if insert_pos > 0:
            instruction = instruction[:insert_pos] + crop_descriptions + "\n\n" + instruction[insert_pos:]
    
    return instruction

def _compute_include_categories_from_gt(gt_annotation: Dict[str, Any]) -> List[str]:
    """Decide from the GT which categories to include (no relations: no temporal/spatial/spatial_temporal; no causes: no causal/counterfactual)"""
    try:
        # Reuse the filtering logic of build_scene_prompt
        def _filter_gt(raw_gt: Dict[str, Any]) -> Dict[str, Any]:
            relations = raw_gt.get("relations") or raw_gt.get("relationships") or []
            causes = raw_gt.get("causes") or raw_gt.get("causals") or []
            instances = raw_gt.get("instances") or []
            return {"relations": relations, "causes": causes, "instances": instances}

        filtered = _filter_gt(gt_annotation or {})
        has_relations = bool(filtered.get("relations"))
        has_causes = any(c.get("cause_reasons") for c in filtered.get("causes", []))
        has_instances = isinstance(filtered.get("instances"), list) and len(filtered.get("instances", [])) > 0
        include_categories = ["event"]
        if has_instances:
            include_categories += ["key_entity"]
        if has_relations:
            include_categories += ["temporal", "spatial", "spatial_temporal"]
        if has_causes:
            include_categories += ["causal", "counterfactual"]
        return include_categories
    except Exception:
        return ["event", "key_entity"]

def build_qa_prompt(scene_description_json: Dict[str, Any]) -> str:
    # Prune the QA categories dynamically based on which categories exist in caption_pairs
    try:
        pairs = scene_description_json.get("caption_pairs", {})
    except Exception:
        pairs = {}
    present = set([k for k, v in pairs.items() if isinstance(v, dict)])
    allowed_order = [
        "event", "key_entity", "temporal", "spatial", "spatial_temporal", "causal", "counterfactual"
    ]
    include = [c for c in allowed_order if c in present]
    omit = [c for c in allowed_order if c not in present]

    base = """
You will receive a JSON object containing caption_pairs.  
Each category contains:
- "positive": a true statement (answer must be "Yes")
- "negative": a false statement (answer must be "No")

Goal:
For each category, convert each caption into ONE Yes/No question by directly rephrasing the caption as a question.
Do NOT generate questions from scratch; ONLY rephrase the provided captions.

Output JSON schema:
{
  "contrastive_QA": {
    "event": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "key_entity": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "temporal": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "spatial": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "spatial_temporal": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "causal": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    },
    "counterfactual": {
      "positive": {"q": "string", "a": "Yes"},
      "negative": {"q": "string", "a": "No"}
    }
  }
}

Rules:
1) Each positive caption → one Yes QA pair. 
2) Each negative caption → one No QA pair.
3\uff09The Yes and No questions must be minimally contrastive and mutually exclusive (they cannot both be true or both be false for the same scene). They must share the same sentence structure, differing only in the key term specified by the category.
4) Keep object mentions consistent with caption_pairs (natural disambiguation, no IDs or numbers).
5) For causal QAs: Focus on the specific unsafe action or failure that caused the event, not the event itself.
6) Generate natural, grammatically correct questions that sound logical and fluent in English. Avoid awkward phrasing, incomplete sentences, or confusing grammar. Questions should be clear and unambiguous.
7) Return valid JSON only, no explanations or extra text.
"""
    try:
        scene_json_str = json.dumps(scene_description_json, ensure_ascii=False, indent=2)
    except Exception:
        scene_json_str = "{}"
    dynamic = (
        "\nCategory inclusion rules for THIS video (QA):\n"
        f"- Generate QA ONLY for: {include}\n"
        f"- Do NOT generate QA for: {omit}\n"
    )
    return base + dynamic + "\n\nDescription JSON:\n" + scene_json_str

def build_category_qa_prompt(category: str, positive_caption: str, negative_caption: str) -> str:
    """Prompt that generates questions for the positive and negative captions of one category prompt"""
    return f"""
Convert the following two statements into natural Yes/No questions.

Category: {category}
Positive statement (true, answer is Yes): {positive_caption}
Negative statement (false, answer is No): {negative_caption}

Rules (STRICT):
1) Each positive caption → one Yes QA pair.
2) Each negative caption → one No QA pair.
3) The Yes and No questions must be minimally contrastive and mutually exclusive (they cannot both be true or both be false for the same scene). They must share the same sentence structure, differing only in the key term specified by the category.
4) Keep object mentions consistent with the statements (natural disambiguation, no IDs or numbers). Do not introduce new actors or attributes.
5) For causal: focus on the specific unsafe action/failure (cause) itself, not the event; negatives must negate or swap the same causal factor on the same participants.
6) Generate natural, grammatically correct questions that sound logical and fluent in English. Avoid awkward phrasing, incomplete sentences, or confusing grammar. Questions should be clear and unambiguous.
7) Return valid JSON only, no explanations or extra text, using EXACTLY this format:
{{
  "positive_question": "your question for the positive statement",
  "negative_question": "your question for the negative statement"
}}

Output:
""".strip()

def generate_qa_from_captions(caption_pairs: Dict[str, Any], model_name: str, openai_key: str, gt_annotation: Dict[str, Any] = None) -> Dict[str, Any]:
    """Generate positive/negative questions for each category; answers are filled in manually"""
    result = {"contrastive_QA": {}}
    
    # Filter the allowed categories by GT, to avoid generating temporal/spatial/spatial_temporal
    allowed = set(_compute_include_categories_from_gt(gt_annotation or {}))

    for category, pair in caption_pairs.items():
        if category not in allowed:
            continue
        if not isinstance(pair, dict):
            continue
        pos_caption = pair.get("positive", "")
        neg_caption = pair.get("negative", "")
        
        if not pos_caption or not neg_caption:
            continue
        
        print(f"Generating QA for category: {category}")
        
        # Generate positive and negative questions for this category
        prompt = build_category_qa_prompt(category, pos_caption, neg_caption)
        parts = build_text_only_parts(prompt)
        
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            resp = client.responses.create(
                model=model_name,
                input=[{"role": "user", "content": parts}],
                # Note: the Responses API currently does not support the temperature parameter
                # temperature=0,
                max_output_tokens=300
            )
            raw = resp.output_text.strip()
            
            # Parse the JSON response
            try:
                qa_response = json.loads(raw)
                pos_q = qa_response.get("positive_question", "").strip()
                neg_q = qa_response.get("negative_question", "").strip()
            except json.JSONDecodeError:
                # Try to extract JSON
                s = raw.find("{")
                e = raw.rfind("}")
                if s >= 0 and e > s:
                    qa_response = json.loads(raw[s:e+1])
                    pos_q = qa_response.get("positive_question", "").strip()
                    neg_q = qa_response.get("negative_question", "").strip()
                else:
                    raise
            
            # Check that the questions are non-empty
            if not pos_q:
                pos_q = f"Did {pos_caption.lower()}?" if not pos_caption.endswith("?") else pos_caption
            if not neg_q:
                neg_q = f"Did {neg_caption.lower()}?" if not neg_caption.endswith("?") else neg_caption
                
        except Exception as e:
            print(f"Error generating questions for {category}: {e}")
            pos_q = f"Did {pos_caption.lower()}?" if not pos_caption.endswith("?") else pos_caption
            neg_q = f"Did {neg_caption.lower()}?" if not neg_caption.endswith("?") else neg_caption
        
        # Fill in the answers manually
        result["contrastive_QA"][category] = {
            "positive": {"q": pos_q, "a": "Yes"},
            "negative": {"q": neg_q, "a": "No"}
        }
    
    return result

def extract_event_seconds(gt_annotation: Dict[str, Any]) -> set:
    secs = set()
    events = gt_annotation.get("events") or []
    print(f"Extracting event seconds from {len(events)} events")
    for ev in events:
        print(f"Event: {ev}")
        # common fields
        if "start_sec" in ev:
            try:
                secs.add(int(round(float(ev.get("start_sec", 0)))))
                print(f"Added start_sec: {int(round(float(ev.get('start_sec', 0))))}")
            except Exception:
                pass
        if "end_sec" in ev:
            try:
                secs.add(int(round(float(ev.get("end_sec", 0)))))
                print(f"Added end_sec: {int(round(float(ev.get('end_sec', 0))))}")
            except Exception:
                pass
        # alternative fields
        if "time_sec" in ev:
            try:
                secs.add(int(round(float(ev.get("time_sec", 0)))))
                print(f"Added time_sec: {int(round(float(ev.get('time_sec', 0))))}")
            except Exception:
                pass
        if "time_ms" in ev:
            try:
                secs.add(int(round(float(ev.get("time_ms", 0)) / 1000.0)))
                print(f"Added time_ms: {int(round(float(ev.get('time_ms', 0)) / 1000.0))}")
            except Exception:
                pass
        if "timestamp" in ev:
            try:
                secs.add(int(round(float(ev.get("timestamp", 0)))))
                print(f"Added timestamp: {int(round(float(ev.get('timestamp', 0))))}")
            except Exception:
                pass
        # Handle the start_ms and end_ms fields
        if "start_ms" in ev:
            try:
                secs.add(int(round(float(ev.get("start_ms", 0)) / 1000.0)))
                print(f"Added start_ms: {int(round(float(ev.get('start_ms', 0)) / 1000.0))}")
            except Exception:
                pass
        if "end_ms" in ev:
            try:
                secs.add(int(round(float(ev.get("end_ms", 0)) / 1000.0)))
                print(f"Added end_ms: {int(round(float(ev.get('end_ms', 0)) / 1000.0))}")
            except Exception:
                pass
    print(f"Final event seconds: {secs}")
    return secs

def select_subset(paths: List[str], k: int) -> List[str]:
    if len(paths) <= k:
        return paths
    out = []
    n = len(paths)
    for i in range(k):
        pos = int(round(i * (n - 1) / max(1, k - 1)))
        out.append(paths[pos])
    return out

def img_to_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        mime = "image/jpeg"
    elif ext == ".png":
        mime = "image/png"
    else:
        raise ValueError(f"unsupported image type {ext} for {path}")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"

def build_interleaved_parts(instruction_text: str, scene_paths: List[str], crop_paths: List[str]) -> List[Dict[str, Any]]:
    parts = [{"type": "input_text", "text": instruction_text}]
    for p in scene_paths:
        parts.append({"type": "input_image", "image_url": img_to_data_url(p)})
    for p in crop_paths:
        parts.append({"type": "input_image", "image_url": img_to_data_url(p)})
    return parts

def build_text_only_parts(instruction_text: str) -> List[Dict[str, Any]]:
    return [{"type": "input_text", "text": instruction_text}]

# --------------- OpenAI Call ---------------

def call_openai(parts: List[Dict[str, Any]], model_name: str, openai_key: str) -> Dict[str, Any]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.responses.create(
        model=model_name,
        input=[{"role": "user", "content": parts}],
        # Note: the Responses API currently does not support the temperature parameter
        # temperature=0,
        max_output_tokens=2000,
    )
    # Get the response text (following usage elsewhere)
    raw = resp.output_text
    
    # Check whether raw is empty or None
    if raw is None:
        print(f"ERROR: API returned None response")
        print(f"DEBUG: Response object type: {type(resp)}")
        print(f"DEBUG: Response object: {resp}")
        raise ValueError("API returned None response")
    
    # Convert to a string and strip surrounding whitespace
    raw = str(raw).strip()
    
    if not raw:
        print(f"ERROR: API returned empty string response")
        print(f"DEBUG: Response object: {resp}")
        raise ValueError("API returned empty string response")
    
    # Strict parse JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"WARNING: JSON decode error: {e}")
        print(f"DEBUG: Raw response text (first 500 chars): {raw[:500]}")
        # Try to extract the JSON part
        s = raw.find("{")
        e_pos = raw.rfind("}")
        if s >= 0 and e_pos > s:
            try:
                return json.loads(raw[s:e_pos+1])
            except json.JSONDecodeError as e2:
                print(f"ERROR: Failed to extract JSON from response: {e2}")
                raise ValueError(f"Failed to parse JSON from API response. First 200 chars: {raw[:200]}")
        raise ValueError(f"Failed to parse JSON from API response. First 200 chars: {raw[:200]}")

# --------------- Main flow ---------------

def process_one_video(vpath: str,
                      gt_dir: str,
                      det_dir: str,
                      out_root: str,
                      max_scene_frames: int,
                      max_crops_per_track: int,
                      max_crops_total: int,
                      call_api: bool,
                      model_name: str,
                      openai_key: str) -> Dict[str, Any]:
    video_id = os.path.splitext(os.path.basename(vpath))[0]
    vdir = os.path.join(out_root, video_id)
    frames_dir = os.path.join(vdir, "frames_1fps")
    crops_dir = os.path.join(vdir, "crops")
    scene_caption_path = os.path.join(vdir, "scene_caption.json")
    qas_path = os.path.join(vdir, "contrasive_QAs.json")
    attachments_path = os.path.join(vdir, "attachments.json")
    ann_copy_path = os.path.join(vdir, f"{video_id}_annotation.json")

    # Resume support - skip this video if its outputs already exist
    def _has_files(d: str) -> bool:
        return os.path.isdir(d) and any(fn.lower().endswith((".jpg", ".jpeg", ".png")) for fn in os.listdir(d))

    if os.path.isdir(vdir):
        frames_ok = _has_files(frames_dir)
        crops_ok = _has_files(crops_dir)
        attachments_ok = os.path.exists(attachments_path)
        api_outputs_ok = os.path.exists(scene_caption_path) and os.path.exists(qas_path)
        api_ok = (not call_api) or api_outputs_ok
        # Ensure the original annotation JSON is copied to the output folder even when skipping
        try:
            src_ann = os.path.join(gt_dir, f"{video_id}_annotation.json")
            if os.path.exists(src_ann) and not os.path.exists(ann_copy_path):
                ensure_dir(vdir)
                shutil.copy2(src_ann, ann_copy_path)
        except Exception:
            pass
        # If API outputs already exist, skip immediately (even if frames/crops/attachments are missing)
        if call_api and api_outputs_ok:
            print(f"[Skip] {video_id} API outputs already exist in {vdir}")
            return {
                "video_id": video_id,
                "workdir": vdir,
                "gt_json": os.path.join(gt_dir, f"{video_id}_annotation.json"),
                "detections_json": os.path.join(det_dir, f"{video_id}_detr_results.json"),
                "frames_dir": frames_dir,
                "crops_dir": crops_dir,
                "attachments_json": attachments_path,
                "instruction_txt": os.path.join(vdir, "gpt_instruction.txt"),
                "scene_caption_json": scene_caption_path,
                "contrastive_qas_json": qas_path
            }
        if frames_ok and crops_ok and attachments_ok and api_ok:
            print(f"[Skip] {video_id} already processed in {vdir}")
            return {
                "video_id": video_id,
                "workdir": vdir,
                "gt_json": os.path.join(gt_dir, f"{video_id}_annotation.json"),
                "detections_json": os.path.join(det_dir, f"{video_id}_detr_results.json"),
                "frames_dir": frames_dir,
                "crops_dir": crops_dir,
                "attachments_json": attachments_path,
                "instruction_txt": os.path.join(vdir, "gpt_instruction.txt"),
                "scene_caption_json": scene_caption_path if call_api else None,
                "contrastive_qas_json": qas_path if call_api else None
            }

    ensure_dir(vdir); ensure_dir(frames_dir); ensure_dir(crops_dir)

    # Read the GT and detections
    video_basename = os.path.basename(vpath)
    video_id = os.path.splitext(video_basename)[0]
    gt_path = os.path.join(gt_dir, f"{video_id}_annotation.json")
    det_path = os.path.join(det_dir, f"{video_id}_detr_results.json")
    
    print(f"Loading GT from: {gt_path}")
    print(f"Loading detections from: {det_path}")
    
    gt_ann = load_json(gt_path)
    # Copy original annotation JSON into the output directory for auditing
    try:
        if os.path.exists(gt_path):
            if not os.path.exists(ann_copy_path):
                shutil.copy2(gt_path, ann_copy_path)
    except Exception:
        pass
    
    try:
        det = load_json(det_path)
    except Exception as e:
        print(f"Error loading detection file: {e}")
        print("Creating empty detection result")
        det = {"detections": {}}

    # Extract frames at 1 fps (reuse if they exist)
    existing_frames = [
        os.path.join(frames_dir, f) for f in sorted(os.listdir(frames_dir))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ] if os.path.isdir(frames_dir) else []
    if existing_frames:
        frames_meta = existing_frames
    else:
        frames_meta = extract_frames(vpath, frames_dir)
    scene_paths = select_subset(frames_meta, min(5, max_scene_frames))

    # Cropping, local only
    crops_index = crop_by_detections(
        video_path=vpath,
        frames_meta=frames_meta,
        detections_json=det,
        out_dir=crops_dir,
        max_crops_per_track=max_crops_per_track
    )
    # Get the video resolution for boundary checks of manual GT boxes
    try:
        _cap_tmp = cv2.VideoCapture(vpath)
        video_width = int(_cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(_cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
        _cap_tmp.release()
    except Exception:
        video_width, video_height = 0, 0
    # Merge the manually annotated GT object boxes into the candidate segments (same format as detection results)
    try:
        per_track_map = {}
        for e in crops_index.get("crops", []):
            per_track_map[e.get("track_id")] = e
        for inst in gt_ann.get("instances", []):
            bbox = inst.get("bbox_xyxy")
            t_ms = inst.get("frame_time_ms")
            if not bbox or t_ms is None:
                continue
            tid = str(inst.get("track_id", "unknown"))
            cls_name = inst.get("class", "unknown")
            # Skip the ego vehicle (ego)——do not generate any crop
            if isinstance(cls_name, list):
                cls_str = " ".join(cls_name).lower()
            else:
                cls_str = str(cls_name or "").lower()
            
            if tid.lower() == "ego" or "ego" in cls_str:
                continue
            try:
                t_ms_int = int(float(t_ms))
            except Exception:
                continue
            # Use the video resolution directly for boundary checks
            h, w = video_height, video_width
            x1, y1, x2, y2 = clamp_box(*bbox, w, h, pad=8)
            if x2 <= x1 or y2 <= y1:
                continue
            seg = {
                "time_ms": int(t_ms_int),
                "video_path": vpath,
                "bbox": [x1, y1, x2, y2]
            }
            if tid in per_track_map:
                per_track_map[tid]["segments"].append(seg)
            else:
                per_track_map[tid] = {"track_id": tid, "class": cls_name, "segments": [seg]}
        crops_index["crops"] = list(per_track_map.values())
    except Exception:
        pass
    print(f"crops_index: {crops_index}")
    print(f"Number of crops: {len(crops_index.get('crops', []))}")
    if len(crops_index.get('crops', [])) == 0:
        print("Warning: No crops found in detection results!")
        # If the detections contain no track info, virtual tracks could be created from the GT objects
        # not handled for now
    # Only generate the crops that will be sent to GPT (keeping only segments at event time) and save only those crops
    event_secs = extract_event_seconds(gt_ann)
    
    # Group by track_id; for each track select at most two at event time:frame
    track_event_segments = {}
    
    # Print the event time info
    print(f"Event seconds: {event_secs}")
    
    # Get the object ids involved in the accident from the GT, excludingego vehicle
    involved_track_ids = set()
    for instance in gt_ann.get("instances", []):
        track_id = instance["track_id"]
        # Skip the ego vehicle; no need to generate one for it:crop
        class_info = instance.get("class", "")
        if isinstance(class_info, list):
            class_str = " ".join(class_info).lower()
        else:
            class_str = str(class_info).lower()
        
        if track_id.lower() != "ego" and "ego" not in class_str:
            involved_track_ids.add(track_id)
    print(f"Involved track IDs from GT (excluding ego): {involved_track_ids}")
    
    # If no object is detected, virtual crop data could be created from the GT
    if len(crops_index.get('crops', [])) == 0:
        print("Creating virtual crops based on GT data...")
        # Virtual crop data could be created here from the GT object info
        # this logic is not implemented for now
    
    for entry in crops_index.get("crops", []):
        track_id = entry["track_id"]
        cls_name = entry["class"]
        
        # Only process objects involved in the accident
        if track_id not in involved_track_ids:
            # print(f"Skipping track {track_id} (not involved in accident)")
            continue
            
        event_segments = []
        
        print(f"Processing track {track_id}, class {cls_name}")
        
        # Select the segments at event time
        for seg in entry["segments"]:
            seg_sec = int(round(seg["time_ms"] / 1000.0))
            print(f"  Segment time: {seg_sec}s, in event: {seg_sec in event_secs}")
            if seg_sec in event_secs:
                # Add the track_id and class info to the segment
                seg["track_id"] = track_id
                seg["class"] = cls_name
                event_segments.append(seg)
        
        print(f"  Found {len(event_segments)} segments in event time")
        
        # Prefer segments within the event time; otherwise use segments outside it
        if event_segments:
            # Segments within the event time exist: select 1 per instance
            track_event_segments[track_id] = select_subset(event_segments, 1)
        else:
            # No segments within the event time: select 1 from all segments
            all_segments = []
            for seg in entry["segments"]:
                # Add the track_id and class info to the segment
                seg_copy = seg.copy()
                seg_copy["track_id"] = track_id
                seg_copy["class"] = cls_name
                all_segments.append(seg_copy)
            track_event_segments[track_id] = select_subset(all_segments, 1)
            print(f"  No event segments found, selected {len(track_event_segments[track_id])} segments from all available")
    
    # Merge all selected segments into one list
    planned = []
    for segments in track_event_segments.values():
        planned.extend(segments)

    crop_paths = []
    for seg in planned:
        # Defensively skip the ego vehicle
        seg_class = seg.get("class", "")
        if isinstance(seg_class, list):
            seg_class_str = " ".join(seg_class).lower()
        else:
            seg_class_str = str(seg_class).lower()
        
        if str(seg.get("track_id", "")).lower() == "ego" or "ego" in seg_class_str:
            continue
        # Read frames from the video into memory by millisecond
        try:
            src = read_frame_ms(vpath, int(seg["time_ms"]))
        except Exception:
            continue
        x1, y1, x2, y2 = seg["bbox"]
        # Apply the 1.1x scale and boundary check
        x1_scaled, y1_scaled, x2_scaled, y2_scaled = clamp_box(x1, y1, x2, y2, src.shape[1], src.shape[0], pad=8, scale=1.1)
        crop = src[y1_scaled:y2_scaled, x1_scaled:x2_scaled]
        if crop.size == 0:
            continue
        out_name = f"crop_t{seg['time_ms']}_{x1_scaled}_{y1_scaled}_{x2_scaled}_{y2_scaled}.jpg"
        out_path = os.path.join(crops_dir, out_name)
        if not os.path.exists(out_path):
            cv2.imwrite(out_path, crop)
        crop_paths.append(out_path)

    # Build the text and attachment list for GPT (stage 1: scene description)
    crop_info = []
    for seg in planned:
        seg_class = seg.get("class", "")
        if isinstance(seg_class, list):
            seg_class_str = " ".join(seg_class).lower()
        else:
            seg_class_str = str(seg_class).lower()
        
        is_ego = "ego" in seg_class_str or seg.get("track_id", "").lower() == "ego"
        crop_info.append({
            "track_id": seg.get("track_id", "unknown"),
            "class": seg.get("class", "unknown"),
            "time_ms": seg.get("time_ms", 0),
            "is_ego": is_ego
        })

    scene_prompt = build_scene_prompt(gt_ann, crop_info)
    attach = {"video_id": video_id, "scene_frames": scene_paths, "object_crops": crop_paths}
    save_json(os.path.join(vdir, "attachments.json"), attach)
    with open(os.path.join(vdir, "gpt_instruction.txt"), "w", encoding="utf-8") as f:
        f.write(scene_prompt)

    if call_api:
        scene_caption = None
        # Stage 1: generate the scene description (reuse if it exists)
        if os.path.exists(scene_caption_path):
            try:
                scene_caption = load_json(scene_caption_path)
                print(f"[Reuse] scene caption exists: {scene_caption_path}")
            except Exception:
                scene_caption = None
        if scene_caption is None:
            parts_1 = build_interleaved_parts(scene_prompt, scene_paths, crop_paths)
            request_dump_1 = {
                "model": model_name,
                "input": [{"role": "user", "content": parts_1}],
                "temperature": 0,
                "max_output_tokens": 2000
            }
            save_json(os.path.join(vdir, "gpt_request_scene.json"), request_dump_1)
            scene_caption = call_openai(parts_1, model_name, openai_key)
            save_json(scene_caption_path, scene_caption)

        # Stage 2: generate the contrastive QA (reuse if it exists)
        if os.path.exists(qas_path):
            print(f"[Reuse] contrastive QAs exist: {qas_path}")
        else:
            # Use the new per-category generation logic
            caption_pairs = scene_caption.get("caption_pairs", {})
            qas = generate_qa_from_captions(caption_pairs, model_name, openai_key, gt_annotation=gt_ann)
            save_json(qas_path, qas)

    return {
        "video_id": video_id,
        "workdir": vdir,
        "gt_json": gt_path,
        "detections_json": det_path,
        "frames_dir": frames_dir,
        "crops_dir": crops_dir,
        "attachments_json": os.path.join(vdir, "attachments.json"),
        "instruction_txt": os.path.join(vdir, "gpt_instruction.txt"),
        "scene_caption_json": scene_caption_path if call_api else None,
        "contrastive_qas_json": qas_path if call_api else None
    }

def main():
    ap = argparse.ArgumentParser(description="Traffic video enrichment with interleaved inputs for GPT 4o")
    ap.add_argument("--videos_dir", required=True, help="videos directory")
    ap.add_argument("--gt_dir", required=True, help="GT annotation JSON directory")
    ap.add_argument("--detections_dir", required=True, help="detections JSON directory used only for local cropping")
    ap.add_argument("--out_dir", required=True, help="output directory")
    ap.add_argument("--max_scene_frames", type=int, default=5, help="max scene frames for GPT (default 5)")
    ap.add_argument("--max_crops_per_track", type=int, default=1, help="max crops per track for local saving (default 1)")
    ap.add_argument("--max_crops_total", type=int, default=6, help="max total crops for GPT")
    ap.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    ap.add_argument("--no_api", action="store_true", help="prepare data only without calling OpenAI")
    args = ap.parse_args()

    openai_key = os.environ.get("OPENAI_API_KEY")
    if not args.no_api and not openai_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    ensure_dir(args.out_dir)
    # New logic: the GT directory is authoritative; iterate over *_annotation.jsonand locate the matching video
    # Start from the videos instead (consistent with the Annotation App logic):
    # Scan all videos under videos_dir (recursively); for each video, check that a matching annotation exists and its events are non-empty
    all_video_files = list_videos_recursive(args.videos_dir)
    videos_with_gt = []
    total_videos = len(all_video_files)
    for vfile in all_video_files:
        video_id = os.path.splitext(os.path.basename(vfile))[0]
        gt_path = os.path.join(args.gt_dir, f"{video_id}_annotation.json")
        if not os.path.exists(gt_path):
            continue
        try:
            with open(gt_path, 'r', encoding='utf-8') as f:
                annotation_data = json.load(f)
        except Exception:
            continue
        events = annotation_data.get('events', [])
        if not events:
            continue
        # Valid: add to the processing list
        videos_with_gt.append(vfile)

    print(f"Found {len(videos_with_gt)} videos to process from {total_videos} scanned videos with existing annotations and non-empty events")
    
    if not videos_with_gt:
        raise RuntimeError("no videos with GT annotations and non-empty events found")

    summary = {"items": []}
    i = 0
    # Skip the first sample and start from the second
    for i, vpath in enumerate(videos_with_gt):
        info = process_one_video(
            vpath=vpath,
            gt_dir=args.gt_dir,
            det_dir=args.detections_dir,
            out_root=args.out_dir,
            max_scene_frames=args.max_scene_frames,
            max_crops_per_track=args.max_crops_per_track,
            max_crops_total=args.max_crops_total,
            call_api=not args.no_api,
            model_name=args.model,
            openai_key=openai_key
        )
        summary["items"].append(info)
        # if i > 10:
        #     break

    save_json(os.path.join(args.out_dir, "summary.json"), summary)
    print("done. summary written to", os.path.join(args.out_dir, "summary.json"))

if __name__ == "__main__":
    main()