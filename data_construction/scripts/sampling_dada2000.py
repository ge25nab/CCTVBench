# Select the videos whose source_dataset is 07_3_DADA-2000 from the video summary JSON, extract frames + ViT features, cluster-sample 400 entries, and keep the other sources unchanged when saving
# English: From video_summary_full_videos_4-30s-dad400-ccd400.json, filter items with source_dataset == 07_3_DADA-2000, extract ViT features, cluster-select 400, keep other sources unchanged

import argparse
import os
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
import logging
import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
import torchvision.transforms as T
import hashlib

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
_VIT_TRANSFORM = _WEIGHTS.transforms()
_VIT_MODEL = vit_b_16(weights=_WEIGHTS).to(_DEVICE).eval()

_ap = argparse.ArgumentParser(description="Cluster-sample videos of one source dataset from a video summary JSON.")
_ap.add_argument("--summary", required=True, type=Path, help="input video summary JSON")
_ap.add_argument("--output", required=True, type=Path, help="output JSON with the selected entries")
_ap.add_argument("--features-dir", type=Path, default=Path("features_cache") / "dada2000_vit_b16_logits", help="ViT feature cache directory")
_args = _ap.parse_args()
FEATURES_DIR = _args.features_dir
FEATURES_DIR.mkdir(parents=True, exist_ok=True)


def sample_frames_from_video(video_path: str, num_frames: int = 10):
    import cv2
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames or total_frames == 0:
        indices = list(range(total_frames)) * (num_frames // max(total_frames, 1) + 1)
        indices = indices[:num_frames]
    else:
        indices = [int(i * total_frames / num_frames + total_frames / (2 * num_frames)) for i in range(num_frames)]
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames


def extract_vit_feature(frames):
    to_tensor = T.ToTensor()
    batch_tensors = []
    for img in frames:
        tensor = to_tensor(img)
        batch_tensors.append(_VIT_TRANSFORM(tensor))
    if len(batch_tensors) == 0:
        return np.zeros((1000,), dtype=np.float32)
    batch = torch.stack(batch_tensors, dim=0).to(_DEVICE)
    with torch.no_grad():
        logits = _VIT_MODEL(batch)
        vid_vec = logits.mean(dim=0)
    return vid_vec.detach().cpu().numpy().astype(np.float32)


def path_to_cache(video_path: str) -> Path:
    h = hashlib.sha1(video_path.encode('utf-8')).hexdigest()
    return FEATURES_DIR / f"{h}.npy"


def get_or_compute_feature(video_path: str) -> np.ndarray:
    cache_path = path_to_cache(video_path)
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except Exception as e:
            logging.warning(f"Failed to load cache {cache_path}: {e}. Recomputing.")
    frames = sample_frames_from_video(video_path, num_frames=10)
    feat = extract_vit_feature(frames)
    try:
        np.save(cache_path, feat)
    except Exception as e:
        logging.warning(f"Failed to save cache {cache_path}: {e}")
    return feat


# Chain from the previous merged output if available
SUMMARY_JSON = _args.summary
OUTPUT_SELECTED = _args.output

# 1) Load and filter DADA-2000 items
logging.info(f"Loading summary from: {SUMMARY_JSON}")
with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
    summary = json.load(f)

items = summary["items"] if isinstance(summary, dict) and "items" in summary else summary
logging.info(f"Parsed items count: {len(items)}")
dada_videos = []
dada_items = []
for it in items:
    sd = it.get("source_dataset")
    sds = it.get("source_datasets") or []
    if sd == "07_3_DADA-2000" or (isinstance(sds, list) and "07_3_DADA-2000" in sds):
        vp = it.get("absolute_path") or it.get("path") or it.get("source")
        if isinstance(vp, str) and os.path.isfile(vp):
            dada_videos.append(vp)
            dada_items.append(it)

# Deduplicate while keeping alignment
seen = set()
videos_dedup = []
items_dedup = []
for vp, it in zip(dada_videos, dada_items):
    if vp in seen:
        continue
    seen.add(vp)
    videos_dedup.append(vp)
    items_dedup.append(it)
dada_videos = videos_dedup
dada_items = items_dedup
logging.info(f"Filtered 07_3_DADA-2000 videos: {len(dada_videos)} (after dedup)")

if len(dada_videos) == 0:
    raise SystemExit("No videos found with source_dataset == 07_3_DADA-2000")

# 2) Extract or load cached features
logging.info("Extracting or loading cached features for filtered videos ...")
dada_features = []
for video_path in tqdm(dada_videos, desc="Features (cache) DADA-2000"):
    feat = get_or_compute_feature(video_path)
    dada_features.append(feat)
dada_features = np.stack(dada_features)

# 3) Cluster within DADA subset and select up to 400
from sklearn.cluster import KMeans

num_clusters = min(400, len(dada_videos))
logging.info(f"Clustering k={num_clusters} on {len(dada_videos)} videos ...")
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(dada_features)

selected_indices = []
for i in range(num_clusters):
    cluster_member_indices = np.where(cluster_labels == i)[0]
    if len(cluster_member_indices) == 0:
        continue
    cluster_center = kmeans.cluster_centers_[i]
    member_features = dada_features[cluster_member_indices]
    dists = np.linalg.norm(member_features - cluster_center, axis=1)
    closest_idx_in_cluster = cluster_member_indices[np.argmin(dists)]
    selected_indices.append(closest_idx_in_cluster)

selected_items = [dada_items[i] for i in selected_indices]
selected_video_set = set(dada_videos[i] for i in selected_indices)

# 4) Save: keep non-DADA items unchanged; replace DADA items by selected ones, preserving order and top-level structure
if isinstance(summary, dict):
    merged_items = []
    for it in items:
        sd = it.get("source_dataset")
        sds = it.get("source_datasets") or []
        is_dada = (sd == "07_3_DADA-2000") or (isinstance(sds, list) and "07_3_DADA-2000" in sds)
        if not is_dada:
            merged_items.append(it)
        else:
            vp = it.get("absolute_path") or it.get("path") or it.get("source")
            if isinstance(vp, str) and vp in selected_video_set:
                merged_items.append(it)
    output_obj = dict(summary)
    output_obj["items"] = merged_items
else:
    merged_items = []
    for it in items:
        sd = it.get("source_dataset")
        sds = it.get("source_datasets") or []
        is_dada = (sd == "07_3_DADA-2000") or (isinstance(sds, list) and "07_3_DADA-2000" in sds)
        if not is_dada:
            merged_items.append(it)
        else:
            vp = it.get("absolute_path") or it.get("path") or it.get("source")
            if isinstance(vp, str) and vp in selected_video_set:
                merged_items.append(it)
    output_obj = merged_items

with open(OUTPUT_SELECTED, "w", encoding="utf-8") as f:
    json.dump(output_obj, f, ensure_ascii=False, indent=2)
logging.info(f"Written selected items to: {OUTPUT_SELECTED}")

print(f"Selected from {len(dada_videos)} DADA-2000 source videos: {len(selected_items)} entries, saved to {OUTPUT_SELECTED}")
print(f"Selected {len(selected_items)} items from {len(dada_videos)} DADA-2000-source videos, saved to {OUTPUT_SELECTED}")


