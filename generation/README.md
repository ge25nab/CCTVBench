# Counterfactual video generation

This directory contains the scripts and the Cosmos-Predict2 patch used to turn an
accident clip (the "positive" video) into its counterfactual "no accident" clip (the
"negative" video). It is not needed to run the evaluation: the evaluation only reads
prediction files. See `NOTICE` for licensing (Built on NVIDIA Cosmos).

## 1. Set up Cosmos-Predict2

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.git
cd cosmos-predict2
git checkout 661da47
git apply path/to/CCTVBench/generation/cosmos_predict2.patch
```

Install the environment and download the checkpoints (Cosmos-Predict2-2B-Video2World and
the text encoder / guardrail files) following the upstream documentation. The weights are
under NVIDIA's own model license and are not part of this repository.

Copy the files of this directory into the cosmos-predict2 checkout:

```bash
cp -r path/to/CCTVBench/generation/scripts .
cp -r path/to/CCTVBench/generation/prompts .
```

## 2. Inputs

All paths below are relative to the cosmos-predict2 checkout; adapt them freely.

- `contrastive_videos/videos_processed_normal_part_1/`: the conditioning part (the clip before
  the accident) of each scene, as `<video_id>.mp4`.
- `contrastive_videos/videos_processed_origin_full/`: the original full-length clips.
- `contrastive_videos/complete_processing_metadata.json`: `{"videos": [...]}` with one entry per
  scene holding `video_id`, the original duration/fps/resolution (`original_meta` or
  `processing_info`) and the extracted duration.
- `contrastive_videos/QAs/<video_id>/contrasive_QAs.json` (sic, original file name): the question/answer annotation of each scene (used by step 4).
- Camera view, which selects the continuation prompt (`roadside` or `driving`; anything else falls back to `driving`).
  `simple_video_completion.py` reads it first from `<annotation_dir>/<video_id>/<video_id>_annotation.json`
  (field `annotation_metadata.annotator_info.view`, directory set with `--annotation_dir`, default
  `contrastive_videos/QAs`), and otherwise from the `view` key of the scene entry in the metadata JSON.
  The keys of the released `annotations/scenes_annotations.json` are the scene ids, which are the `video_id`s
  used here. It has a top-level `view` field per scene, so the simplest
  setup is to copy it into the `view` key of every entry of `complete_processing_metadata.json`
  (and make sure no per-scene `_annotation.json` file exists that would override it).

## 3. Run the chain in order

Run from the cosmos-predict2 checkout with `export PYTHONPATH=$(pwd)`. `examples.video2world` imports as a
namespace package, so `examples/` needs no `__init__.py`.

```bash
# 1. Generate the counterfactual continuation (chained, auto-regressive segments; multi-GPU via --num_gpus)
python scripts/simple_video_completion.py \
  --metadata_json contrastive_videos/complete_processing_metadata.json \
  --input_dir contrastive_videos/videos_processed_normal_part_1 \
  --output_dir output_contrastive_videos \
  --resume --disable_guardrail --force

# 2. Concatenate the conditioning part and the generated part to a full-length video
python scripts/concat_parts_to_full.py \
  --origin_full_dir contrastive_videos/videos_processed_origin_full \
  --meta_json contrastive_videos/complete_processing_metadata.json

# 3. Align resolution, fps and duration of each positive/negative pair
python scripts/postprocess_video_pairs.py \
  --generated_dir contrastive_videos/videos_cosmos_full \
  --original_dir contrastive_videos/videos_processed_origin_full \
  --output_dir video_full

# 4. Build the QA file for the video pairs (negative videos get the flipped answers)
python scripts/generate_qas_for_video_full.py \
  --video_full_dir video_full --source_qa_dir contrastive_videos/QAs \
  --output_qa_file video_full_QAs.json

# 5. Optional: stack positive and negative vertically for a visual check
python scripts/merge_videos_side_by_side.py --video_full_dir video_full --output_dir video_contrastive_vertical
```

`scripts/postprocess_enforce_duration_fps.py` is called by step 1 and does not need to be run by hand.

`prompts/video2world/negative/default.txt` is the generic Cosmos negative prompt. The positive
(continuation) prompts and the negative prompt used by step 1 are defined in
`scripts/simple_video_completion.py`.
