# Counterfactual Video Generation

The counterfactual video v− of each scene continues the pre-accident part of the real clip without the accident. It was made with [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2) (Video2World, 2B). Built on NVIDIA Cosmos.

You do not need this step to use CCTVBench: the generated frames are in the dataset, and [2_DATA_PREP.md](2_DATA_PREP.md) rebuilds the videos. The full instructions, including the input layout, are in [generation/README.md](../generation/README.md).

## Summary

1. Clone Cosmos-Predict2 at commit `661da47` and apply [generation/cosmos_predict2.patch](../generation/cosmos_predict2.patch). The patch changes `cosmos_predict2/pipelines/video2world.py` and `multiview.py`: letterbox resizing instead of center cropping, and padding of very short conditioning clips to 5 frames.
2. Install the upstream environment and download the checkpoints following the upstream documentation. The weights are under the NVIDIA Open Model License and are not part of this repository.
3. Copy `generation/scripts/` and `generation/prompts/` into the checkout and run the chain from there.

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.git
cd cosmos-predict2
git checkout 661da47
git apply path/to/CCTVBench/generation/cosmos_predict2.patch
cp -r path/to/CCTVBench/generation/scripts .
cp -r path/to/CCTVBench/generation/prompts .
export PYTHONPATH=$(pwd)
```

```bash
# 1. generate the counterfactual continuation
python scripts/simple_video_completion.py \
    --metadata_json contrastive_videos/complete_processing_metadata.json \
    --input_dir contrastive_videos/videos_processed_normal_part_1 \
    --output_dir output_contrastive_videos \
    --resume --disable_guardrail --force

# 2. concatenate the conditioning part and the generated part
python scripts/concat_parts_to_full.py \
    --origin_full_dir contrastive_videos/videos_processed_origin_full \
    --meta_json contrastive_videos/complete_processing_metadata.json

# 3. align resolution, fps and duration of each video pair
python scripts/postprocess_video_pairs.py \
    --generated_dir contrastive_videos/videos_cosmos_full \
    --original_dir contrastive_videos/videos_processed_origin_full \
    --output_dir video_full

# 4. build the QA file of the video pairs
python scripts/generate_qas_for_video_full.py \
    --video_full_dir video_full --source_qa_dir contrastive_videos/QAs \
    --output_qa_file video_full_QAs.json
```

The continuation prompt depends on the camera view (`roadside` or `driving`), which is stored per scene in `annotations/scenes_annotations.json` of the dataset. [generation/README.md](../generation/README.md) explains how to pass it.

## License

`generation/cosmos_predict2.patch` and `generation/scripts/` are under Apache-2.0, like the upstream code. See [generation/NOTICE](../generation/NOTICE) and [generation/LICENSE.cosmos-predict2](../generation/LICENSE.cosmos-predict2).
