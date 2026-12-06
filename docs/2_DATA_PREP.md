# Data Preparation

CCTVBench has two parts:

- the **dataset** on [Hugging Face](https://huggingface.co/datasets/ge25nab/CCTVBench): questions, scene table, annotations, the predictions of all evaluated models, and the generated frames of the counterfactual videos;
- the **source videos** of CCD, DAD, DADA-2000 and SUTD-TrafficQA, which you download from the original datasets. Their pixels are not redistributed.

Evaluating the released predictions only needs the dataset (step 1). Running a model needs the videos as well (steps 2 and 3).

## 1. Download the dataset

The dataset is gated. The `hf` command comes with `huggingface_hub` (in `requirements.txt`). Log in on Hugging Face, accept the terms on the [dataset page](https://huggingface.co/datasets/ge25nab/CCTVBench), then download it:

```bash
hf auth login
hf download ge25nab/CCTVBench --repo-type dataset --local-dir path/to/CCTVBench_data
```

This downloads everything, including the generated video segments that are needed to rebuild the videos (step 3). For evaluation only, skip the segments:

```bash
hf download ge25nab/CCTVBench --repo-type dataset --exclude "generated_segments/*" --local-dir path/to/CCTVBench_data
```

With `huggingface_hub` 0.34 to 0.36, repeating `--include` or `--exclude` keeps only the last one; give several patterns after a single flag.

Layout:

```
CCTVBench_data/
├── data/
│   ├── questions.jsonl                  # 7,104 yes/no questions = 1,776 question pairs x 4
│   └── scenes.jsonl                     # 305 scenes: source clip and frame ranges
├── predictions/
│   └── <run>.jsonl                      # answers of each evaluated model run
├── annotations/
│   └── scenes_annotations.json          # per-scene annotation (view, events, instances, causes, relations)
└── generated_segments/
    └── <scene_id>.mp4                   # generated frames of the counterfactual video
```

`questions.jsonl`, one question per line:

```json
{"qa_id": "CCD_000001__causal__0__positive__pos", "scene_id": "CCD_000001", "category": "causal", "pair_id": 0, "video": "positive", "polarity": "q+", "question": "Was the collision caused by the black car's failure to yield?", "answer": "Yes"}
```

- `video`: `positive` (v+, the real accident clip) or `negative` (v−, the counterfactual clip).
- `polarity`: `q+` (the question that is true on v+) or `q-` (a mutually exclusive alternative, false on both videos).
- The four questions with the same `scene_id`, `category` and `pair_id` form one question pair (quadruple). The expected answers are Yes for (v+, q+) and No for the other three.
- `category`: `event`, `key_entity`, `spatial`, `spatial_temporal`, `causal` or `counterfactual`.

`predictions/<run>.jsonl` has one `{"qa_id": ..., "model_answer": ...}` per line. This is also the format that `python -m inference.inference` writes, see [3_EVAL.md](3_EVAL.md).

## 2. Download the source datasets

Download each dataset from its official page and accept its terms. Some datasets ask for a request form.

| Dataset | Official page | Scenes | `--source-root` | Expected file below the root (`source_file` in `scenes.jsonl`) |
| --- | --- | ---: | --- | --- |
| CCD | [Cogito2012/CarCrashDataset](https://github.com/Cogito2012/CarCrashDataset) | 148 | `CCD=path/to/CarCrash/videos` | `Crash-1500/000001.mp4` |
| DAD | [DAD project page](https://aliensunmin.github.io/project/dashcam/) | 76 | `DAD=path/to/DAD` | `videos/training/positive/<id>.mp4`, `videos/testing/positive/<id>.mp4` |
| DADA-2000 | [JWFangit/LOTVS-DADA](https://github.com/JWFangit/LOTVS-DADA) | 40 | `DADA-2000=path/to/DADA-2000` | `videos/images_<category>_<clip>.avi` (from the `videos` archive of the release) |
| SUTD-TrafficQA | [SUTD-TrafficQA](https://sutdcv.github.io/SUTD-TrafficQA/) | 41 | `SUTD-TrafficQA=path/to/SUTD-TrafficQA` | `compressed_videos/<video>.mp4` (`b_*.mp4`, `y_*.mp4`) |

Each file is first looked up at `<root>/<source_file>`. If the archive was extracted with extra directory levels, the file is searched for below the root; a file with the same name and another video extension (for example a converted `.mp4`) is accepted too. The lookup always keeps the parent folder and the file name, so a clip from another folder (for example CCD `Normal/`) is never taken.

## 3. Rebuild the video pairs

`ffmpeg` and `ffprobe` must be on the `PATH` ([1_INSTALL.md](1_INSTALL.md)).

```bash
python tools/prepare_videos.py \
    --scenes path/to/CCTVBench_data/data/scenes.jsonl \
    --segments path/to/CCTVBench_data/generated_segments \
    --source-root CCD=path/to/CarCrash/videos \
    --source-root DAD=path/to/DAD \
    --source-root DADA-2000=path/to/DADA-2000 \
    --source-root SUTD-TrafficQA=path/to/SUTD-TrafficQA \
    --out path/to/videos
```

Output: `path/to/videos/<scene_id>/positive.mp4` and `path/to/videos/<scene_id>/negative.mp4`. This is the default `--video-pattern` of the inference script.

Options: `--scene-ids ID [ID ...]` rebuilds only some scenes, `--jobs N` sets the number of scenes processed in parallel (default 4), `--overwrite` rewrites existing videos.

If you have only some of the source datasets, leave out the other `--source-root` options. The script rebuilds every scene it can, then lists the skipped scenes per dataset with the file it looked for, and exits with code 2. Scenes whose source file or generated segment cannot be found are listed the same way. The evaluation is not affected: it only reads prediction files.

### How the videos are rebuilt

For every scene, `scenes.jsonl` holds the frame ranges:

- v+ = source frames `[clip_start_frame, clip_end_frame)`.
- v− = the first `prefix_frames` frames of v+, then `withheld_frames` copies of the first frame of the generated segment, then all frames of `generated_segments/<scene_id>.mp4`.

Both videos are scaled to `out_size`, written at `out_fps` and encoded with libx264.

The released segments contain only generated frames. The first frames that Cosmos-Predict2 outputs are its conditioning frames, which reconstruct source pixels; in a few slow scenes the first generated frames are also still very close to the source. These frames (`withheld_frames`, 0 to 20 per scene) are not released and are replaced by copies of the first released frame. The rebuilt videos therefore match the evaluated videos in frame count, size and frame rate, with a mean PSNR above 35 dB per video, but they are not bit-identical to them.

## 4. License

- The dataset is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), with gated access.
- The source videos of CCD, DAD, DADA-2000 and SUTD-TrafficQA remain under the terms of their own datasets. Rebuilt videos contain their pixels; follow those terms when you use or share them.
- The generated frames were produced with Cosmos-Predict2. Built on NVIDIA Cosmos.

## 5. For maintainers

The released files were built with two tools whose inputs (the original QA file, the evaluated videos and the raw prediction files) are not public. Users do not need them.

```bash
# 1. questions.jsonl, scenes.jsonl (scene ids and source files) and predictions/<run>.jsonl
python tools/build_release_data.py --qa path/to/contrastive_QAs.json --cohort path/to/canonical_pairs.csv \
    --pred-dir path/to/eval_output --out path/to/CCTVBench_data

# 2. generated_segments/ and the per-scene frame ranges, cut from the evaluated videos
python tools/extract_generated_segments.py --scenes path/to/CCTVBench_data/data/scenes.jsonl \
    --video-full path/to/video_full --cosmos-dir path/to/cosmos_output \
    --metadata path/to/complete_processing_metadata.json \
    --out-segments path/to/CCTVBench_data/generated_segments --fields-out path/to/video_fields.json

# 3. add the frame ranges to scenes.jsonl
python tools/build_release_data.py --qa path/to/contrastive_QAs.json --cohort path/to/canonical_pairs.csv \
    --pred-dir path/to/eval_output --out path/to/CCTVBench_data --video-fields path/to/video_fields.json
```
