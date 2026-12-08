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

Download each dataset from its official page and accept its terms.

| Dataset | Official page | Scenes | `--source-root` | Expected file below the root (`source_file` in `scenes.jsonl`) |
| --- | --- | ---: | --- | --- |
| CCD | [Cogito2012/CarCrashDataset](https://github.com/Cogito2012/CarCrashDataset) | 148 | `CCD=path/to/CarCrash/videos` | `Crash-1500/000001.mp4` |
| DAD | [DAD project page](https://aliensunmin.github.io/project/dashcam/) | 76 | `DAD=path/to/DAD` | `videos/training/positive/<id>.mp4`, `videos/testing/positive/<id>.mp4` |
| DADA-2000 | [JWFangit/LOTVS-DADA](https://github.com/JWFangit/LOTVS-DADA) | 40 | `DADA-2000=path/to/DADA-2000` | `videos/images_<category>_<clip>.avi` (from the `videos` archive of the release) |
| SUTD-TrafficQA | [SUTD-TrafficQA](https://sutdcv.github.io/SUTD-TrafficQA/) | 41 | `SUTD-TrafficQA=path/to/SUTD-TrafficQA` | `compressed_videos/<video>.mp4` (`b_*.mp4`, `y_*.mp4`) |

Only the accident videos are used, so you need only part of each release:

| Dataset | What to download | Access | Download size |
| --- | --- | --- | ---: |
| CCD | `videos/Crash-1500/` (the 1,500 accident clips; `Normal/` is not needed) from the Google Drive folder linked on the page | direct download | 0.8 GB |
| DAD | `videos/` with `training/` and `testing/`; only `*/positive/` is used | request form with a signed agreement (the "Download" link on the page) | 2.7 GB (1.0 GB for `*/positive/`) |
| DADA-2000 | the `videos` archive (`videos.zip`) from the Google Drive or Baidu link in the README | direct download | 6.1 GB zipped, 6.6 GB extracted |
| SUTD-TrafficQA | `raw_videos.zip`, which contains `compressed_videos/` | request form and terms and conditions on the page | 12.8 GB |

The 305 clips that CCTVBench uses take 0.47 GB in total.

Each file is first looked up at `<root>/<source_file>`. If the archive was extracted with extra directory levels, the file is searched for below the root; a file with the same name and another video extension (for example a converted `.mp4`) is accepted too. The lookup always keeps the parent folder and the file name, so a clip from another folder (for example CCD `Normal/`) is never taken.

## 3. Rebuild the video pairs

`ffmpeg` and `ffprobe` must be on the `PATH` ([1_INSTALL.md](1_INSTALL.md)); the script was tested with ffmpeg 4.2.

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

The script prints one line per finished scene (`[n/total] <scene_id> written|present|failed`) and a summary at the end. A full rebuild takes about 2 CPU-hours (about 8 minutes on 16 cores with the default `--jobs 4`, since each ffmpeg process uses several threads) and writes about 1.3 GB.

If you have only some of the source datasets, leave out the other `--source-root` options. The script rebuilds every scene it can, then lists the skipped scenes per dataset with the file it looked for, and exits with code 2. Scenes whose source file or generated segment cannot be found are listed the same way. The evaluation is not affected: it only reads prediction files.

### How the videos are rebuilt

For every scene, `scenes.jsonl` holds the frame ranges:

- v+ = source frames `[clip_start_frame, clip_end_frame)`.
- v− = the first `prefix_frames` frames of v+, then `withheld_frames` copies of the first frame of the generated segment, then all frames of `generated_segments/<scene_id>.mp4`.

Both videos are scaled to `out_size`, written at `out_fps` and encoded with libx264.

The released segments contain only generated frames. The first frames that Cosmos-Predict2 outputs are its conditioning frames, which reconstruct source pixels; in a few slow scenes the first generated frames are also still very close to the source. These frames (`withheld_frames`, 0 to 20 per scene) are not released and are replaced by copies of the first released frame.

How close the rebuilt videos are to the evaluated ones:

- They match in frame count, size and frame rate.
- Both videos are re-encoded, so neither is bit-identical. The mean luma PSNR per video against the evaluated video is at least 38.5 dB for v+ and at least 40.7 dB for v−.
- In v−, the withheld frames are not reproduced. Frame by frame they can differ strongly from the evaluated video (luma PSNR down to about 8 dB); 182 of the 305 v− videos have at least one such frame below 30 dB.
- The DAD source videos are full-range (`yuvj420p`), as are the evaluated DAD videos. The rebuilt videos are written as limited-range `yuv420p`; their frames decode to the same image within about 41 dB.

A model run on the rebuilt videos can therefore give slightly different answers from the released predictions.

## 4. License

- The dataset is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), with gated access.
- The source videos of CCD, DAD, DADA-2000 and SUTD-TrafficQA remain under the terms of their own datasets. Rebuilt videos contain their pixels; follow those terms when you use or share them.
- The generated frames were produced with Cosmos-Predict2. Built on NVIDIA Cosmos.
