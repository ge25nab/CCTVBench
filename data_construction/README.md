# Data construction pipeline

Code used to build CCTVBench from the source datasets. The released benchmark
does not need it: the questions are in the Hugging Face dataset. It is provided
for transparency and reuse. Run everything from the repository root so that the
`data_construction` package is importable.

## Pipeline order

1. **Sampling** (`scripts/`): `sampling_carcrash.py`, `sampling_dad.py`,
   `sampling_dada2000.py` and `sampling_trafficqa.py` cluster ViT features of the
   candidate videos of one source dataset and keep a diverse subset. Each takes
   `--summary` (video summary JSON) and `--output`; the four scripts are chained
   (the output of one is the `--summary` of the next). The summary JSON is a list
   of entries, or an object with an `items` list. An entry is selected by its
   `source_dataset` (or a `source_datasets` list) with the values
   `07_1_CarCrashDataset`, `03_7_DAD_Dataset`, `07_3_DADA-2000` and
   `02_3_TrafficQA`, and the video file is read from `absolute_path`, `path` or
   `source` (the first that is set). Other entries are written out unchanged.
   `select_accident_videos.py`
   picks the accident clips of SUTD-TrafficQA from its annotation file.
   `tools/convert_videos_to_mp4.py` normalizes clips to mp4.
2. **Detection and tracking** (`detection/`): `yolo_detection_tracking.py`
   runs RT-DETR with a tracker and writes per-video detection JSON;
   `process_videos.py` and `batch_video_processor.py` run it over a directory.
3. **Annotation app** (`annotations/traffic_annotation_app.py`): a Gradio app
   to mark events, objects (track ids, class, colour, motion), causes and
   relations. `annotation_browser.py` browses existing annotations.
   The released result is `annotations/scenes_annotations.json` in the dataset.
4. **Caption generation** (`annotations/caption_generation.py`): builds the
   prompt from an annotation, asks an OpenAI model for positive/negative
   caption pairs and then for the matching yes/no questions.
5. **QA generation** (`pipeline/gen_qa_from_ann.py`): rule-based contrastive
   questions from annotations (no API call):

   ```bash
   python -m data_construction.pipeline.gen_qa_from_ann \
       --annotations path/to/scenes_annotations.json --out path/to/qa.jsonl
   ```

   `--annotations` accepts the released scene-keyed JSON or a directory of
   per-video annotation files. Object class, colour and motion are lists in the
   annotations, and the generator writes them into the question text as they
   are (for example `['truck']`); this is the original behaviour. In the
   released JSON, `video.video_path` is `<scene_id>/positive.mp4`, the layout
   `<video-root>/<scene_id>/<video>.mp4`.
6. **Contrastive validation** (`annotations/contrastive_validator.py`) checks
   generated question pairs with an OpenAI model; `qa_viewer.py` shows them
   next to the video pair.

Steps that call OpenAI read the key from the `OPENAI_API_KEY` environment
variable only; there is no command-line option for it.

## Detector weights

Weights are not distributed here; ultralytics downloads them automatically on
first use. Defaults: the detection/tracking scripts (`yolo_detection_tracking.py`,
`process_videos.py`) use `rtdetr-l.pt` (RT-DETR-L); the annotation app uses
`yolo11x.pt` when it runs detection itself (`--detector-weights`). Any other
ultralytics detector can be passed with `-m` / `--model` / `--detector-weights`.

## Requirements

```bash
pip install -r data_construction/requirements.txt
```
