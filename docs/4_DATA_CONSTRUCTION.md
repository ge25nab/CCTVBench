# Data Construction

The code in [data_construction/](../data_construction/) was used to build the benchmark from the source datasets. You do not need it to use CCTVBench: the questions, the scene table and the annotations are in the dataset. The full description of every step is in [data_construction/README.md](../data_construction/README.md).

## Pipeline

1. **Sampling** (`data_construction/scripts/`): pick a diverse set of accident clips per source dataset (CCD, DAD, DADA-2000, SUTD-TrafficQA) by clustering ViT features.
2. **Detection and tracking** (`data_construction/detection/`): RT-DETR with a tracker, one detection JSON per video.
3. **Annotation** (`data_construction/annotations/traffic_annotation_app.py`): a Gradio app to mark events, objects, causes and relations. The result is `annotations/scenes_annotations.json` in the dataset.
4. **Caption generation** (`data_construction/annotations/caption_generation.py`): an OpenAI model writes positive/negative caption pairs and the matching yes/no questions.
5. **QA generation** (`data_construction/pipeline/gen_qa_from_ann.py`): rule-based contrastive questions from the annotations, without API calls.
6. **Contrastive validation** (`data_construction/annotations/contrastive_validator.py`): an OpenAI model checks the generated question pairs.

The counterfactual videos (v−) are made in a separate step, see [5_COUNTERFACTUAL_GENERATION.md](5_COUNTERFACTUAL_GENERATION.md).

## Generate questions from the released annotations

```bash
pip install -r data_construction/requirements.txt
python -m data_construction.pipeline.gen_qa_from_ann \
    --annotations path/to/CCTVBench_data/annotations/scenes_annotations.json \
    --out path/to/qa.jsonl
```

`--annotations` also accepts a directory of per-video annotation files. Other options: `--max_instances_per_event` (default 2), `--video_dir` and `--base_videos_dir`.

Steps that call OpenAI read the key from the `OPENAI_API_KEY` environment variable only. Detector weights are downloaded by ultralytics on first use.
