# Inference environments

The open-source models were run in separate conda environments, one per model
family. The environment names below are the ones used for the reported
predictions; create each with the packages its model needs (torch and
transformers versions follow the model's own instructions).

```
conda activate qwen3-vl      # Qwen3-VL-2B, Qwen3-VL-8B (and the VCD / TCD / C-TCD variants)
conda activate video_chatgpt # VideoChatGPT
conda activate pllava        # PLLaVA-7B, PLLaVA-13B
conda activate phi           # Phi-4-multimodal (14B)
conda activate videollama3   # VideoLLaMA3-7B, VideoLLaMA3-2B
conda activate internvl      # InternVL3.5-2B, InternVL3.5-8B
```

The API models (gemini-2.5-flash, gemini-2.5-flash-lite, gpt-5-mini, gpt-5-nano)
need no GPU environment; install `openai` and `google-generativeai`, plus
`decord` and `pillow` for frame extraction, and set the keys in the environment
(see `scripts/run_api.sh`).

## Checkpoints

Pass `--ckpt-dir path/to/checkpoints` (or set `CCTVBENCH_CKPT_DIR`). The
expected layout below it is:

```
Qwen/Qwen3-VL-2B-Instruct            Qwen/Qwen3-VL-8B-Instruct
OpenGVLab/InternVL3_5-2B-HF          OpenGVLab/InternVL3_5-8B-HF
DAMO-NLP-SG/VideoLLaMA3-2B           DAMO-NLP-SG/VideoLLaMA3-7B
PLLaVA/pllava-7b                     PLLaVA/pllava-13b
Video-ChatGPT-7B
microsoft/phi-4-multimodal-instruct
```

`Video-ChatGPT-7B/` holds `LLaVA-7B-Lightening-v1-1/` and `video_chatgpt-7B.bin`.
Its CLIP vision tower is read from `./checkpoints/Video-ChatGPT-7B/clip-vit-large-patch14`
(relative to the directory you run from, not to `--ckpt-dir`) when that folder
exists, and is otherwise downloaded as `openai/clip-vit-large-patch14`.

## Third-party code

* `inference/models/video_chatgpt/` is the Video-ChatGPT code
  (https://github.com/mbzuai-oryx/Video-ChatGPT), vendored under its upstream
  license CC-BY-4.0 (`inference/models/video_chatgpt/LICENSE`). Modified:
  `eval/model_utils.py` (local CLIP vision-tower path, see above) and a comment
  in `demo/gradio_patch.py`.
* `inference/models/vcd_noise.py`, `vcd_generation.py` and `cd_utils.py` are
  derived in part from VCD (https://github.com/DAMO-NLP-SG/VCD, Apache-2.0);
  those files are under Apache-2.0, see `inference/models/LICENSE.VCD`.
* PLLaVA: clone https://github.com/magic-research/PLLaVA at commit `6f49fd2`
  into `inference/models/pllava/` and apply `inference/models/pllava.patch`
  (see `docs/1_INSTALL.md`). The upstream repository ships no license file, so
  the code is not redistributed here; the patch holds only our changes and a
  few lines of context. Unpatched upstream code differs from the code used for
  the reported results. `inference/models/pllava/` is git-ignored.
