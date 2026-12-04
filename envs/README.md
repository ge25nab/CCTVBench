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

## Third-party code

* `inference/models/video_chatgpt/` is the Video-ChatGPT code
  (https://github.com/mbzuai-oryx/Video-ChatGPT), vendored under its upstream
  license CC-BY-4.0 (`inference/models/video_chatgpt/LICENSE`).
* `inference/models/vcd_noise.py`, `vcd_generation.py` and `cd_utils.py` are
  derived in part from VCD (https://github.com/DAMO-NLP-SG/VCD, Apache-2.0);
  those files are under Apache-2.0, see `inference/models/LICENSE.VCD`.
* PLLaVA: clone https://github.com/magic-research/PLLaVA and copy its
  `models/`, `tasks/` and `utils/` directories into `inference/models/pllava/`
  (the upstream repository ships no license file, so the code is not
  redistributed here). `inference/models/pllava/` is git-ignored.
