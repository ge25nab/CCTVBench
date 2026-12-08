# Inference environments

The open-source models were run in separate conda environments, one per model
family. The environment names below are the ones used for the reported
predictions; create each with the packages its model needs.

```
conda activate qwen3-vl      # Qwen3-VL-2B, Qwen3-VL-8B (and the VCD / TCD / C-TCD variants)
conda activate video_chatgpt # VideoChatGPT
conda activate pllava        # PLLaVA-7B, PLLaVA-13B
conda activate phi           # Phi-4-multimodal (14B)
conda activate videollama3   # VideoLLaMA3-7B, VideoLLaMA3-2B
conda activate internvl      # InternVL3.5-2B, InternVL3.5-8B
```

Library versions (torch, transformers, qwen-vl-utils, decord, flash-attn) were
not recorded for these environments; we used the versions the model card asked
for at the time (2025).

The API models (gemini-2.5-flash, gemini-2.5-flash-lite, gpt-5-mini, gpt-5-nano)
need no GPU environment; install `openai` and `google-generativeai`, plus
`decord` and `pillow` for frame extraction, and set the keys in the environment
(see `scripts/run_api.sh`). The Gemini code uses the legacy SDK
`google-generativeai` (`import google.generativeai`), not its successor
`google-genai`. The SDK versions were not recorded.

## Checkpoints

Pass `--ckpt-dir path/to/checkpoints` (or set `CCTVBENCH_CKPT_DIR`). Each model
is read from a fixed directory below it (see `load_model` in
`inference/inference.py`). For PLLaVA and Phi-4-multimodal the directory name
differs from the Hugging Face repository id:

| Model | Hugging Face repository | Directory below `--ckpt-dir` |
| --- | --- | --- |
| Qwen3-VL-2B (all variants) | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | `Qwen/Qwen3-VL-2B-Instruct` |
| Qwen3-VL-8B (all variants) | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `Qwen/Qwen3-VL-8B-Instruct` |
| InternVL3.5-2B | [OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF) | `OpenGVLab/InternVL3_5-2B-HF` |
| InternVL3.5-8B | [OpenGVLab/InternVL3_5-8B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF) | `OpenGVLab/InternVL3_5-8B-HF` |
| VideoLLaMA3-2B | [DAMO-NLP-SG/VideoLLaMA3-2B](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-2B) | `DAMO-NLP-SG/VideoLLaMA3-2B` |
| VideoLLaMA3-7B | [DAMO-NLP-SG/VideoLLaMA3-7B](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-7B) | `DAMO-NLP-SG/VideoLLaMA3-7B` |
| PLLaVA-7B | [ermu2001/pllava-7b](https://huggingface.co/ermu2001/pllava-7b) | `PLLaVA/pllava-7b` |
| PLLaVA-13B | [ermu2001/pllava-13b](https://huggingface.co/ermu2001/pllava-13b) | `PLLaVA/pllava-13b` |
| phi-4-multimodal-14B | [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | `microsoft/phi-4-multimodal-instruct` |
| VideoChatGPT | see below | `Video-ChatGPT-7B` |

```bash
CKPT=path/to/checkpoints
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir $CKPT/Qwen/Qwen3-VL-2B-Instruct
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir $CKPT/Qwen/Qwen3-VL-8B-Instruct
hf download OpenGVLab/InternVL3_5-2B-HF --local-dir $CKPT/OpenGVLab/InternVL3_5-2B-HF
hf download OpenGVLab/InternVL3_5-8B-HF --local-dir $CKPT/OpenGVLab/InternVL3_5-8B-HF
hf download DAMO-NLP-SG/VideoLLaMA3-2B --local-dir $CKPT/DAMO-NLP-SG/VideoLLaMA3-2B
hf download DAMO-NLP-SG/VideoLLaMA3-7B --local-dir $CKPT/DAMO-NLP-SG/VideoLLaMA3-7B
hf download ermu2001/pllava-7b --local-dir $CKPT/PLLaVA/pllava-7b
hf download ermu2001/pllava-13b --local-dir $CKPT/PLLaVA/pllava-13b
hf download microsoft/Phi-4-multimodal-instruct --local-dir $CKPT/microsoft/phi-4-multimodal-instruct
hf download MBZUAI/Video-ChatGPT-7B video_chatgpt-7B.bin --local-dir $CKPT/Video-ChatGPT-7B
hf download mmaaz60/LLaVA-7B-Lightening-v1-1 --local-dir $CKPT/Video-ChatGPT-7B/LLaVA-7B-Lightening-v1-1
```

The revisions used for the reported runs were not recorded; these commands
fetch the current revision.

`Video-ChatGPT-7B/` holds `LLaVA-7B-Lightening-v1-1/` and `video_chatgpt-7B.bin`,
as described in the upstream
[offline demo instructions](https://github.com/mbzuai-oryx/Video-ChatGPT/blob/main/docs/offline_demo.md):
`video_chatgpt-7B.bin` is the Video-ChatGPT projection from
[MBZUAI/Video-ChatGPT-7B](https://huggingface.co/MBZUAI/Video-ChatGPT-7B), and
`LLaVA-7B-Lightening-v1-1/` holds the LLaVA-Lightning-7B-v1-1 weights. Upstream
builds them by applying the delta
[liuhaotian/LLaVA-Lightning-7B-delta-v1-1](https://huggingface.co/liuhaotian/LLaVA-Lightning-7B-delta-v1-1)
to the original LLaMA-7B weights, or offers them ready-made as
[mmaaz60/LLaVA-7B-Lightening-v1-1](https://huggingface.co/mmaaz60/LLaVA-7B-Lightening-v1-1)
(used in the command above).
The CLIP vision tower of Video-ChatGPT is read from `./checkpoints/Video-ChatGPT-7B/clip-vit-large-patch14`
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
