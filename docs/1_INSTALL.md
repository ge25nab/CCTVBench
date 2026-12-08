# Environment Installation

Run every command from the repository root.

## 1. Evaluation (CPU only)

Scoring prediction files needs Python 3.9 or newer and runs on CPU.

```bash
git clone https://github.com/ge25nab/CCTVBench.git
cd CCTVBench
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Video preparation

`tools/prepare_videos.py` rebuilds the video pairs from the source datasets. It uses only the Python standard library, but needs `ffmpeg` and `ffprobe` with `libx264` on the `PATH`. It was tested with ffmpeg 4.2; it also handles the changed frame-rate option of ffmpeg 5.1 and newer.

```bash
ffmpeg -version
ffprobe -version
```

## 3. Inference

The open-source models need a GPU and one environment per model family. [envs/README.md](../envs/README.md) lists the environments, the checkpoint download commands and the extra packages; the commented lines of [requirements.txt](../requirements.txt) name the packages per model. Install the `torch` build that matches your CUDA version and the `transformers` version that the model's own instructions ask for.

PLLaVA is not vendored, because its upstream repository has no license file. Clone it at commit `6f49fd2` into `inference/models/pllava/` (git-ignored) and apply our patch:

```bash
git clone https://github.com/magic-research/PLLaVA.git inference/models/pllava
git -C inference/models/pllava checkout 6f49fd2
git -C inference/models/pllava apply ../pllava.patch
```

The patch (`inference/models/pllava.patch`) changes the imports so that the code loads as the `pllava` package, and contains the changes we used for the reported results: the model is loaded with `load_in_8bit=False` instead of `torch_dtype=torch.bfloat16`, the image features are cast to the dtype of the text embeddings, and the end-of-answer separator is removed only as a suffix (upstream uses `rstrip`, which strips any of its characters). Unpatched upstream code does not import here, and its loading and answer handling differ from the runs we report.

The API models (GPT-5, Gemini) need no GPU. The Gemini code uses the legacy SDK `google-generativeai`:

```bash
pip install openai google-generativeai decord pillow
```

`python -m inference.inference --help` works without any model package installed, so you can check the command line first:

```bash
python -m inference.inference --help
```

## 4. Data construction and counterfactual generation (optional)

These steps are only needed to rebuild the benchmark from scratch.

```bash
pip install -r data_construction/requirements.txt
```

Counterfactual generation runs inside a Cosmos-Predict2 checkout with its own environment, see [5_COUNTERFACTUAL_GENERATION.md](5_COUNTERFACTUAL_GENERATION.md).
