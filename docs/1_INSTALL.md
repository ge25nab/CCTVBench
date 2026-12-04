# Environment Installation

Run every command from the repository root.

## 1. Evaluation (CPU only)

Scoring prediction files and drawing the tables and figures needs Python 3.9 or newer and a few CPU packages.

```bash
git clone https://github.com/ge25nab/CCTVBench.git
cd CCTVBench
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check the installation with the test suite. Tests that need the dataset are skipped when it is not found; point `CCTVBENCH_HF_DIR` to the downloaded dataset to run them (see [2_DATA_PREP.md](2_DATA_PREP.md)).

```bash
CCTVBENCH_HF_DIR=path/to/CCTVBench_data python -m pytest
```

## 2. Video preparation

`tools/prepare_videos.py` rebuilds the video pairs from the source datasets. It uses only the Python standard library, but needs `ffmpeg` and `ffprobe` with `libx264` on the `PATH`.

```bash
ffmpeg -version
ffprobe -version
```

## 3. Inference

The open-source models need a GPU and one environment per model family. [envs/README.md](../envs/README.md) lists the environments, the checkpoint layout and the extra packages; the commented lines of [requirements.txt](../requirements.txt) name the packages per model. Install the `torch` build that matches your CUDA version and the `transformers` version that the model's own instructions ask for.

PLLaVA is not vendored, because its upstream repository has no license file. Copy its code into `inference/models/pllava/` (git-ignored):

```bash
git clone https://github.com/magic-research/PLLaVA.git path/to/PLLaVA
mkdir -p inference/models/pllava
cp -r path/to/PLLaVA/models path/to/PLLaVA/tasks path/to/PLLaVA/utils inference/models/pllava/
```

The API models (GPT-5, Gemini) need no GPU:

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
