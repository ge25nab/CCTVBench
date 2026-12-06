# Inference & Evaluation

Run every command from the repository root. `path/to/CCTVBench_data` is the downloaded dataset and `path/to/videos` the rebuilt video pairs ([2_DATA_PREP.md](2_DATA_PREP.md)).

## 1. Evaluate the released predictions

The dataset contains the predictions of every evaluated model in `predictions/<run>.jsonl`. Scoring them runs on CPU in a few seconds:

```bash
bash scripts/run_eval.sh path/to/CCTVBench_data --out path/to/eval_out
```

Without `--out` the results go to `eval_out/` below the current directory (git-ignored). The script calls the evaluator, which you can also run directly:

```bash
python -m evaluation.unified_evaluation \
    --questions path/to/CCTVBench_data/data/questions.jsonl \
    --pred-dir path/to/CCTVBench_data/predictions \
    --out path/to/eval_out
```

Options:

- `--runs RUN [RUN ...]`: evaluate only these runs (file stems in `--pred-dir`). Default: every `.jsonl` file.
- `--per-category`: add a per-category breakdown to the report.
- `--all-pairs`: score every answered question instead of only the complete question pairs.

Run names are the file stems in `predictions/`. The tables use display names:

| Run name | Display name |
| --- | --- |
| `InternVL3.5-2B`, `InternVL3.5-8B`, `PLLaVA-7B`, `PLLaVA-13B`, `Qwen3-VL-2B`, `Qwen3-VL-8B`, `VideoLLaMA3-2B`, `VideoLLaMA3-7B` | same as the run name |
| `VideoChatGPT` | VideoChatGPT-7B |
| `phi-4-multimodal-14B` | Phi-4-Multi-14B |
| `gemini-2.5-flash-lite` | Gemini-2.5-flash-lite |
| `gemini-2.5-flash` | Gemini-2.5-flash |
| `gpt-5-nano` | GPT-5-nano |
| `gpt-5-mini` | GPT-5-mini |

The evaluator prints one line per run (Pairs, Invalid, BaAcc, MCCS, QuadAcc, VS, QS, GVRS, SVE) and writes `metrics.csv`, `metrics.json`, `failure_composition.csv` and `unified_eval_report.md` to `--out`. `metrics.csv` uses the paper's metrics. The report keeps the older names of the evaluator: Balanced Accuracy = BaAcc, Score_cls = MCCS (as a fraction), Flip Acc (q⁺) = Contr@q+, 1-vs-1 OK (v⁺) = Contr@v+, All-No (v⁻) = Reject@v-, Quad Acc = QuadAcc, and VS, QS and SVE as fractions. Reject@q-, VideoCons, QuestionCons and GVRS are only in `metrics.csv` and `metrics.json`; Hall@q⁺, Hall@q⁻, Omiss@q⁺ and ME-Viol are per-answer error rates that the paper does not report.

How a prediction file is scored:

- A question pair counts only when all four of its predictions are present. Missing pairs are reported on stderr with their number, so a file with missing or extra questions does not silently change the scores. Predictions with a `qa_id` that is not in `questions.jsonl` are ignored and reported.
- Each answer is mapped to Yes or No. Answers that contain neither word (for example an empty string) are invalid; their number is in the Invalid column. An invalid answer is not scored, so the question pair that contains it drops out of QuadAcc, and the incomplete video or question pair drops out of the consistency metrics. The evaluator prints a warning with these numbers on stderr. The released predictions contain no invalid answers.
- `python -m inference.inference` never writes an invalid answer for the open-source models: their output is mapped to Yes or No when it is saved, and an output that contains neither word is saved as No. Only the API models and your own prediction files can contain invalid answers.
- The printed values are point estimates. The main table in the [README](../README.md) holds the published means over 2,000 scene-level bootstrap resamples. On the released predictions they differ from the point estimates by at most 0.30 points for BaAcc, MCCS and QuadAcc, and by at most 0.61 points for the six consistency columns (Contr@q+ to QuestionCons). The sensitivity and contrastive decoding tables are point estimates and match exactly.

## 2. Rebuild the tables and figures

```bash
python -m evaluation.make_tables \
    --questions path/to/CCTVBench_data/data/questions.jsonl \
    --pred-dir path/to/CCTVBench_data/predictions --out results

python -m evaluation.make_figures \
    --questions path/to/CCTVBench_data/data/questions.jsonl \
    --pred-dir path/to/CCTVBench_data/predictions --out assets --results results
```

`make_tables` writes `main_table`, `sensitivity`, `contrastive_decoding` (CSV and Markdown) and `failure_composition.csv`. The main table holds the published bootstrap means and is copied, not recomputed. `make_figures` draws `failure_composition.png`, the per-category radar charts (`radar_{mccs,question_cons,quadacc}_{small,medium,proprietary}.png`) and the α sweep `alpha_sweep_qwen3vl2b.png`, and writes `results/alpha_sweep.csv`.

## 3. Run a model

The inference script reads `questions.jsonl`, finds the videos at `<video-root>/<scene_id>/<video>.mp4` (option `--video-pattern`) and writes one `{"qa_id": ..., "model_answer": ...}` per line. An existing output file is resumed: questions that already have an answer are skipped. Pass the output to the evaluator as `<pred-dir>/<run>.jsonl`.

### Open-source models

Set up the environment of the model family and the checkpoints first ([1_INSTALL.md](1_INSTALL.md), [envs/README.md](../envs/README.md)).

```bash
bash scripts/run_inference.sh Qwen3-VL-2B \
    path/to/CCTVBench_data/data/questions.jsonl path/to/videos path/to/predictions/Qwen3-VL-2B.jsonl \
    --ckpt-dir path/to/checkpoints
```

With `CCTVBENCH_USE_CONDA=1` the script runs inside the conda environment of the model family (names in [envs/README.md](../envs/README.md)); otherwise it uses the current environment. The checkpoint directory can also be set with `CCTVBENCH_CKPT_DIR`. The same run without the wrapper:

```bash
python -m inference.inference --model Qwen3-VL-2B \
    --questions path/to/CCTVBench_data/data/questions.jsonl --video-root path/to/videos \
    --out path/to/predictions/Qwen3-VL-2B.jsonl --ckpt-dir path/to/checkpoints
```

Models: `InternVL3.5-2B`, `InternVL3.5-8B`, `PLLaVA-7B`, `PLLaVA-13B`, `Qwen3-VL-2B`, `Qwen3-VL-8B`, `VideoLLaMA3-2B`, `VideoLLaMA3-7B`, `VideoChatGPT`, `phi-4-multimodal-14B`.

The open-source models get the instruction `You are given a traffic video and a question. Answer based only on the video with exactly one word: Yes, No.` followed by the question.

### Contrastive decoding

The decoding method is part of the model name:

| Run name | Method | Contrast input | Default α |
| --- | --- | --- | ---: |
| `Qwen3-VL-2B-VCD`, `Qwen3-VL-8B-VCD` | VCD | the same video with diffusion noise | 1.0 |
| `Qwen3-VL-2B-TCD`, `Qwen3-VL-8B-TCD` | TCD | the same video, temporally downsampled | 0.5 |
| `Qwen3-VL-2B-CTCD`, `Qwen3-VL-8B-CTCD` | C-TCD | the other video of the same scene (v+ for v−, v− for v+) | 0.5 |

A suffix `-cd_alpha_X` sets the contrast strength α, for example `Qwen3-VL-2B-CTCD-cd_alpha_0.75`. The suffix works for the 2B model only. For 8B it is accepted but ignored; set α with `--cd_alpha` for TCD and C-TCD, and with the environment variable `VCD_ALPHA` for VCD. Without a suffix, the same applies to 2B. The released α sweep uses α ∈ {0.25, 0.5, 0.75, 1.0, 1.25} on 2B. C-TCD needs both videos of every scene in `--video-root`.

```bash
bash scripts/run_inference.sh Qwen3-VL-2B-CTCD-cd_alpha_0.5 \
    path/to/CCTVBench_data/data/questions.jsonl path/to/videos \
    path/to/predictions/Qwen3-VL-2B-CTCD-cd_alpha_0.5.jsonl --ckpt-dir path/to/checkpoints
```

### API models

`gpt-5-nano`, `gpt-5-mini`, `gemini-2.5-flash` and `gemini-2.5-flash-lite` run through the OpenAI and Gemini APIs. The keys are read from the environment only: `OPENAI_API_KEY` for `gpt-5-*`, `GEMINI_API_KEY` for `gemini-*`. All questions of a video are sent in one request (prompt in `inference/api_models.py`), and the answers are parsed line by line.

```bash
read -rs OPENAI_API_KEY && export OPENAI_API_KEY   # paste the key; it is not echoed or stored
bash scripts/run_api.sh gpt-5-mini \
    path/to/CCTVBench_data/data/questions.jsonl path/to/videos path/to/predictions/gpt-5-mini.jsonl
```

The script uses the settings of the reported runs: frames sampled at 2 fps, at most 20 frames, longest side 448 pixels; response limit 9216 tokens (GPT-5) / 4096 (Gemini); temperature 0.0 for Gemini. GPT-5 runs at the API's default temperature and reasoning settings (it does not accept temperature 0). `--thinking_budget` is accepted but not sent to either API (kept from the original scripts). Extra arguments are passed on to `python -m inference.inference`. `DRY_RUN=1` prints the command instead of running it.

## 4. Metrics

All metrics are in percent. Except for BaAcc and MCCS, they are shares of question pairs.

| Metric | Definition |
| --- | --- |
| Contr@q+ | For q+: Yes on v+ and No on v−. |
| Reject@q- | For q−: No on both v+ and v−. |
| VideoCons | Mean of Contr@q+ and Reject@q-. |
| Contr@v+ | On v+: Yes to q+ and No to q−. |
| Reject@v- | On v−: No to both q+ and q−. |
| QuestionCons | Mean of Contr@v+ and Reject@v-. |
| BaAcc | Balanced accuracy over all questions. |
| MCCS | ((MCC + 1) / 2)², with MCC the Matthews correlation coefficient over all questions. |
| QuadAcc | All four answers of the question pair are correct. |
| VS | Video sensitivity: the answer to q+ differs between v+ and v−. |
| QS | Question sensitivity: on v+, the answer differs between q+ and q−. |
| GVRS | Harmonic mean of VS and QS. |
| SVE | Selective video effect: the answer to q+ differs between v+ and v−, and the answer to q− does not. |

The failure modes of a question pair (positive omission, positive swap, negative hallucination, mutual-exclusivity violation) are defined in the [README](../README.md#failure-composition).
