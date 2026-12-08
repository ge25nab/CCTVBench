#!/usr/bin/env bash
# Run one open-source model on the CCTVBench questions.
# Usage: bash scripts/run_inference.sh MODEL path/to/questions.jsonl path/to/videos path/to/out.jsonl [extra args]
# Example: bash scripts/run_inference.sh Qwen3-VL-2B-CTCD-cd_alpha_0.5 q.jsonl videos out.jsonl --ckpt-dir path/to/checkpoints
# MODEL is one of: InternVL3.5-2B InternVL3.5-8B PLLaVA-7B PLLaVA-13B Qwen3-VL-{2B,8B}[-VCD|-TCD|-CTCD] Qwen3-VL-2B-{VCD,TCD,CTCD}-cd_alpha_X
#                  VideoLLaMA3-2B VideoLLaMA3-7B VideoChatGPT phi-4-multimodal-14B
# Set CCTVBENCH_USE_CONDA=1 to run inside the conda environment of the model family (see envs/README.md).
# Set PYTHON to choose the interpreter outside conda (default: python3).
# Relative paths (the three paths and --ckpt-dir) are resolved from the current directory.
set -euo pipefail
if [ $# -lt 4 ]; then
    sed -n 2,9p "$0" >&2
    exit 2
fi
abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }
MODEL="$1"; QUESTIONS="$(abspath "$2")"; VIDEO_ROOT="$(abspath "$3")"; OUT="$(abspath "$4")"
shift 4
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --ckpt-dir) EXTRA+=("$1"); shift; [ $# -gt 0 ] && { EXTRA+=("$(abspath "$1")"); shift; } ;;
        --ckpt-dir=*) EXTRA+=("--ckpt-dir=$(abspath "${1#--ckpt-dir=}")"); shift ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
REPO="$(cd "$(dirname "$0")/.." && pwd)"

choose_env_for_model() {
    # Strip the cd_alpha suffix of ablation runs (e.g. Qwen3-VL-2B-VCD-cd_alpha_0.25 -> Qwen3-VL-2B-VCD)
    local base_model
    base_model=$(echo "$1" | sed 's/-cd_alpha_[0-9.]*$//')
    case "$base_model" in
        Qwen3-VL-2B|Qwen3-VL-2B-VCD|Qwen3-VL-2B-TCD|Qwen3-VL-2B-CTCD|Qwen3-VL-8B|Qwen3-VL-8B-VCD|Qwen3-VL-8B-TCD|Qwen3-VL-8B-CTCD)
            echo "qwen3-vl" ;;
        VideoChatGPT) echo "video_chatgpt" ;;
        PLLaVA-7B|PLLaVA-13B) echo "pllava" ;;
        VideoLLaMA3-7B|VideoLLaMA3-2B) echo "videollama3" ;;
        InternVL3.5-2B|InternVL3.5-8B) echo "internvl" ;;
        phi-4-multimodal-14B) echo "phi" ;;
        *) echo "" ;;
    esac
}

cd "$REPO"
ARGS=(--model "$MODEL" --questions "$QUESTIONS" --video-root "$VIDEO_ROOT" --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"})
ENV_NAME="$(choose_env_for_model "$MODEL")"
if [ "${CCTVBENCH_USE_CONDA:-0}" = "1" ] && [ -n "$ENV_NAME" ] && command -v conda >/dev/null 2>&1; then
    echo "Running $MODEL in conda environment $ENV_NAME"
    conda run -n "$ENV_NAME" --no-capture-output python3 -m inference.inference "${ARGS[@]}"
else
    echo "Running $MODEL in the current environment (expected: $ENV_NAME)"
    "${PYTHON:-python3}" -m inference.inference "${ARGS[@]}"
fi
