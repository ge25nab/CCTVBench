#!/usr/bin/env bash
# Run one API model on the CCTVBench questions.
# Usage: bash scripts/run_api.sh MODEL path/to/questions.jsonl path/to/videos path/to/out.jsonl [extra args]
# MODEL is one of: gpt-5-nano gpt-5-mini gemini-2.5-flash gemini-2.5-flash-lite
# The key is read from the environment, never from a file: export OPENAI_API_KEY
# in your shell for gpt-5-*, and GEMINI_API_KEY for gemini-*.
# DRY_RUN=1 prints the python command instead of running it (keys are still checked).
# Set PYTHON to choose the interpreter (default: python3). Relative paths are resolved
# from the current directory.
set -euo pipefail
if [ $# -lt 4 ]; then
    sed -n 2,9p "$0" >&2
    exit 2
fi
abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }
MODEL="$1"; QUESTIONS="$(abspath "$2")"; VIDEO_ROOT="$(abspath "$3")"; OUT="$(abspath "$4")"
shift 4
REPO="$(cd "$(dirname "$0")/.." && pwd)"

case "$MODEL" in
    gpt-*)    [ -n "$(printenv OPENAI_API_KEY)" ] || { echo "Error: environment variable OPENAI_API_KEY is not set" >&2; exit 1; } ;;
    gemini-*) [ -n "$(printenv GEMINI_API_KEY)" ] || { echo "Error: environment variable GEMINI_API_KEY is not set" >&2; exit 1; } ;;
    *) echo "Error: not an API model: $MODEL" >&2; exit 2 ;;
esac

# Video processing parameters used for the reported results
RESOLUTION=448
MAX_NUM_FRAMES=20
TARGET_FPS=2
# Per-family value of the original run scripts (override with --max_tokens N)
case "$MODEL" in
    gemini-*) MAX_TOKENS=4096 ;;
    *)        MAX_TOKENS=9216 ;;
esac
TEMPERATURE=0.0
THINKING_BUDGET=8192

cd "$REPO"
RUN=("${PYTHON:-python3}")
[ "${DRY_RUN:-0}" = "1" ] && RUN=(echo "${PYTHON:-python3}")
"${RUN[@]}" -m inference.inference \
    --model "$MODEL" --questions "$QUESTIONS" --video-root "$VIDEO_ROOT" --out "$OUT" \
    --resolution $RESOLUTION --max_num_frames $MAX_NUM_FRAMES --target_fps $TARGET_FPS \
    --max_tokens $MAX_TOKENS --temperature $TEMPERATURE --thinking_budget $THINKING_BUDGET "$@"
