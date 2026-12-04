#!/usr/bin/env bash
# Run one API model on the CCTVBench questions.
# Usage: bash scripts/run_api.sh MODEL path/to/questions.jsonl path/to/videos path/to/out.jsonl [extra args]
# MODEL is one of: gpt-5-nano gpt-5-mini gemini-2.5-flash gemini-2.5-flash-lite
# The key is read from the environment, never from a file: export OPENAI_API_KEY
# in your shell for gpt-5-*, and GEMINI_API_KEY for gemini-*.
# DRY_RUN=1 prints the python command instead of running it (keys are still checked).
set -euo pipefail
if [ $# -lt 4 ]; then
    sed -n 2,7p "$0" >&2
    exit 2
fi
MODEL="$1"; QUESTIONS="$2"; VIDEO_ROOT="$3"; OUT="$4"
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
RUN=(python3)
[ "${DRY_RUN:-0}" = "1" ] && RUN=(echo python3)
"${RUN[@]}" -m inference.inference \
    --model "$MODEL" --questions "$QUESTIONS" --video-root "$VIDEO_ROOT" --out "$OUT" \
    --resolution $RESOLUTION --max_num_frames $MAX_NUM_FRAMES --target_fps $TARGET_FPS \
    --max_tokens $MAX_TOKENS --temperature $TEMPERATURE --thinking_budget $THINKING_BUDGET "$@"
