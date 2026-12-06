#!/usr/bin/env bash
# Evaluate every prediction file of the CCTVBench dataset; results go to ./eval_out/
# (or to --out DIR).
# Usage: bash scripts/run_eval.sh path/to/CCTVBench_data [extra evaluator args]
# Set PYTHON to choose the interpreter (default: python3).
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/run_eval.sh path/to/CCTVBench_data [extra evaluator args]" >&2
    exit 2
fi
HF="$1"
shift
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    "${PYTHON:-python3}" -m evaluation.unified_evaluation --questions "$HF/data/questions.jsonl" --pred-dir "$HF/predictions" --out eval_out "$@"
