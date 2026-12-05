#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

# Identical plain-completion prompts for both checkpoints; main chat runs stay untouched.
for model in Qwen/Qwen3-0.6B-Base Qwen/Qwen3-0.6B; do
  "$PY" scripts/run_llm.py --model "$model" --prompt-format plain --shots 0
  for seed in 13 42 2026; do
    "$PY" scripts/run_llm.py --model "$model" --prompt-format plain --shots 4 --seed "$seed"
  done
done
