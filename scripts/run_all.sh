#!/usr/bin/env bash
# Full Tier-1 matrix. Run inside the project dir on the Jetson:
#   cd /mnt/ssd/mia5150 && nohup bash scripts/run_all.sh > results/run_all.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

echo "=== LLM runs ==="
$PY scripts/run_llm.py --shots 0
for seed in 13 42 2026; do
  $PY scripts/run_llm.py --shots 4 --seed $seed
done

echo "=== Encoder runs ==="
for size in 50 200 1000; do
  for seed in 13 42 2026; do
    $PY scripts/run_encoder.py --size $size --seed $seed
  done
done

echo "ALL RUNS DONE"
