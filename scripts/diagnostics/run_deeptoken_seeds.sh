#!/usr/bin/env bash
# Multi-seed stability run for the deep-token style probe (GPU0, does not touch GPU3).
set -e
cd "$(dirname "$0")/../.."
for s in 2 3 4 5; do
  echo "=== seed $s ==="
  CUDA_VISIBLE_DEVICES=0 ./venv/bin/python scripts/diagnostics/deep_token_style_probe.py \
    --datasets BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001 \
    --seed "$s" --gpu-id 0 --results-dir "results/deeptoken_seed${s}"
done
echo "ALL_SEEDS_DONE"
