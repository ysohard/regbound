#!/bin/bash
# Launch the Tier1 SWAD strict-LOSO zero-shot sweep: DBConformer x 4 datasets x 5 seeds,
# one dataset per GPU. Each run writes its own summary CSV / log so the ERM baseline
# (results/tables/loso_zeroshot_summary.csv) is never touched. Detaches and exits.
set -u
cd ~/Jialu_Sun/DBConformer
mkdir -p logs_swad results/swad runs_swad

declare -A GPU=( [BNCI2014001]=0 [BNCI2014002]=1 [BNCI2014004]=2 [BNCI2015001]=3 )

for d in BNCI2014001 BNCI2014002 BNCI2014004 BNCI2015001; do
  nohup ./venv/bin/python scripts/DBConformer_LOSO_ZeroShot.py \
    --datasets "$d" --backbones DBConformer --seeds 1,2,3,4,5 --max-epoch 100 \
    --swad --no-prepare-data --gpu-id "${GPU[$d]}" --runs-dir runs_swad \
    --summary-csv "results/swad/${d}.csv" \
    > "logs_swad/${d}.out" 2>&1 </dev/null &
  echo "launched ${d} on gpu ${GPU[$d]} pid $!"
done
