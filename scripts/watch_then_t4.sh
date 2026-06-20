#!/bin/bash
# Queue T4 (H2 selective-prediction backfill) AFTER the SWAD sweep finishes.
# Polls until no `--swad` training process remains, then:
#   1. regenerates the full ERM per-trial dump sweep (4 ds x 5 seed x DBConformer,
#      deterministic/seeded -> reproduces the ERM baseline, fills all dumps),
#   2. runs scripts/diagnostics/h2_deep_selective_prediction.py over the dumps.
# Detaches; run via nohup. ERM dumps land in the default results/h2_zeroshot_dumps/.
set -u
cd ~/Jialu_Sun/DBConformer
mkdir -p logs_t4 results/erm_redump runs_ermdump
WLOG=logs_t4/t4_watcher.log

echo "$(date '+%F %T') watcher started; waiting for SWAD sweep to finish" >> "$WLOG"
# [S] keeps this script's own cmdline from matching the pgrep regex.
while pgrep -f "Zero[S]hot.py.*--swad" > /dev/null 2>&1; do
  sleep 120
done
echo "$(date '+%F %T') SWAD sweep done; launching ERM dump sweep" >> "$WLOG"

declare -A GPU=( [BNCI2014001]=0 [BNCI2014002]=1 [BNCI2014004]=2 [BNCI2015001]=3 )
for d in BNCI2014001 BNCI2014002 BNCI2014004 BNCI2015001; do
  nohup ./venv/bin/python scripts/DBConformer_LOSO_ZeroShot.py \
    --datasets "$d" --backbones DBConformer --seeds 1,2,3,4,5 --max-epoch 100 \
    --dump-outputs --no-prepare-data --gpu-id "${GPU[$d]}" --runs-dir runs_ermdump \
    --summary-csv "results/erm_redump/${d}.csv" \
    > "logs_t4/${d}.out" 2>&1 </dev/null &
done
wait
echo "$(date '+%F %T') ERM dump sweep done; running H2 selective prediction" >> "$WLOG"

./venv/bin/python scripts/diagnostics/h2_deep_selective_prediction.py \
  --dump-dir results/h2_zeroshot_dumps \
  --datasets BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001 \
  --backbone DBConformer > logs_t4/h2_analysis.out 2>&1
echo "$(date '+%F %T') T4 complete" >> "$WLOG"
