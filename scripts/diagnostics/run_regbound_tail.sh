#!/usr/bin/env bash
# Remote tail orchestrator: wait for the 4 battery summaries, fit each k-curve, run cross-paradigm
# synthesis, write a single report. Launch DETACHED; poll results/diagnostics/regbound/SYNTHESIS_REPORT.txt.
set -u
cd ~/Jialu_Sun/DBConformer
PY=./venv/bin/python
RB=results/diagnostics/regbound
DATASETS="BNCI2014_009 BNCI2015_003 Nakanishi2015 Kalunga2016"

for ds in $DATASETS; do
  # wait until the battery has written its summary AND the process has exited (kcurve csv flushed)
  while [ ! -f "$RB/$ds/registration_summary.csv" ]; do sleep 15; done
  while pgrep -f "regbound_signature_battery.py --dataset $ds" >/dev/null; do sleep 15; done
  $PY scripts/diagnostics/regbound_kcurve_fit.py \
    --csv "$RB/$ds/registration_kcurve_summary.csv" \
    --out "$RB/$ds/regbound_kcurve_fit.csv" >> logs/regbound/tail.log 2>&1
  echo "[tail] fitted $ds" >> logs/regbound/tail.log
done

$PY scripts/diagnostics/regbound_synthesis.py > "$RB/SYNTHESIS_REPORT.txt" 2>&1
echo "===TAIL_DONE===" >> "$RB/SYNTHESIS_REPORT.txt"
