#!/bin/bash
# Post-probe completion monitor: waits for Cho2017 + PhysionetMI probes to finish,
# then runs kcurve fit + synthesis + plot.
set -e
cd ~/Jialu_Sun/DBConformer

VENV=./venv/bin/python
LOG_CHO=/tmp/probe_Cho2017_v2.log
LOG_PHY=/tmp/probe_PhysionetMI_v2.log

wait_for_done() {
    local logfile="$1"
    local name="$2"
    echo "[$(date +%H:%M:%S)] waiting for $name to finish..."
    while ! grep -q '\[done\]' "$logfile" 2>/dev/null; do
        sleep 30
    done
    echo "[$(date +%H:%M:%S)] $name done!"
}

wait_for_done "$LOG_CHO" Cho2017
$VENV scripts/diagnostics/regbound_kcurve_fit.py \
    --csv results/diagnostics/regbound/Cho2017/registration_kcurve_summary.csv \
    --out results/diagnostics/regbound/Cho2017/regbound_kcurve_fit.csv
echo "[$(date +%H:%M:%S)] Cho2017 kcurve fit done"

wait_for_done "$LOG_PHY" PhysionetMI
$VENV scripts/diagnostics/regbound_kcurve_fit.py \
    --csv results/diagnostics/regbound/PhysionetMI/registration_kcurve_summary.csv \
    --out results/diagnostics/regbound/PhysionetMI/regbound_kcurve_fit.csv
echo "[$(date +%H:%M:%S)] PhysionetMI kcurve fit done"

echo "[$(date +%H:%M:%S)] running synthesis + plot..."
$VENV scripts/diagnostics/regbound_synthesis.py
$VENV scripts/diagnostics/plot_regbound_synthesis.py
echo "[$(date +%H:%M:%S)] ALL DONE"
