#!/usr/bin/env python3
"""Theorem-1 empirical fit: does the registration k-curve follow a concentration rate?

Reads results/diagnostics/mcid_probe/registration_kcurve_summary.csv (recovery fraction
of the oracle-RA gap when the target reference is estimated from k unlabeled trials).

Claim under test (Theorem 1). The recoverable fraction r(k) of the registration gap is
bounded by the concentration of the Riemannian reference estimator. The *remaining* gap
(1 - r(k)) should decay as a power law c * k^{-p}, with p in [0.5, 1.0] bracketing the two
canonical regimes: p=0.5 (std-error / Riemannian-CLT limited) and p=1.0 (MSE / variance
limited). k=1 is the strict-zero-shot floor (single noisy trial covariance).

Fit is on the NON-SWAP recovery column (the pure registration story; swap subjects carry the
unrecoverable posterior-flip residual handled by Theorem 2). k=1 reported separately as the
floor, not used in the slope fit (degenerate single-trial regime).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(description="Fit registration k-curve to a concentration rate (Theorem 1).")
    p.add_argument("--csv", default=str(REPO_ROOT / "results/diagnostics/mcid_probe/registration_kcurve_summary.csv"))
    p.add_argument("--out", default=str(REPO_ROOT / "results/diagnostics/mcid_probe/regbound_kcurve_fit.csv"))
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)

    out_rows = []
    for ds, rs in by_ds.items():
        pts = [(float(r["k"]), float(r["recovery_frac_nonswap"])) for r in rs if r["k"] != "all"]
        pts.sort()
        ks = np.array([k for k, _ in pts])
        rec = np.array([v for _, v in pts])
        floor = float(rec[ks == 1][0]) if (ks == 1).any() else float("nan")
        # slope fit on k>=2, remaining gap (1-r) in log-log; clip recovery to <1 to keep log finite
        m = ks >= 2
        kk, rr = ks[m], np.clip(rec[m], None, 0.999)
        remaining = np.clip(1.0 - rr, 1e-3, None)
        logk, logr = np.log(kk), np.log(remaining)
        A = np.vstack([logk, np.ones_like(logk)]).T
        (slope, intercept), res, *_ = np.linalg.lstsq(A, logr, rcond=None)
        p_exp = -slope
        c = float(np.exp(intercept))
        pred = intercept + slope * logk
        ss_res = float(np.sum((logr - pred) ** 2))
        ss_tot = float(np.sum((logr - logr.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        out_rows.append({
            "dataset": ds,
            "k1_floor": round(floor, 4),
            "rate_exponent_p": round(float(p_exp), 4),
            "prefactor_c": round(c, 4),
            "loglog_r2": round(r2, 4),
            "k50_recovery": round(float(rec[ks == 50][0]) if (ks == 50).any() else float("nan"), 4),
        })
        print(f"[fit] {ds}: k1_floor={floor:.3f}  p={p_exp:.3f}  c={c:.3f}  R2={r2:.3f}", flush=True)

    ps = np.array([r["rate_exponent_p"] for r in out_rows])
    print(f"\n[summary] rate exponent p across datasets: mean={ps.mean():.3f} "
          f"range=[{ps.min():.3f}, {ps.max():.3f}]", flush=True)
    print("[verdict] Theorem-1 spine HOLDS if p in ~[0.5, 1.2] (concentration-bounded) and R2>0.9 "
          "(clean power law), with k1_floor << 1 (strict zero-shot leaves most of the gap on the table).",
          flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
