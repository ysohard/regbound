#!/usr/bin/env python3
"""Cross-paradigm synthesis (S1-S3) for the registration-bound paper.

Ingests the per-dataset registration battery outputs (MI from the legacy mcid_probe, P300/SSVEP from the
new regbound battery) and the k-curve power-law fits, and assembles the paper's headline tables:

  S1  master table : paradigm, channels, estimator, floor, oracle alignment gain, single-trial gain, recovery,
        k1_floor, rate p, R2.
        NOTE on estimator: the 4 original MI rows come from the legacy mcid_probe, whose shared
        riemannian_mean is buggy and returns the ARITHMETIC mean -> those rows are Euclidean Alignment (EA),
        not Riemannian. Battery rows (Cho2017/PhysionetMI/SSVEP/P300) use genuine log-Euclidean RA. EA and RA
        agree to <0.7pp on MI (see results/diagnostics/e2_ea_vs_ra.csv), so numbers/conclusions are unchanged;
        the 'estimator' column keeps the labelling honest.
      + dimension-scaling test: does the strict single-trial floor (k1_floor) drop as montage dimension grows,
        and does oracle RA recover a gap in EVERY paradigm (registration is the cross-paradigm lever)?
  AB  failure decomposition (Theorem 2) : per dataset, Spearman(covariate-distance, accuracy) -- the mode-A
        abstention signal (expect <0); and swap-subject behaviour -- whether covariate distance is BLIND to
        mode B (swap subjects not covariate-far), the key A-vs-B dissociation.

Reads only; writes results/diagnostics/regbound/synthesis_{S1,AB}.csv and prints a markdown summary.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]

# dataset -> (paradigm, n_channels, summary_csv, kcurve_fit_csv, per_subject_csv, dist_field)
def registry(root: Path) -> dict:
    mci = root / "results/diagnostics/mcid_probe"
    cov = root / "results/diagnostics/covstyle_probe"
    rb = root / "results/diagnostics/regbound"
    R = {}
    for ds, ch in [("BNCI2014001", 22), ("BNCI2014002", 15), ("BNCI2014004", 3), ("BNCI2015001", 13)]:
        # legacy mcid_probe: shared riemannian_mean is buggy -> arithmetic mean -> this is EA, not RA.
        R[ds] = dict(paradigm="MI", channels=ch, estimator="EA",
                     summary=mci / "registration_summary.csv",
                     fit=mci / "regbound_kcurve_fit.csv",
                     persubj=cov / "covstyle_results.csv", dist="manifold_dist")
    for ds, ch, par in [("BNCI2014_009", 16, "P300"), ("BNCI2015_003", 8, "P300"),
                        ("Nakanishi2015", 8, "SSVEP"), ("Kalunga2016", 8, "SSVEP"),
                        ("MAMEM3", 14, "SSVEP"),
                        ("Cho2017", 64, "MI"), ("PhysionetMI", 64, "MI")]:
        d = rb / ds
        # battery uses genuine log-Euclidean mean -> RA.
        R[ds] = dict(paradigm=par, channels=ch, estimator="RA",
                     summary=d / "registration_summary.csv",
                     fit=d / "regbound_kcurve_fit.csv",
                     persubj=d / "registration_results.csv", dist="covariate_dist")
    return R


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return list(csv.DictReader(open(path)))


def row_for(rows: list[dict], ds: str) -> dict | None:
    for r in rows:
        if r.get("dataset") == ds:
            return r
    return rows[0] if len(rows) == 1 else None


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-paradigm registration-bound synthesis (S1-S3).")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    args = p.parse_args()
    root = Path(args.data_root).resolve()
    R = registry(root)

    s1_rows, ab_rows = [], []
    for ds, cfg in R.items():
        summ = row_for(read_rows(cfg["summary"]), ds)
        fit = row_for(read_rows(cfg["fit"]), ds)
        if summ is None:
            print(f"[skip] {ds}: no registration_summary yet ({cfg['summary']})")
            continue
        floor = fnum(summ["baseline_mean"])
        ogain = fnum(summ["oracle_mean_gain"])
        headroom = max(1e-6, 1.0 - floor)
        # registration meaningful only where oracle recovers a real gap; flag the k-curve fit otherwise
        meaningful = ogain > 0.015
        s1 = {
            "dataset": ds, "paradigm": cfg["paradigm"], "channels": cfg["channels"],
            "estimator": cfg["estimator"],
            "n_subjects": summ.get("n_subjects", ""),
            "floor": round(floor, 4),
            "oracle_reg": round(fnum(summ["oracle_reg_mean"]), 4),
            "oracle_gain": round(ogain, 4),
            "oracle_gain_pct_headroom": round(ogain / headroom, 4),   # gain as fraction of (1-floor)
            "singletrial_gain": round(fnum(summ["singletrial_mean_gain"]), 4),
            "recovery_frac": summ.get("ceiling_recovery_frac", ""),
            "reg_meaningful": int(meaningful),
            "k1_floor": (round(fnum(fit["k1_floor"]), 4) if fit else "") if meaningful else "n/a",
            "rate_p": (round(fnum(fit["rate_exponent_p"]), 4) if fit else "") if meaningful else "n/a",
            "loglog_r2": (round(fnum(fit["loglog_r2"]), 4) if fit else "") if meaningful else "n/a",
        }
        s1_rows.append(s1)

        # A/B: distance vs accuracy spearman; swap-subject covariate-distance blindness
        ps = read_rows(cfg["persubj"])
        # covstyle_results.csv pools all MI datasets; filter strictly when "dataset" column is present.
        # Per-dataset P300/SSVEP files also have "dataset" column (added by regbound_signature_battery).
        if ps and "dataset" in ps[0]:
            ps = [r for r in ps if r.get("dataset") == ds]
        ab = {"dataset": ds, "paradigm": cfg["paradigm"]}
        if ps and cfg["dist"] in ps[0]:
            dist = np.array([fnum(r[cfg["dist"]]) for r in ps])
            acc = np.array([fnum(r["baseline_acc"]) for r in ps])
            ok = np.isfinite(dist) & np.isfinite(acc)
            if ok.sum() >= 3:
                rho, pv = spearmanr(dist[ok], acc[ok])
                ab["spearman_dist_acc"] = round(float(rho), 4)   # mode-A signal: expect < 0
                ab["p_value"] = round(float(pv), 4)
            swap = np.array([str(r.get("is_swap", "")) == "1" for r in ps])
            ab["n_swap"] = int(swap.sum())
            if swap.any() and (~swap).any():
                # B-blindness: is swap subjects' covariate distance rank LOW (near manifold)? -> distance blind to B
                order = np.argsort(-dist)  # rank 0 = farthest
                ranks = np.empty(len(dist), int); ranks[order] = np.arange(len(dist))
                ab["swap_dist_rank_mean"] = round(float(ranks[swap].mean()), 2)
                ab["nonswap_dist_rank_mean"] = round(float(ranks[~swap].mean()), 2)
                ab["swap_is_covariate_far"] = "yes" if ranks[swap].mean() < ranks[~swap].mean() else "NO(blind)"
        ab_rows.append(ab)

    out = root / "results/diagnostics/regbound"
    out.mkdir(parents=True, exist_ok=True)
    if s1_rows:
        with open(out / "synthesis_S1.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s1_rows[0].keys())); w.writeheader(); w.writerows(s1_rows)
    if ab_rows:
        keys = sorted({k for r in ab_rows for k in r})
        with open(out / "synthesis_AB.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(ab_rows)

    # --- dimension-scaling test (Theorem 1 corollary): floor / rate vs montage dimension ---
    print("\n## S1 master table (registration-bound across paradigms)")
    print(f"{'dataset':14} {'par':5} {'est':>3} {'ch':>3} {'floor':>6} {'orac+':>7} {'%head':>6} {'1tr+':>7} {'k1flr':>7} {'p':>5} {'R2':>6}")
    for r in s1_rows:
        print(f"{r['dataset']:14} {r['paradigm']:5} {r['estimator']:>3} {r['channels']:>3} {r['floor']:>6} "
              f"{r['oracle_gain']:>+7} {r['oracle_gain_pct_headroom']:>6} {r['singletrial_gain']:>+7} "
              f"{r['k1_floor']!s:>7} {r['rate_p']!s:>5} {r['loglog_r2']!s:>6}")
    have_fit = [r for r in s1_rows if r.get("reg_meaningful") == 1 and isinstance(r["k1_floor"], (int, float))]
    if len(have_fit) >= 4:
        ch = np.array([r["channels"] for r in have_fit], float)
        k1 = np.array([r["k1_floor"] for r in have_fit], float)
        rho, pv = spearmanr(ch, k1)
        print(f"\n[dim-scaling] (reg-meaningful only, n={len(have_fit)}) Spearman(channels, k1_floor) = "
              f"{rho:+.3f} (p={pv:.3f})  -> negative = higher-dim montage leaves less recoverable single-trial.")
    pos = sum(1 for r in s1_rows if r["oracle_gain"] > 0.015)
    strong = sum(1 for r in s1_rows if r["oracle_gain_pct_headroom"] > 0.15)
    print(f"[lever] oracle alignment (RA=log-euclid battery / EA=legacy 4-MI, est column) recovers a real "
          f"gap (>0.015) in {pos}/{len(s1_rows)} datasets; >15% of headroom in {strong}/{len(s1_rows)}. "
          f"Registration is paradigm-DEPENDENT: strong in covariance-borne MI, weaker/absent in time-locked "
          f"P300 / freq-tagged SSVEP.")
    print("\n## A/B decomposition (Theorem 2)")
    for r in ab_rows:
        print(f"  {r['dataset']:14} {r['paradigm']:5} spearman(dist,acc)={r.get('spearman_dist_acc','--')!s:>7} "
              f"n_swap={r.get('n_swap','-')} swap_covariate_far={r.get('swap_is_covariate_far','-')}")
    print(f"\n[done] wrote {out}/synthesis_S1.csv and synthesis_AB.csv")


if __name__ == "__main__":
    main()
