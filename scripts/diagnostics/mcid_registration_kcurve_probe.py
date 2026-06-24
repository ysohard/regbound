#!/usr/bin/env python3
"""M0 Probe-3c: how many UNLABELED target trials are needed to register?

See docs/METHOD_DESIGN.md and Probe-3 (mcid_registration_probe.py).

Probe-3 established that functional registration is the lever (oracle Riemannian
alignment lifts the mean by +9~14 points), but a SINGLE target trial recovers
only ~25% of that ceiling -- one ~4s trial is too noisy to estimate the subject
measurement channel.

This probe quantifies the cost of the strict pure-zero-shot constraint by
sweeping the budget k = number of UNLABELED target trials used to estimate the
subject reference matrix, then recentering all trials by it. Everything is
label-free (calibration-free): no target labels are ever used. k=1 is the strict
per-trial regime; k=all reproduces the Probe-3 oracle. The recovery-vs-k curve
tells us the minimal unlabeled warmup that buys most of the registration gain.

Linear tangent-space proxy (tangent_lda rho=0.95 with deep zero-shot).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import (  # noqa: E402
    DATASET_SPECS,
    ensure_dir,
    riemannian_mean,
    spd_invsqrt,
    tangent_features,
    write_csv,
)
from scripts.diagnostics.mcid_channel_invariance_probe import (  # noqa: E402
    SubjectGeometry,
    load_subject_geometry,
    parse_csv_list,
    parse_int_csv,
    swap_margin,
)

K_GRID = [1, 2, 5, 10, 20, 50, -1]  # -1 == all trials (oracle)
REPEATS = 10  # random unlabeled subsets per k (k<all); averaged

ALIGN = "ra"  # set in main(); see _ref_mean for the three reference estimators


def _ref_mean(covs: np.ndarray) -> np.ndarray:
    """Alignment reference barycenter, switched by module-global ALIGN.
    'ra' (default): diagnose_mi_data.riemannian_mean -- KEPT for byte-identical prior runs. NOTE: that
      function silently returns the arithmetic mean (spd_eigh clips the indefinite tangent inside the
      Karcher iteration to ~0, so spd_exp(tangent)==I and the update is a no-op), i.e. 'ra' here == 'ea'.
    'ea': Euclidean (arithmetic) mean -- Euclidean Alignment (He & Wu 2020). Sum of SPD is SPD so
      spd_invsqrt is valid; coincides with any barycenter for a single matrix (all aligns equal at k=1).
    'lera': log-Euclidean mean (pyriemann mean_logeuclid) -- a GENUINE Riemannian-family reference,
      matching regbound_signature_battery's RA. Use this for the honest EA-vs-RA comparison without
      touching the shared (buggy) riemannian_mean. Empirically EA~=lera here (|delta|<0.7pp on 4 MI)."""
    covs = np.asarray(covs)
    if ALIGN == "ea":
        return covs.mean(axis=0)
    if ALIGN == "lera":
        from pyriemann.utils.mean import mean_logeuclid
        return mean_logeuclid(covs)
    return riemannian_mean(covs)


def recenter(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    inv = spd_invsqrt(reference)
    return np.einsum("ij,njk,kl->nil", inv, covs, inv)


def acc_at_k(lda_reg: LinearDiscriminantAnalysis, covs: np.ndarray, y: np.ndarray, eye: np.ndarray,
            k: int, repeats: int, seed: int) -> float:
    n = len(covs)
    if k < 0 or k >= n:  # all trials -> deterministic oracle reference
        feat = tangent_features(recenter(covs, _ref_mean(covs)), eye)
        return float(lda_reg.score(feat, y))
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(repeats):
        idx = rng.choice(n, k, replace=False)
        ref = _ref_mean(covs[idx])
        feat = tangent_features(recenter(covs, ref), eye)
        accs.append(float(lda_reg.score(feat, y)))
    return float(np.mean(accs))


def evaluate_target(geometry: dict[int, SubjectGeometry], target: int, classes: list[int], seed: int) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    dim = geometry[target].covs.shape[-1]
    eye = np.eye(dim)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    covs, y = geometry[target].covs, geometry[target].labels

    prior_mean = _ref_mean(np.asarray([geometry[s].mean for s in sources]))
    base_feat = tangent_features(np.concatenate([geometry[s].covs for s in sources], axis=0), prior_mean)
    lda_base = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(base_feat, source_y)
    baseline_acc = float(lda_base.score(tangent_features(covs, prior_mean), y))

    reg_feat = tangent_features(np.concatenate([geometry[s].canon for s in sources], axis=0), eye)
    lda_reg = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(reg_feat, source_y)

    margin = swap_margin(geometry, target, sources, classes)
    row = {
        "subject": target,
        "baseline_acc": round(baseline_acc, 6),
        "is_swap": int(margin > 0) if np.isfinite(margin) else "",
        "n_target": int(len(y)),
    }
    for k in K_GRID:
        row[f"acc_k{k if k > 0 else 'all'}"] = round(acc_at_k(lda_reg, covs, y, eye, k, REPEATS, seed + target), 6)
    return row


def summarize(dataset: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = np.asarray([r["baseline_acc"] for r in rows], float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    nonswap = ~swap
    oracle_key = "acc_kall"
    oracle = np.asarray([r[oracle_key] for r in rows], float)

    def gain_frac(acc_k: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        denom = float(np.mean(oracle[mask] - base[mask]))
        gain = float(np.mean(acc_k[mask] - base[mask]))
        frac = gain / denom if abs(denom) > 1e-9 else float("nan")
        return gain, frac

    out = []
    for k in K_GRID:
        key = f"acc_k{k if k > 0 else 'all'}"
        acc_k = np.asarray([r[key] for r in rows], float)
        g_all, f_all = gain_frac(acc_k, np.ones(len(rows), bool))
        g_ns, f_ns = gain_frac(acc_k, nonswap) if np.any(nonswap) else (float("nan"), float("nan"))
        out.append({
            "dataset": dataset,
            "k": "all" if k < 0 else k,
            "mean_acc": round(float(np.mean(acc_k)), 6),
            "mean_acc_nonswap": round(float(np.mean(acc_k[nonswap])), 6) if np.any(nonswap) else "",
            "mean_gain": round(g_all, 6),
            "recovery_frac": round(f_all, 6) if np.isfinite(f_all) else "",
            "recovery_frac_nonswap": round(f_ns, 6) if np.isfinite(f_ns) else "",
            "baseline_mean": round(float(np.mean(base)), 6),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MCID M0 Probe-3c: recovery vs number of unlabeled target trials.")
    parser.add_argument("--data-root", default=str(REPO_ROOT))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--subjects", default=None, help="Optional subject ids for a smoke run.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--align", choices=["ra", "ea", "lera"], default="ra",
                        help="Reference estimator (all label-free / strict zero-shot): ra=shared "
                             "riemannian_mean (default, byte-identical to prior runs; NOTE buggy -> ==ea), "
                             "ea=Euclidean Alignment (He & Wu 2020), lera=genuine log-Euclidean RA "
                             "(matches regbound battery, for the honest EA-vs-RA comparison).")
    args = parser.parse_args()

    global ALIGN
    ALIGN = args.align

    data_root = Path(args.data_root).resolve()
    sub = {"ra": "mcid_probe", "ea": "mcid_probe_ea", "lera": "mcid_probe_lera"}[ALIGN]
    out_dir = Path(args.results_dir) / "diagnostics" / sub
    ensure_dir(out_dir)
    subject_filter = parse_int_csv(args.subjects) if args.subjects else None

    all_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset} align={ALIGN}", flush=True)
        geometry = load_subject_geometry(dataset, data_root)
        if ALIGN in ("ea", "lera"):
            # Coherence: re-whiten each subject's source covs by the SAME reference family used for the
            # target (loader's canon used the shared riemannian_mean = arithmetic). swap_margin/class_means
            # stay loader-default -> same swap labels across aligns, so nonswap curves are comparable.
            for g in geometry.values():
                g.mean = _ref_mean(g.covs)
                g.canon = recenter(g.covs, g.mean)
        classes = sorted({int(k) for s in geometry.values() for k in np.unique(s.labels)})
        targets = subject_filter if subject_filter is not None else sorted(geometry)
        rows = []
        for target in targets:
            row = evaluate_target(geometry, target, classes, args.seed)
            row["dataset"] = dataset
            rows.append(row)
            parts = []
            for k in K_GRID:
                klabel = "all" if k < 0 else str(k)
                parts.append("k%s=%.3f" % (klabel, row["acc_k" + klabel]))
            print(f"[probe] {dataset}-s{target}: base={row['baseline_acc']:.3f} " + " ".join(parts)
                  + f" swap={row['is_swap']}", flush=True)
        all_rows.extend(rows)
        ds_curve = summarize(dataset, rows)
        curve_rows.extend(ds_curve)
        for c in ds_curve:
            print(f"[curve] {dataset} k={c['k']}: acc={c['mean_acc']:.3f} "
                  f"recovery={c['recovery_frac']} (nonswap {c['recovery_frac_nonswap']})", flush=True)

    write_csv(out_dir / "registration_kcurve_results.csv", all_rows)
    write_csv(out_dir / "registration_kcurve_summary.csv", curve_rows)
    print(f"[done] wrote k-curve probe to {out_dir}", flush=True)
    print("[read] recovery_frac vs k = fraction of the oracle registration gain bought by k unlabeled trials. "
          "The smallest k reaching ~0.8 is the minimal calibration-free warmup; compare to the strict k=1 point.",
          flush=True)


if __name__ == "__main__":
    main()
