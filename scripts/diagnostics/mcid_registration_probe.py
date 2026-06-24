#!/usr/bin/env python3
"""M0 Probe-3: is *functional registration* the missing lever, and can it be done zero-shot?

See docs/METHOD_DESIGN.md and the image-vs-EEG analysis.

Motivation. Vision DG generalizes zero-shot partly because every image shares a
canonical coordinate frame (pixel grid + pretrained features) AND because
instance normalization removes per-image style using only that single image.
Cross-subject EEG lacks a functional registration: electrode C3 sits over
different functional cortex in different heads, so "the same feature" does not
mean the same thing across subjects. EA/RA manufacture a shared frame -- but
from target statistics, which strict pure zero-shot forbids.

Probe-1 already showed a crude per-subject covariance congruence does NOT fix
posterior swap. This probe asks two sharper questions that separate "registration
is not the answer" from "registration is the answer but we cannot do it zero-shot":

  3a  ORACLE registration ceiling (label-free, but uses cross-trial target mean):
      Riemannian-align every subject to its own mean (RA), classify in the shared
      identity frame. If this lifts the mean AND fixes swap -> registration IS the
      lever (root cause confirmed). If even the oracle fails on swap -> swap is a
      genuine P(Y|X) change and the registration direction is dead.

  3b  SINGLE-TRIAL approximation (strict pure zero-shot):
      Register each target trial using ONLY that trial's own covariance, shrunk
      toward the global source mean (alpha sweep). No cross-trial target stats,
      no labels -> fully zero-shot. How much of the 3a ceiling does it recover?
      Meaningful recovery -> H3 (single-trial functional registration) is viable;
      ~zero recovery -> a single trial is too noisy to register, report honestly.

Linear tangent-space proxy throughout (tangent_lda rho=0.95 with deep zero-shot).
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

ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def recenter(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    inv = spd_invsqrt(reference)
    return np.einsum("ij,njk,kl->nil", inv, covs, inv)


def single_trial_register(covs: np.ndarray, prior_mean: np.ndarray, alpha: float) -> np.ndarray:
    """Register each trial with a reference estimated from THAT trial alone (strict zero-shot)."""
    out = np.empty_like(covs)
    for i, c in enumerate(covs):
        ref = (1.0 - alpha) * prior_mean + alpha * c  # SPD shrinkage: single-trial cov toward source prior
        inv = spd_invsqrt(ref)
        out[i] = inv @ c @ inv
    return out


def evaluate_target(
    geometry: dict[int, SubjectGeometry],
    target: int,
    classes: list[int],
    alphas: list[float],
) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    dim = geometry[target].covs.shape[-1]
    eye = np.eye(dim)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    target_y = geometry[target].labels

    # --- baseline: raw covariances, tangent wrt source Riemannian mean (== Probe-1 baseline) ---
    prior_mean = riemannian_mean(np.asarray([geometry[s].mean for s in sources]))
    base_feat = tangent_features(np.concatenate([geometry[s].covs for s in sources], axis=0), prior_mean)
    lda_base = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(base_feat, source_y)
    baseline_acc = float(lda_base.score(tangent_features(geometry[target].covs, prior_mean), target_y))

    # --- registered source: every source subject aligned to its own mean (== SubjectGeometry.canon) ---
    src_canon = np.concatenate([geometry[s].canon for s in sources], axis=0)
    reg_feat = tangent_features(src_canon, eye)
    lda_reg = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(reg_feat, source_y)

    # --- 3a oracle: target aligned to ITS OWN mean (cross-trial target stat; ceiling only) ---
    oracle_feat = tangent_features(geometry[target].canon, eye)
    oracle_acc = float(lda_reg.score(oracle_feat, target_y))

    # --- 3b single-trial: target registered per-trial, strict zero-shot ---
    alpha_accs: dict[float, float] = {}
    for alpha in alphas:
        reg = single_trial_register(geometry[target].covs, prior_mean, alpha)
        alpha_accs[alpha] = float(lda_reg.score(tangent_features(reg, eye), target_y))
    best_alpha = max(alpha_accs, key=alpha_accs.get)

    margin = swap_margin(geometry, target, sources, classes)
    row = {
        "subject": target,
        "baseline_acc": round(baseline_acc, 6),
        "oracle_reg_acc": round(oracle_acc, 6),
        "best_singletrial_acc": round(alpha_accs[best_alpha], 6),
        "best_alpha": best_alpha,
        "oracle_gain": round(oracle_acc - baseline_acc, 6),
        "singletrial_gain": round(alpha_accs[best_alpha] - baseline_acc, 6),
        "swap_margin": round(margin, 6) if np.isfinite(margin) else "",
        "is_swap": int(margin > 0) if np.isfinite(margin) else "",
        "n_target": int(len(target_y)),
    }
    for alpha in alphas:
        row[f"acc@a{alpha}"] = round(alpha_accs[alpha], 6)
    return row


def summarize(dataset: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = np.asarray([r["baseline_acc"] for r in rows], float)
    oracle = np.asarray([r["oracle_reg_acc"] for r in rows], float)
    single = np.asarray([r["best_singletrial_acc"] for r in rows], float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    oracle_gain = float(np.mean(oracle - base))
    single_gain = float(np.mean(single - base))
    recovery = single_gain / oracle_gain if abs(oracle_gain) > 1e-9 else float("nan")
    out = {
        "dataset": dataset,
        "n_subjects": len(rows),
        "baseline_mean": round(float(np.mean(base)), 6),
        "oracle_reg_mean": round(float(np.mean(oracle)), 6),
        "singletrial_mean": round(float(np.mean(single)), 6),
        "oracle_mean_gain": round(oracle_gain, 6),
        "singletrial_mean_gain": round(single_gain, 6),
        "ceiling_recovery_frac": round(recovery, 6) if np.isfinite(recovery) else "",
        "baseline_worst": round(float(np.min(base)), 6),
        "oracle_reg_worst": round(float(np.min(oracle)), 6),
        "n_swap": int(np.sum(swap)),
    }
    if np.any(swap):
        out["swap_baseline_mean"] = round(float(np.mean(base[swap])), 6)
        out["swap_oracle_mean"] = round(float(np.mean(oracle[swap])), 6)
        out["swap_singletrial_mean"] = round(float(np.mean(single[swap])), 6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MCID M0 Probe-3: registration ceiling and single-trial recovery.")
    parser.add_argument("--data-root", default=str(REPO_ROOT))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--subjects", default=None, help="Optional subject ids for a smoke run.")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "mcid_probe"
    ensure_dir(out_dir)
    subject_filter = parse_int_csv(args.subjects) if args.subjects else None

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset}", flush=True)
        geometry = load_subject_geometry(dataset, data_root)
        classes = sorted({int(k) for s in geometry.values() for k in np.unique(s.labels)})
        targets = subject_filter if subject_filter is not None else sorted(geometry)
        rows = []
        for target in targets:
            row = evaluate_target(geometry, target, classes, ALPHA_GRID)
            row["dataset"] = dataset
            rows.append(row)
            print(
                f"[probe] {dataset}-s{target}: baseline={row['baseline_acc']:.3f} "
                f"oracle_reg={row['oracle_reg_acc']:.3f} (+{row['oracle_gain']:+.3f}) "
                f"single@a{row['best_alpha']}={row['best_singletrial_acc']:.3f} swap={row['is_swap']}",
                flush=True,
            )
        all_rows.extend(rows)
        summary = summarize(dataset, rows)
        summary_rows.append(summary)
        print(f"[summary] {summary}", flush=True)

    write_csv(out_dir / "registration_results.csv", all_rows)
    write_csv(out_dir / "registration_summary.csv", summary_rows)
    print(f"[done] wrote registration probe to {out_dir}", flush=True)
    print(
        "[go/no-go] (3a) registration is the lever if oracle_mean_gain >> 0 AND swap subset is fixed. "
        "(3b) H3 viable if ceiling_recovery_frac is meaningfully > 0 (single-trial registration recovers "
        "the oracle gain under strict zero-shot). Else revisit docs/METHOD_DESIGN.md §10.",
        flush=True,
    )


if __name__ == "__main__":
    main()
