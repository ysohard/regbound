#!/usr/bin/env python3
"""Does STYLE-SENSITIVITY give the failure-mode-B abstention signal that covariate
   distance is blind to?  (tangent+LDA proxy, strict zero-shot)

Context. The CovStyle probe showed: (b) source-side coverage augmentation cannot lift
mean/worst (invariance != adaptation), and (c) covariate manifold-distance abstention is
valid for failure mode A (low-SNR) but BLIND to failure mode B (posterior swap) -- swap
subjects are NOT covariate-OOD. So B needs a POSTERIOR-geometry signal, not a density one.

New hypothesis (style's real job). A subject whose posterior is flipped relative to source
has a decision that is UNSTABLE along the subject-frame direction: pushing its trial through
a small SOURCE-defined frame (style) perturbation collapses the margin / flips the label far
more than for a healthy subject. Define, per TARGET trial, a STYLE-SENSITIVITY = margin
collapse under a +/- frame push. If this (i) flags errors better than plain |margin|,
(ii) is higher on swap subjects (where covariate distance failed), and (iii) is FRAME-
SPECIFIC (vs a random-direction push of equal norm), then adversarial-style consistency
training has a real, novel deliverable: making confidence frame-sensitive so B is abstainable.

Strict zero-shot. The frame directions and the LDA are SOURCE-only. The style operator is a
source function applied to the target trial at inference (no target statistic is fitted, no
cross-trial accumulation) -- the same status as an adversarial-robustness confidence probe.

Style push on a target covariance C_i (no target stats):
    A = expm( +/- 0.5 * delta * sigma_j * V_j )   # source frame direction V_j, spread sigma_j
    C_i^+/- = A C_i A^T                            # re-measure trial through a perturbed frame
margin = LDA.decision_function(tangent(C, source_mean));  sens_i = mean_j |m(C_i^+) - m(C_i^-)|.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import (  # noqa: E402
    DATASET_SPECS,
    ensure_dir,
    riemannian_mean,
    tangent_features,
    write_csv,
)
from scripts.diagnostics.mcid_channel_invariance_probe import (  # noqa: E402
    load_subject_geometry,
    parse_csv_list,
    parse_int_csv,
    swap_margin,
)
from scripts.diagnostics.covstyle_tangent_probe import (  # noqa: E402
    build_frame_manifold,
    sym_expm,
)


def push_margins(covs, A_list, lda, reference):
    """Signed LDA margin for trials re-measured through each congruence A in A_list."""
    out = []
    for A in A_list:
        c = np.einsum("ij,njk,lk->nil", A, covs, A)  # A C A^T
        out.append(lda.decision_function(tangent_features(c, reference)))
    return np.asarray(out)  # (len(A_list), n_trials)


def evaluate_target(geometry, target, classes, delta, rank, seed) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    reference = riemannian_mean(np.asarray([geometry[s].mean for s in sources]))
    source_covs = np.concatenate([geometry[s].covs for s in sources], axis=0)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        tangent_features(source_covs, reference), source_y)

    covs = geometry[target].covs
    y = geometry[target].labels
    base_margin = lda.decision_function(tangent_features(covs, reference))
    pred = lda.predict(tangent_features(covs, reference))
    correct = (pred == y).astype(int)

    Lbar, dirs, sigmas = build_frame_manifold(geometry, sources, rank)
    # frame-direction congruences (style) and matched random-direction congruences (control)
    rng = np.random.default_rng(seed + target)
    C = covs.shape[-1]
    style_A_pos = [sym_expm(0.5 * delta * sig * v) for v, sig in zip(dirs, sigmas)]
    style_A_neg = [sym_expm(-0.5 * delta * sig * v) for v, sig in zip(dirs, sigmas)]
    rand_dirs = []
    for _ in dirs:
        g = rng.standard_normal((C, C)); g = (g + g.T) * 0.5
        rand_dirs.append(g / (np.linalg.norm(g) + 1e-12))
    rand_A_pos = [sym_expm(0.5 * delta * sig * v) for v, sig in zip(rand_dirs, sigmas)]
    rand_A_neg = [sym_expm(-0.5 * delta * sig * v) for v, sig in zip(rand_dirs, sigmas)]

    mp, mn = push_margins(covs, style_A_pos, lda, reference), push_margins(covs, style_A_neg, lda, reference)
    style_sens = np.mean(np.abs(mp - mn), axis=0)  # (n_trials,) frame-direction margin swing
    rp, rn = push_margins(covs, rand_A_pos, lda, reference), push_margins(covs, rand_A_neg, lda, reference)
    rand_sens = np.mean(np.abs(rp - rn), axis=0)

    margin = swap_margin(geometry, target, sources, classes)
    return {
        "subject": target,
        "acc": round(float(correct.mean()), 6),
        "n_target": int(len(y)),
        "abs_margin_mean": round(float(np.mean(np.abs(base_margin))), 6),
        "style_sens_mean": round(float(style_sens.mean()), 6),
        "rand_sens_mean": round(float(rand_sens.mean()), 6),
        "style_specificity": round(float(style_sens.mean() - rand_sens.mean()), 6),
        "is_swap": int(margin > 0) if np.isfinite(margin) else "",
        # raw per-trial arrays kept for pooled AUROC at the dataset level
        "_correct": correct, "_absmargin": np.abs(base_margin),
        "_stylesens": style_sens, "_randsens": rand_sens,
    }


def _auroc_confidence(correct, confidence) -> float:
    """AUROC of correctness vs a confidence score (higher = more confident = more correct)."""
    if len(np.unique(correct)) < 2:
        return float("nan")
    return float(roc_auc_score(correct, confidence))


def summarize(dataset, rows) -> dict[str, Any]:
    correct = np.concatenate([r["_correct"] for r in rows])
    absm = np.concatenate([r["_absmargin"] for r in rows])
    ssens = np.concatenate([r["_stylesens"] for r in rows])
    rsens = np.concatenate([r["_randsens"] for r in rows])
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    # confidence = high margin OR low style-sensitivity; combined = margin / (sens + eps)
    auroc_margin = _auroc_confidence(correct, absm)
    auroc_style = _auroc_confidence(correct, -ssens)
    auroc_comb = _auroc_confidence(correct, absm / (ssens + 1e-6))
    out = {
        "dataset": dataset,
        "n_subjects": len(rows),
        "n_swap": int(swap.sum()),
        "pooled_acc": round(float(correct.mean()), 6),
        "auroc_margin": round(auroc_margin, 4),          # baseline error-flagging power
        "auroc_stylesens": round(auroc_style, 4),        # style-sensitivity alone
        "auroc_combined": round(auroc_comb, 4),          # margin tempered by style-sensitivity
        "style_gt_rand_specificity": round(float(ssens.mean() - rsens.mean()), 6),
    }
    if swap.any() and (~swap).any():
        sw = np.asarray([r["style_sens_mean"] for r in rows])
        out["stylesens_swap_mean"] = round(float(sw[swap].mean()), 6)
        out["stylesens_nonswap_mean"] = round(float(sw[~swap].mean()), 6)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Style-sensitivity as a failure-mode-B abstention signal (tangent proxy).")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--subjects", default=None)
    p.add_argument("--delta", type=float, default=1.0, help="Frame-push magnitude in units of between-subject spread.")
    p.add_argument("--rank", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "covstyle_probe"
    ensure_dir(out_dir)
    subject_filter = parse_int_csv(args.subjects) if args.subjects else None

    public_rows, summary_rows = [], []
    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset}", flush=True)
        geometry = load_subject_geometry(dataset, data_root)
        classes = sorted({int(k) for s in geometry.values() for k in np.unique(s.labels)})
        targets = subject_filter if subject_filter is not None else sorted(geometry)
        rows = []
        for target in targets:
            row = evaluate_target(geometry, target, classes, args.delta, args.rank, args.seed)
            row["dataset"] = dataset
            rows.append(row)
            print(f"[probe] {dataset}-s{target}: acc={row['acc']:.3f} |m|={row['abs_margin_mean']:.3f} "
                  f"styleSens={row['style_sens_mean']:.3f} (rand {row['rand_sens_mean']:.3f}) swap={row['is_swap']}",
                  flush=True)
        summary = summarize(dataset, rows)
        summary_rows.append(summary)
        print(f"[summary] {summary}", flush=True)
        for r in rows:  # drop the heavy arrays before writing the per-subject csv
            public_rows.append({k: v for k, v in r.items() if not k.startswith("_")})

    write_csv(out_dir / "style_sensitivity_results.csv", public_rows)
    write_csv(out_dir / "style_sensitivity_summary.csv", summary_rows)
    print(f"[done] wrote style-sensitivity probe to {out_dir}", flush=True)
    print("[go/no-go] style has a real B-detection job IF: auroc_stylesens or auroc_combined > auroc_margin "
          "(beats plain confidence), AND stylesens_swap_mean > stylesens_nonswap_mean (flags swap where covariate "
          "distance failed), AND style_gt_rand_specificity > 0 (frame-specific, not any push). Else style is done.",
          flush=True)


if __name__ == "__main__":
    main()
