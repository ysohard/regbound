#!/usr/bin/env python3
"""CovStyle go/no-go: does covariance-transport style augmentation help zero-shot,
   and is covariate manifold-distance a valid abstention signal? (tangent+LDA proxy)

Why this probe (and how it differs from the already-falsified Probe-1).
-----------------------------------------------------------------------
Probe-1 (`mcid_channel_invariance_probe.py`) augmented each source mechanism by
re-measuring it through the EXISTING source-subject frames {M_t} -- i.e. transport
*interpolated* inside the observed source frame hull. That was FALSIFIED
(mean_gain ~= 0, swap unfixed). So we do NOT re-run interpolation; we test the three
levers Probe-1 never touched, which are exactly the user's design proposal:

  (b1) OUTWARD EXTRAPOLATION (beta > 1): synthesize subject frames BEYOND the source
       hull along the between-subject manifold, to cover targets that sit outside it
       ("push worst-subject to the source-manifold-explainable ceiling"). beta = 1.0 is
       included only as a Probe-1 anchor (should reproduce the ~null).
  (b2) MANIFOLD vs RANDOM directions: extrapolate along the top-r PCA directions of the
       source between-subject frame variation, vs random symmetric directions of matched
       norm (the critical control: win must be on the *between-subject* axis, not any low
       rank).
  (c)  ABSTENTION VALIDITY: for each target, covariate manifold-distance = log-Euclidean
       residual of logm(R_target) off the source frame subspace. We check whether this
       distance (i) predicts unrecoverable error and (ii) actually flags SWAP subjects.
       If swap subjects sit INSIDE the manifold (small distance), covariate-distance
       abstention is BLIND to posterior flip (failure mode B) -- a decisive caveat.

Frame synthesis (train-time, source-only -> strict zero-shot):
    canon_i = M_s^-1/2 C_i M_s^-1/2                      # source-s mechanism, channel removed
    G       = expm( Lbar + beta * sigma_j * eps * V_j )  # synthetic frame on the manifold
    C_aug   = G^1/2 canon_i G^1/2                         # same mechanism through frame G
where Lbar = mean_s logm(M_s), {V_j} = top-r PCA dirs of {logm(M_s) - Lbar}, sigma_j the
between-subject spread along V_j, eps in {-1,+1}. Training one LDA on the union over
(j, eps) at a given beta forces invariance to that extrapolated frame orbit. Linear
tangent proxy throughout (tangent_lda rho=0.95 with deep zero-shot). Target stats are
NEVER fit (oracle column uses target own-mean only as a ceiling reference, clearly labeled).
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
    spd_sqrt,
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


def _sym_eigfun(M: np.ndarray, fn) -> np.ndarray:
    """Apply a scalar function to a symmetric matrix via its eigen-decomposition."""
    w, V = np.linalg.eigh((M + M.T) * 0.5)
    return (V * fn(w)) @ V.T


def spd_logm(M: np.ndarray) -> np.ndarray:
    return _sym_eigfun(M, lambda w: np.log(np.clip(w, 1e-12, None)))


def sym_expm(M: np.ndarray) -> np.ndarray:
    return _sym_eigfun(M, np.exp)


def build_frame_manifold(geometry: dict[int, SubjectGeometry], sources: list[int], rank: int):
    """Log-Euclidean PCA of the source between-subject frame variation.

    Returns (Lbar, dirs, sigmas) where dirs[j] is a unit-Frobenius symmetric matrix and
    sigmas[j] the between-subject std along it. Strict source-only."""
    logs = np.asarray([spd_logm(geometry[s].mean) for s in sources])  # (S, C, C)
    Lbar = logs.mean(axis=0)
    D = (logs - Lbar).reshape(len(sources), -1)  # (S, C*C), vec is Frobenius-isometric
    # PCA via SVD of the centered deviations (already centered: mean over s of D is 0).
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    C = geometry[sources[0]].mean.shape[0]
    r = min(rank, Vt.shape[0])
    dirs = [Vt[j].reshape(C, C) for j in range(r)]
    dirs = [(d + d.T) * 0.5 for d in dirs]
    dirs = [d / (np.linalg.norm(d) + 1e-12) for d in dirs]
    sigmas = (S[:r] / np.sqrt(max(len(sources) - 1, 1))).tolist()  # std along each PC
    return Lbar, dirs, sigmas


def manifold_distance(geometry: dict[int, SubjectGeometry], target: int, Lbar, dirs) -> dict[str, float]:
    """Covariate distance of the target frame to the source frame subspace (log-Euclidean)."""
    Dt = (spd_logm(geometry[target].mean) - Lbar).reshape(-1)
    basis = np.asarray([d.reshape(-1) for d in dirs])  # (r, C*C), orthonormal-ish
    coef = basis @ Dt
    proj = coef @ basis
    resid = Dt - proj
    return {
        "manifold_dist": float(np.linalg.norm(resid)),       # OFF-manifold (out-of-hull) distance
        "inmanifold_norm": float(np.linalg.norm(proj)),       # how far ALONG the manifold
        "total_frame_norm": float(np.linalg.norm(Dt)),
    }


def augment_features(geometry, sources, dirs, sigmas, Lbar, beta, reference, rng=None, randomize=False):
    """Re-measure every source mechanism through the extrapolated frame orbit at factor beta."""
    C = geometry[sources[0]].mean.shape[0]
    if randomize:
        used = []
        for _ in dirs:
            g = rng.standard_normal((C, C))
            g = (g + g.T) * 0.5
            used.append(g / (np.linalg.norm(g) + 1e-12))
    else:
        used = dirs
    # Frames depend only on (j, eps), not on the trial -> precompute their sqrt once.
    sqrt_frames = []
    for v, sig in zip(used, sigmas):
        for eps in (-1.0, 1.0):
            G = sym_expm(Lbar + beta * sig * eps * v)
            sqrt_frames.append(spd_sqrt(G))
    aug_covs, aug_labels = [], []
    for s in sources:
        canon = geometry[s].canon
        for sq in sqrt_frames:
            aug_covs.append(np.einsum("ij,njk,kl->nil", sq, canon, sq))
            aug_labels.append(geometry[s].labels)
    feats = tangent_features(np.concatenate(aug_covs, axis=0), reference)
    return feats, np.concatenate(aug_labels, axis=0)


def evaluate_target(geometry, target, classes, betas, rank, seed) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    reference = riemannian_mean(np.asarray([geometry[s].mean for s in sources]))
    eye = np.eye(geometry[target].covs.shape[-1])

    source_covs = np.concatenate([geometry[s].covs for s in sources], axis=0)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    target_feat = tangent_features(geometry[target].covs, reference)
    target_y = geometry[target].labels

    # baseline: plain source tangent LDA -> target
    lda_base = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        tangent_features(source_covs, reference), source_y)
    baseline_acc = float(lda_base.score(target_feat, target_y))

    # oracle ceiling: target aligned to ITS OWN mean (cross-trial target stat; reference only)
    src_canon = np.concatenate([geometry[s].canon for s in sources], axis=0)
    lda_reg = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        tangent_features(src_canon, eye), source_y)
    oracle_acc = float(lda_reg.score(tangent_features(geometry[target].canon, eye), target_y))

    Lbar, dirs, sigmas = build_frame_manifold(geometry, sources, rank)
    rng = np.random.default_rng(seed + target)

    row: dict[str, Any] = {
        "subject": target,
        "baseline_acc": round(baseline_acc, 6),
        "oracle_reg_acc": round(oracle_acc, 6),
        "oracle_gain": round(oracle_acc - baseline_acc, 6),
        "n_target": int(len(target_y)),
    }
    # (b) extrapolation curve: manifold vs random, per beta
    for beta in betas:
        feat_m, y_m = augment_features(geometry, sources, dirs, sigmas, Lbar, beta, reference)
        acc_m = float(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                      .fit(feat_m, y_m).score(target_feat, target_y))
        feat_r, y_r = augment_features(geometry, sources, dirs, sigmas, Lbar, beta, reference,
                                       rng=rng, randomize=True)
        acc_r = float(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                      .fit(feat_r, y_r).score(target_feat, target_y))
        row[f"manif_b{beta}"] = round(acc_m, 6)
        row[f"rand_b{beta}"] = round(acc_r, 6)
        row[f"manif_gain_b{beta}"] = round(acc_m - baseline_acc, 6)
    # (c) abstention diagnostic
    row.update({k: round(v, 6) for k, v in manifold_distance(geometry, target, Lbar, dirs).items()})
    margin = swap_margin(geometry, target, sources, classes)
    row["swap_margin"] = round(margin, 6) if np.isfinite(margin) else ""
    row["is_swap"] = int(margin > 0) if np.isfinite(margin) else ""
    return row


def summarize(dataset, rows, betas) -> dict[str, Any]:
    base = np.asarray([r["baseline_acc"] for r in rows], float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    dist = np.asarray([r["manifold_dist"] for r in rows], float)
    out: dict[str, Any] = {
        "dataset": dataset,
        "n_subjects": len(rows),
        "baseline_mean": round(float(base.mean()), 6),
        "baseline_worst": round(float(base.min()), 6),
        "oracle_mean_gain": round(float(np.mean([r["oracle_gain"] for r in rows])), 6),
        "n_swap": int(swap.sum()),
    }
    # best extrapolation beta on the manifold axis (mean and worst), and its random control
    for beta in betas:
        m = np.asarray([r[f"manif_b{beta}"] for r in rows], float)
        rnd = np.asarray([r[f"rand_b{beta}"] for r in rows], float)
        out[f"manif_mean_gain_b{beta}"] = round(float(np.mean(m - base)), 6)
        out[f"manif_worst_b{beta}"] = round(float(m.min()), 6)
        out[f"rand_mean_gain_b{beta}"] = round(float(np.mean(rnd - base)), 6)
    # (c) does covariate manifold-distance separate swap from non-swap? does it predict error?
    if swap.any() and (~swap).any():
        out["dist_swap_mean"] = round(float(dist[swap].mean()), 6)
        out["dist_nonswap_mean"] = round(float(dist[~swap].mean()), 6)
    # rank corr(manifold_dist, baseline_acc): negative => far targets are harder (abstention valid for A)
    if len(rows) >= 3:
        from scipy.stats import spearmanr
        rho_acc, _ = spearmanr(dist, base)
        out["spearman_dist_vs_acc"] = round(float(rho_acc), 4)
        rho_orcl, _ = spearmanr(dist, [r["oracle_gain"] for r in rows])
        out["spearman_dist_vs_oraclegain"] = round(float(rho_orcl), 4)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="CovStyle tangent-space go/no-go: extrapolation augmentation + abstention validity.")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--subjects", default=None, help="Optional subject ids for a smoke run.")
    p.add_argument("--betas", default="1.0,1.5,2.0,3.0", help="Extrapolation factors (1.0 = Probe-1 anchor).")
    p.add_argument("--rank", type=int, default=3, help="Top-r between-subject manifold directions.")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "covstyle_probe"
    ensure_dir(out_dir)
    betas = [float(b) for b in parse_csv_list(args.betas)]
    subject_filter = parse_int_csv(args.subjects) if args.subjects else None

    all_rows, summary_rows = [], []
    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset}", flush=True)
        geometry = load_subject_geometry(dataset, data_root)
        classes = sorted({int(k) for s in geometry.values() for k in np.unique(s.labels)})
        targets = subject_filter if subject_filter is not None else sorted(geometry)
        rows = []
        for target in targets:
            row = evaluate_target(geometry, target, classes, betas, args.rank, args.seed)
            row["dataset"] = dataset
            rows.append(row)
            best_b = max(betas, key=lambda b: row[f"manif_b{b}"])
            print(f"[probe] {dataset}-s{target}: base={row['baseline_acc']:.3f} "
                  f"oracle=+{row['oracle_gain']:+.3f} best_manif(b{best_b})={row[f'manif_b{best_b}']:.3f} "
                  f"({row[f'manif_gain_b{best_b}']:+.3f}) dist={row['manifold_dist']:.3f} swap={row['is_swap']}",
                  flush=True)
        all_rows.extend(rows)
        summary = summarize(dataset, rows, betas)
        summary_rows.append(summary)
        print(f"[summary] {summary}", flush=True)

    write_csv(out_dir / "covstyle_results.csv", all_rows)
    write_csv(out_dir / "covstyle_summary.csv", summary_rows)
    print(f"[done] wrote covstyle probe to {out_dir}", flush=True)
    print("[go/no-go] (b) GO if some beta>1 gives manif_mean_gain > 0 AND manif_worst up, "
          "AND manifold >> random (between-subject axis wins). "
          "(c) abstention VALID for A if spearman_dist_vs_acc < 0; abstention BLIND to B if "
          "dist_swap_mean is NOT clearly > dist_nonswap_mean (swap sits inside the covariate manifold).",
          flush=True)


if __name__ == "__main__":
    main()
