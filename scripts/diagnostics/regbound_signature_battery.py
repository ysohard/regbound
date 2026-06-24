#!/usr/bin/env python3
"""Registration-bound signature battery (E1-E4) for P300 / SSVEP, paradigm-general.

For each dataset emits, in the SAME schema as the MI probes (so regbound_kcurve_fit.py works):
  results/diagnostics/regbound/<dataset>/registration_summary.csv   E1 floor + E2 oracle RA + E3 single-trial
  results/diagnostics/regbound/<dataset>/registration_kcurve_summary.csv   E3 k-curve (recovery vs k)
  results/diagnostics/regbound/<dataset>/registration_results.csv   per-subject rows (+ E4 covariate distance / swap)

Reuses ALL registration math (recenter / single-trial shrinkage / k-trial reference / tangent+LDA /
swap_margin / SubjectGeometry) from the validated MI probes. The ONLY paradigm-specific pieces are the
covariance representation and balanced scoring:
  * P300  : pyriemann ERPCovariances, prototypes fit on SOURCE labels only, applied to all (zero-shot clean,
            fold-dependent); imbalanced -> balanced accuracy, uniform-prior LDA.
  * SSVEP : filterbank spatial covariance (band-pass at each stimulus frequency, concatenate, lwf cov),
            unsupervised -> prebuilt per subject once; balanced classes -> balanced accuracy == raw.

Strict zero-shot: references (prior_mean, ERP prototypes, k-trial mean) are SOURCE functions or label-free
target-only second-order stats. Oracle RA and k>1 are CEILING / protocol controls, flagged not-strict.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import (  # noqa: E402
    ensure_dir,
    riemannian_distance,
    spd_invsqrt,
    tangent_features,
    write_csv,
)
from scripts.diagnostics.mcid_channel_invariance_probe import swap_margin  # noqa: E402

ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
K_GRID = [1, 2, 5, 10, 20, 50, -1]  # -1 == all (oracle)
REPEATS = 5

# Subjects to exclude per dataset (amplitude outliers confirmed by visual inspection).
EXCLUDED_SUBJECTS: dict[str, frozenset] = {
    "BNCI2015_003": frozenset({3, 4}),  # S3=821k μV, S4=122k μV — rest <150 μV
}


ALIGN = "ra"  # set in main(); "ra"=log-Euclidean mean reference (default), "ea"=Euclidean Alignment


def _mean(covs: np.ndarray) -> np.ndarray:
    """Reference barycenter for alignment, switched by module-global ALIGN.
    ALIGN='ra' (default): log-Euclidean barycenter -- one-shot (no affine-invariant fixed-point
      iteration), stable and fast at the high dimensions of the SSVEP filterbank (96-d) and P300 ERP
      (48-d) covariances. RA recentering by this reference is the log-Euclidean alignment variant.
    ALIGN='ea': Euclidean (arithmetic) mean -- Euclidean Alignment (He & Wu 2020). Sum of SPD is SPD so
      spd_invsqrt is valid; coincides with the log-Euclidean mean for a single matrix (so EA==RA at k=1)."""
    covs = np.asarray(covs)
    if ALIGN == "ea":
        return covs.mean(axis=0)
    from pyriemann.utils.mean import mean_logeuclid
    return mean_logeuclid(covs)


class FastGeometry:
    """Same interface as SubjectGeometry (covs/labels/mean/canon/class_means) but log-Euclidean means."""

    def __init__(self, covs: np.ndarray, labels: np.ndarray) -> None:
        self.covs = covs
        self.labels = labels
        self.mean = _mean(covs)
        self.invsqrt_mean = spd_invsqrt(self.mean)
        self.canon = np.einsum("ij,njk,kl->nil", self.invsqrt_mean, covs, self.invsqrt_mean)
        self.class_means = {int(k): _mean(covs[labels == k]) for k in np.unique(labels)}
        # Precompute tangent features at identity for canon (cached across LOSO folds for MI/SSVEP).
        # tangent_features is imported at module level; calling here avoids 10k+ log maps per fold.
        self.canon_feat = tangent_features(self.canon, np.eye(covs.shape[-1]))


# ---------------------------------------------------------------- covariance representations
def _bandpass(X: np.ndarray, sfreq: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    b, a = butter(order, [lo / (sfreq / 2), hi / (sfreq / 2)], btype="band")
    return filtfilt(b, a, X, axis=-1)


def _lwf_cov(sig: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance of one (D, T) signal -> (D, D) SPD."""
    from sklearn.covariance import ledoit_wolf
    c, _ = ledoit_wolf(sig.T)
    return c


def filterbank_covs(X: np.ndarray, sfreq: float, freqs: list[float], harmonics: int = 1,
                    bw: float = 1.0) -> np.ndarray:
    """SSVEP: band-pass at each stimulus frequency (+harmonics), concatenate channels, lwf covariance."""
    n, C, T = X.shape
    bands = []
    for f in freqs:
        for h in range(1, harmonics + 1):
            fc = f * h
            if fc + bw < sfreq / 2:
                bands.append((fc - bw, fc + bw))
    covs = np.empty((n, C * len(bands), C * len(bands)))
    filtered = [_bandpass(X, sfreq, lo, hi) for (lo, hi) in bands]  # each (n, C, T)
    for i in range(n):
        stacked = np.concatenate([fb[i] for fb in filtered], axis=0)  # (C*nbands, T)
        covs[i] = _lwf_cov(stacked)
    return covs


def mi_covs(X: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    """MI: single broadband (fmin-fmax) bandpass + per-trial LWF covariance. Label-free."""
    Xf = _bandpass(X, sfreq, fmin, fmax)
    return np.array([_lwf_cov(Xf[i]) for i in range(len(Xf))])


def erp_covs_zeroshot(epochs: dict[int, np.ndarray], labels: dict[int, np.ndarray],
                      sources: list[int], target: int) -> dict[int, np.ndarray]:
    """P300: fit ERPCovariances prototypes on SOURCE labels only, transform every subject (incl target)."""
    from pyriemann.estimation import ERPCovariances
    Xs = np.concatenate([epochs[s] for s in sources], axis=0)
    ys = np.concatenate([labels[s] for s in sources], axis=0)
    erp = ERPCovariances(estimator="lwf").fit(Xs, ys)
    return {s: erp.transform(epochs[s]) for s in sources + [target]}


# ---------------------------------------------------------------- evaluation (balanced scoring)
def _bacc(lda: LinearDiscriminantAnalysis, feat: np.ndarray, y: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, lda.predict(feat)))


def recenter(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    inv = spd_invsqrt(reference)
    return np.einsum("ij,njk,kl->nil", inv, covs, inv)


def single_trial_register(covs: np.ndarray, prior_mean: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(covs)
    for i, c in enumerate(covs):
        ref = (1.0 - alpha) * prior_mean + alpha * c
        inv = spd_invsqrt(ref)
        out[i] = inv @ c @ inv
    return out


def _kshot_ref(covs: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """A1: label-free k-trial reference covariance (no y parameter — strict zero-shot guard)."""
    idx = rng.choice(len(covs), k, replace=False)
    return _mean(covs[idx])


def _lda(feat: np.ndarray, y: np.ndarray, uniform_prior: bool) -> LinearDiscriminantAnalysis:
    classes = np.unique(y)
    priors = np.full(len(classes), 1.0 / len(classes)) if uniform_prior else None
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=priors).fit(feat, y)


def evaluate_target(geometry: dict[int, SubjectGeometry], target: int, classes: list[int],
                    seed: int, uniform_prior: bool) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    dim = geometry[target].covs.shape[-1]
    eye = np.eye(dim)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    covs, y = geometry[target].covs, geometry[target].labels

    # E1 floor: source tangent-LDA wrt source Riemannian mean, applied to target
    prior_mean = _mean(np.asarray([geometry[s].mean for s in sources]))
    base_feat = tangent_features(np.concatenate([geometry[s].covs for s in sources], axis=0), prior_mean)
    lda_base = _lda(base_feat, source_y, uniform_prior)
    baseline_acc = _bacc(lda_base, tangent_features(covs, prior_mean), y)

    # registered-source LDA (each source whitened by own mean) -> used for all RA evals
    # canon_feat already has the tangent log at eye precomputed; just stack across sources.
    reg_feat = np.vstack([geometry[s].canon_feat for s in sources])
    lda_reg = _lda(reg_feat, source_y, uniform_prior)

    # E2 oracle RA (target whitened by its OWN mean; ceiling, non-strict)
    oracle_acc = _bacc(lda_reg, tangent_features(geometry[target].canon, eye), y)

    # E3 single-trial (strict zero-shot, alpha sweep)
    single = {a: _bacc(lda_reg, tangent_features(single_trial_register(covs, prior_mean, a), eye), y)
              for a in ALPHA_GRID}
    best_alpha = max(single, key=single.get)

    # E3 k-curve (k unlabeled target trials -> Riemannian-mean reference; k>1 non-strict)
    rng = np.random.default_rng(seed + target)
    k_acc: dict[str, float] = {}
    n = len(covs)
    for k in K_GRID:
        is_oracle = k < 0 or k >= n
        if is_oracle:
            ref = _mean(covs)
            oracle_val = _bacc(lda_reg, tangent_features(recenter(covs, ref), eye), y)
            k_acc["all"] = oracle_val
            if k >= n > 0:
                k_acc[str(k)] = oracle_val  # not enough trials: fall back to oracle
        else:
            # A1: label-free reference — _kshot_ref takes no y argument
            accs = [_bacc(lda_reg, tangent_features(recenter(covs, _kshot_ref(covs, k, rng)), eye), y)
                    for _ in range(REPEATS)]
            k_acc[str(k)] = float(np.mean(accs))

    # E4 A/B signals
    covariate_dist = float(riemannian_distance(geometry[target].mean, prior_mean))
    margin = swap_margin(geometry, target, sources, classes) if len(classes) == 2 else float("nan")

    row = {
        "subject": target, "n_target": int(len(y)),
        "baseline_acc": round(baseline_acc, 6),
        "oracle_reg_acc": round(oracle_acc, 6),
        "oracle_gain": round(oracle_acc - baseline_acc, 6),
        "best_singletrial_acc": round(single[best_alpha], 6),
        "best_alpha": best_alpha,
        "singletrial_gain": round(single[best_alpha] - baseline_acc, 6),
        "covariate_dist": round(covariate_dist, 6),
        "swap_margin": round(float(margin), 6) if np.isfinite(margin) else "",
        "is_swap": int(margin > 0) if np.isfinite(margin) else "",
    }
    for k in K_GRID:
        row[f"acc_k{k if k > 0 else 'all'}"] = round(k_acc["all" if k < 0 else str(k)], 6)
    return row


# ---------------------------------------------------------------- summaries (reuse MI schema)
def summarize_registration(dataset: str, rows: list[dict]) -> dict:
    base = np.asarray([r["baseline_acc"] for r in rows], float)
    oracle = np.asarray([r["oracle_reg_acc"] for r in rows], float)
    single = np.asarray([r["best_singletrial_acc"] for r in rows], float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    og, sg = float(np.mean(oracle - base)), float(np.mean(single - base))
    return {
        "dataset": dataset, "n_subjects": len(rows),
        "baseline_mean": round(float(base.mean()), 6),
        "oracle_reg_mean": round(float(oracle.mean()), 6),
        "singletrial_mean": round(float(single.mean()), 6),
        "oracle_mean_gain": round(og, 6),
        "singletrial_mean_gain": round(sg, 6),
        "ceiling_recovery_frac": round(sg / og, 6) if abs(og) > 1e-9 else "",
        "baseline_worst": round(float(base.min()), 6),
        "oracle_reg_worst": round(float(oracle.min()), 6),
        "n_swap": int(swap.sum()),
    }


def summarize_kcurve(dataset: str, rows: list[dict]) -> list[dict]:
    base = np.asarray([r["baseline_acc"] for r in rows], float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], bool)
    nonswap = ~swap
    oracle = np.asarray([r["acc_kall"] for r in rows], float)
    out = []
    for k in K_GRID:
        key = f"acc_k{k if k > 0 else 'all'}"
        acc_k = np.asarray([r[key] for r in rows], float)
        d_all = float(np.mean(oracle - base))
        f_all = float(np.mean(acc_k - base)) / d_all if abs(d_all) > 1e-9 else float("nan")
        if np.any(nonswap):
            d_ns = float(np.mean(oracle[nonswap] - base[nonswap]))
            f_ns = float(np.mean(acc_k[nonswap] - base[nonswap])) / d_ns if abs(d_ns) > 1e-9 else float("nan")
        else:
            f_ns = float("nan")
        out.append({
            "dataset": dataset, "k": "all" if k < 0 else k,
            "mean_acc": round(float(acc_k.mean()), 6),
            "mean_acc_nonswap": round(float(acc_k[nonswap].mean()), 6) if np.any(nonswap) else "",
            "mean_gain": round(float(np.mean(acc_k - base)), 6),
            "recovery_frac": round(f_all, 6) if np.isfinite(f_all) else "",
            "recovery_frac_nonswap": round(f_ns, 6) if np.isfinite(f_ns) else "",
            "baseline_mean": round(float(base.mean()), 6),
        })
    return out


# ---------------------------------------------------------------- data loading
def load_paradigm(dataset: str, data_root: Path):
    d = data_root / "data" / dataset
    X = np.load(d / "X.npy", mmap_mode="r")
    labels_raw = np.load(d / "labels.npy", allow_pickle=True)
    subjects = np.load(d / "subjects.npy")
    meta = json.loads((d / "meta.json").read_text())
    classes_str = sorted(np.unique(labels_raw).tolist())
    enc = {c: i for i, c in enumerate(classes_str)}
    y = np.asarray([enc[c] for c in labels_raw], dtype=int)
    return np.asarray(X), y, subjects, meta, list(range(len(classes_str)))


def build_geometry(dataset, X, y, subjects, meta, sources, target):
    """Return {subject: FastGeometry}. SSVEP/MI prebuilt-once-compatible; P300 fold-dependent."""
    subj_ids = sorted(np.unique(subjects).tolist())
    paradigm = meta["paradigm"]
    if paradigm == "SSVEP":
        # freqs key: handle both "freqs" and "freqs_hz" (MAMEM3 uses the latter)
        freqs = meta.get("freqs", meta.get("freqs_hz"))
        geom = {}
        for s in subj_ids:
            m = subjects == s
            covs = filterbank_covs(X[m], meta["sfreq"], freqs)
            geom[s] = FastGeometry(covs, y[m])
        return geom
    if paradigm in ("MotorImagery", "MI"):
        # Broadband bandpass + LWF covariance; label-free, prebuilt-once-compatible.
        fmin, fmax = meta.get("fmin", 8.0), meta.get("fmax", 32.0)
        geom = {}
        for s in subj_ids:
            m = subjects == s
            covs = mi_covs(X[m], meta["sfreq"], fmin, fmax)
            geom[s] = FastGeometry(covs, y[m])
        return geom
    # P300: source-fit ERP prototypes, transform all (fold-dependent, cannot prebuilt)
    epochs = {s: X[subjects == s] for s in subj_ids}
    labs = {s: y[subjects == s] for s in subj_ids}
    covs_by_subj = erp_covs_zeroshot(epochs, labs, sources, target)
    return {s: FastGeometry(covs_by_subj[s], labs[s]) for s in subj_ids}


def main() -> None:
    p = argparse.ArgumentParser(description="Registration-bound signature battery (E1-E4) for P300/SSVEP.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--subjects", default=None, help="Optional target subset for smoke (still uses all as sources).")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--align", choices=["ra", "ea"], default="ra",
                   help="Reference estimator: ra=log-Euclidean mean (default, byte-identical to prior runs), "
                        "ea=Euclidean Alignment (He & Wu 2020). Both label-free (A1 guard intact).")
    args = p.parse_args()

    global ALIGN
    ALIGN = args.align

    data_root = Path(args.data_root).resolve()
    X, y, subjects, meta, classes = load_paradigm(args.dataset, data_root)
    uniform_prior = meta["paradigm"] == "P300"
    if args.dataset in EXCLUDED_SUBJECTS:
        excl = EXCLUDED_SUBJECTS[args.dataset]
        mask = ~np.isin(subjects, list(excl))
        X, y, subjects = np.asarray(X)[mask], y[mask], subjects[mask]
        print(f"[battery] excluded subjects {sorted(excl)} from {args.dataset} (amplitude outliers)", flush=True)
    subj_ids = sorted(np.unique(subjects).tolist())
    targets = [int(s) for s in args.subjects.split(",")] if args.subjects else subj_ids
    print(f"[battery] {args.dataset} paradigm={meta['paradigm']} subjects={len(subj_ids)} "
          f"classes={len(classes)} uniform_prior={uniform_prior} align={ALIGN}", flush=True)

    # SSVEP/MI: covariances are label-free → build once and reuse; P300: rebuild per fold.
    prebuilt = None
    if meta["paradigm"] in ("SSVEP", "MotorImagery", "MI"):
        prebuilt = build_geometry(args.dataset, X, y, subjects, meta, subj_ids, subj_ids[0])

    rows = []
    for target in targets:
        sources = [s for s in subj_ids if s != target]
        geom = prebuilt if prebuilt is not None else build_geometry(args.dataset, X, y, subjects, meta, sources, target)
        row = evaluate_target(geom, target, classes, args.seed, uniform_prior)
        row["dataset"] = args.dataset
        rows.append(row)
        print(f"[probe] {args.dataset}-s{target}: floor={row['baseline_acc']:.3f} "
              f"oracle={row['oracle_reg_acc']:.3f} (+{row['oracle_gain']:+.3f}) "
              f"single={row['best_singletrial_acc']:.3f} k10={row['acc_k10']:.3f} "
              f"dist={row['covariate_dist']:.2f} swap={row['is_swap']}", flush=True)

    sub = "regbound" if ALIGN == "ra" else "regbound_ea"
    out_dir = Path(args.results_dir) / "diagnostics" / sub / args.dataset
    ensure_dir(out_dir)
    write_csv(out_dir / "registration_results.csv", rows)
    write_csv(out_dir / "registration_summary.csv", [summarize_registration(args.dataset, rows)])
    write_csv(out_dir / "registration_kcurve_summary.csv", summarize_kcurve(args.dataset, rows))
    print(f"[summary] {summarize_registration(args.dataset, rows)}", flush=True)
    print(f"[done] wrote battery to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
