#!/usr/bin/env python3
"""P300 xDAWN-frame registration probe (E3).

Fills the INTERMEDIATE frame of the Figure-3 / Figure-1 dissociation, between:
  * spatial RA   -> regbound_signature_battery.py  (ERPcov + tangent-LDA, LABEL-FREE k)   [existing]
  * temporal     -> p300_temporal_probe.py         (raw ERP nearest-centroid, LABELED k)  [existing]

Pipeline (this probe):
  supervised xDAWN spatial filters fit on SOURCE labels only (zero-shot clean)
    -> special-form covariances (XdawnCovariances, nfilter=4)
    -> Riemannian Alignment recenter by the LABEL-FREE target barycenter
    -> MDM classifier (min Riemannian distance to class mean).
  k-shot = k LABELED target trials/class used to estimate the MDM class templates
  (the labeled-recovery analog of the temporal ERP templates).

Also emits a MATCHED plain-spatial-covariance + MDM control (`repr=spatialcov`: pyriemann
Covariances instead of XdawnCovariances, SAME classifier / SAME labeled-k / SAME RA recenter)
so the three-frame oracle-headroom comparison isolates FRAME as the only varying factor. The
battery's spatial RA uses tangent-LDA + label-free k, which is not apples-to-apples with MDM.

Strict zero-shot layering (handoff red line 2):
  - xDAWN filters use SOURCE labels; the RA barycenter is label-free on the target.
  - MDM class templates require TARGET labels -> this is deliberately the LABELED (calibration)
    tier: the scientific point is that the temporal/xDAWN frame needs labels while the spatial
    covariance frame is label-free recoverable. k=1 is the strict single-shot reference point.

Estimators are pyriemann (mean_riemann / MDM) -> the legacy `riemannian_mean` bug (TD1) is not
on this path.

Reads : data/<dataset>/{X.npy, labels.npy, subjects.npy, meta.json}
Writes: results/diagnostics/regbound_xdawn/<dataset>/<repr>/
          registration_summary.csv   floor / oracle / oracle_gain / oracle_gain_pct_headroom / k1
          kcurve_summary.csv         k vs mean balanced-acc + recovery, aggregated over seeds
          per_subject.csv            per-subject floor / oracle / gain
          kcurve_seeds.csv           per-seed per-k (cross-subject mean) for sign-flip stability
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[2]

from pyriemann.estimation import XdawnCovariances, Covariances  # noqa: E402
from pyriemann.classification import MDM  # noqa: E402
from pyriemann.utils.mean import mean_riemann  # noqa: E402
from pyriemann.utils.base import invsqrtm  # noqa: E402

K_GRID = [1, 2, 5, 10, 20, 50, 100, -1]   # -1 = all (oracle)
REPEATS = 3                                # random draws per (seed, k)
N_SEEDS = 7                                # for sign-flip stability (acceptance)
NFILTER = 4

DATASETS = ["BNCI2014_009", "BNCI2015_003"]
REPRS = ["spatialcov", "xdawn"]

# Subjects to exclude per dataset (amplitude outliers confirmed by visual inspection).
EXCLUDED_SUBJECTS: dict[str, frozenset] = {
    "BNCI2015_003": frozenset({3, 4}),  # S3=821k μV, S4=122k μV — rest <150 μV
}


# ------------------------------------------------------------------ helpers
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _recenter(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """RA recenter: G^{-1/2} C G^{-1/2}. ref is a label-free barycenter (zero-shot clean)."""
    p = invsqrtm(ref)
    return np.einsum("ij,njk,kl->nil", p, covs, p)


def _mdm_bacc(train_covs: np.ndarray, train_y: np.ndarray,
              test_covs: np.ndarray, test_y: np.ndarray) -> float:
    """Fit MDM class templates on train, balanced-accuracy on test (Riemannian min-distance)."""
    mdm = MDM(metric="riemann").fit(train_covs, train_y)
    return float(balanced_accuracy_score(test_y, mdm.predict(test_covs)))


def _kshot_idx(y: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray | None:
    """Indices of k LABELED trials per class; None if any class has < k trials."""
    chosen = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < k:
            return None
        chosen.append(rng.choice(idx, size=k, replace=False))
    return np.concatenate(chosen)


def _build_covs(repr_: str, X_src: np.ndarray, y_src: np.ndarray,
                epochs: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Fit the representation on SOURCE labels only (zero-shot), transform every subject."""
    if repr_ == "xdawn":
        est = XdawnCovariances(nfilter=NFILTER, estimator="lwf").fit(X_src, y_src)
    else:  # spatialcov: plain per-trial covariance, label-free (fit is a no-op on labels)
        est = Covariances(estimator="lwf")
    return {s: est.transform(epochs[s]) for s in epochs}


# ------------------------------------------------------------------ main loop
def run_dataset(dataset: str, repr_: str, data_root: Path, out_root: Path,
                targets: list[int] | None = None, n_seeds: int = N_SEEDS,
                repeats: int = REPEATS, write: bool = True) -> None:
    data_dir = data_root / "data" / dataset
    X = np.load(data_dir / "X.npy")           # (N, ch, T) float32
    labels = np.load(data_dir / "labels.npy", allow_pickle=True).astype(str)
    subjects = np.load(data_dir / "subjects.npy")
    with open(data_dir / "meta.json") as f:
        meta = json.load(f)

    out_dir = out_root / dataset / repr_
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset in EXCLUDED_SUBJECTS:
        excl = EXCLUDED_SUBJECTS[dataset]
        mask = ~np.isin(subjects, list(excl))
        X, labels, subjects = X[mask], labels[mask], subjects[mask]
        print(f"[xdawn] excluded subjects {sorted(excl)} from {dataset} (amplitude outliers)", flush=True)

    subj_ids = sorted(set(subjects.tolist()))
    fold_targets = targets if targets is not None else subj_ids
    print(f"=== {dataset} repr={repr_} subjects={len(subj_ids)} targets={len(fold_targets)} "
          f"nfilter={NFILTER} seeds={n_seeds} repeats={repeats} write={write} ===", flush=True)

    subj_rows: list[dict] = []
    # per (subject, k) -> list over seeds of (mean over REPEATS) balanced-acc
    kshot_by_subj: dict[int, dict[str, list[float]]] = {}
    source_only_accs, oracle_accs = [], []

    for test_s in fold_targets:
        sources = [s for s in subj_ids if s != test_s]
        src_mask = np.isin(subjects, sources)
        X_src, y_src = X[src_mask], labels[src_mask]
        epochs = {s: X[subjects == s] for s in subj_ids}

        covs_by_subj = _build_covs(repr_, X_src, y_src, epochs)

        # RA recenter every subject by its OWN label-free barycenter
        recentered = {s: _recenter(covs_by_subj[s], mean_riemann(covs_by_subj[s]))
                      for s in subj_ids}

        src_covs = np.concatenate([recentered[s] for s in sources], axis=0)
        src_y = np.concatenate([labels[subjects == s] for s in sources], axis=0)
        tgt_covs = recentered[test_s]
        tgt_y = labels[subjects == test_s]

        acc_source = _mdm_bacc(src_covs, src_y, tgt_covs, tgt_y)          # floor (source templates)
        acc_oracle = _mdm_bacc(tgt_covs, tgt_y, tgt_covs, tgt_y)          # ceiling (target templates)
        source_only_accs.append(acc_source)
        oracle_accs.append(acc_oracle)
        oracle_gain = acc_oracle - acc_source

        kshot_by_subj[test_s] = {}
        for k in K_GRID:
            k_str = "all" if k == -1 else str(k)
            if k == -1:
                kshot_by_subj[test_s][k_str] = [acc_oracle] * n_seeds
                continue
            seed_means: list[float] = []
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed * 100003 + test_s)
                draws = []
                for _ in range(repeats):
                    idx = _kshot_idx(tgt_y, k, rng)
                    if idx is None:
                        break
                    draws.append(_mdm_bacc(tgt_covs[idx], tgt_y[idx], tgt_covs, tgt_y))
                if draws:
                    seed_means.append(float(np.mean(draws)))
            if seed_means:
                kshot_by_subj[test_s][k_str] = seed_means

        subj_rows.append({
            "subject": test_s,
            "source_only": round(acc_source, 4),
            "oracle": round(acc_oracle, 4),
            "oracle_gain": round(oracle_gain, 4),
        })
        k1m = np.mean(kshot_by_subj[test_s].get("1", [float("nan")]))
        print(f"  s{test_s:02d}: floor={acc_source:.3f}  oracle={acc_oracle:.3f}  "
              f"gain={oracle_gain:+.3f}  k1={k1m:.3f}", flush=True)

    # ---- summaries
    floor = float(np.mean(source_only_accs))
    oracle_mean = float(np.mean(oracle_accs))
    oracle_gain_mean = oracle_mean - floor
    headroom = max(1e-6, 1.0 - floor)
    oracle_gain_pct_headroom = oracle_gain_mean / headroom

    # k-curve aggregated over subjects AND seeds (+ per-seed for sign-flip stability)
    k_curve_rows, seed_rows = [], []
    for k in K_GRID:
        k_str = "all" if k == -1 else str(k)
        # cross-subject mean of (per-subject mean over seeds)
        subj_means = [float(np.mean(kshot_by_subj[s][k_str]))
                      for s in fold_targets if k_str in kshot_by_subj[s]]
        if not subj_means:
            continue
        mean_acc = float(np.mean(subj_means))
        recovery = ((mean_acc - floor) / oracle_gain_mean) if abs(oracle_gain_mean) > 1e-4 else float("nan")
        k_curve_rows.append({
            "dataset": dataset, "repr": repr_, "k": k_str,
            "mean_acc": round(mean_acc, 4),
            "mean_recovery_frac": round(recovery, 4) if not np.isnan(recovery) else "",
        })
        # per-seed cross-subject mean (sign-flip stability)
        for seed in range(n_seeds):
            per_subj = [kshot_by_subj[s][k_str][seed]
                        for s in fold_targets if k_str in kshot_by_subj[s]
                        and len(kshot_by_subj[s][k_str]) > seed]
            if not per_subj:
                continue
            acc_seed = float(np.mean(per_subj))
            rec_seed = ((acc_seed - floor) / oracle_gain_mean) if abs(oracle_gain_mean) > 1e-4 else float("nan")
            seed_rows.append({
                "dataset": dataset, "repr": repr_, "k": k_str, "seed": seed,
                "mean_acc": round(acc_seed, 4),
                "recovery_frac": round(rec_seed, 4) if not np.isnan(rec_seed) else "",
            })

    k1_vals = [r["mean_acc"] for r in k_curve_rows if r["k"] == "1"]
    summary_rows = [{
        "dataset": dataset, "repr": repr_,
        "paradigm": meta["paradigm"], "n_channels": meta["n_channels"],
        "n_subjects": len(subj_ids), "nfilter": NFILTER,
        "baseline_mean": round(floor, 4),
        "oracle_mean": round(oracle_mean, 4),
        "oracle_mean_gain": round(oracle_gain_mean, 4),
        "oracle_gain_pct_headroom": round(oracle_gain_pct_headroom, 4),
        "k1_mean_acc": round(k1_vals[0], 4) if k1_vals else "",
    }]

    if write:
        _write_csv(out_dir / "registration_summary.csv", summary_rows)
        _write_csv(out_dir / "per_subject.csv", subj_rows)
        _write_csv(out_dir / "kcurve_summary.csv", k_curve_rows)
        _write_csv(out_dir / "kcurve_seeds.csv", seed_rows)

    print(f"\n[{dataset}/{repr_}] floor={floor:.4f}  oracle={oracle_mean:.4f}  "
          f"oracle_gain={oracle_gain_mean:+.4f}  ({oracle_gain_pct_headroom*100:.1f}% headroom)")
    for r in k_curve_rows:
        print(f"  k={r['k']:>4}: acc={r['mean_acc']:.4f}  recovery={r['mean_recovery_frac']}")
    # sign-flip stability at k=1
    k1_seed = [r["recovery_frac"] for r in seed_rows if r["k"] == "1" and r["recovery_frac"] != ""]
    if k1_seed:
        signs = {np.sign(v) for v in k1_seed}
        print(f"[{dataset}/{repr_}] k=1 recovery over {len(k1_seed)} seeds: "
              f"min={min(k1_seed):+.3f} max={max(k1_seed):+.3f} sign_stable={len(signs) == 1}")


def main() -> None:
    p = argparse.ArgumentParser(description="P300 xDAWN-frame registration probe (E3)")
    p.add_argument("--dataset", choices=DATASETS, default=None,
                   help="default: both datasets")
    p.add_argument("--repr", dest="reprs", choices=REPRS, default=None,
                   help="default: both spatialcov and xdawn")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--out-root", default=str(REPO_ROOT / "results/diagnostics/regbound_xdawn"))
    p.add_argument("--subjects", default=None,
                   help="comma list of target folds (smoke); default all")
    p.add_argument("--n-seeds", type=int, default=N_SEEDS)
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--no-write", action="store_true", help="smoke: skip writing CSVs")
    args = p.parse_args()

    datasets = [args.dataset] if args.dataset else DATASETS
    reprs = [args.reprs] if args.reprs else REPRS
    targets = [int(s) for s in args.subjects.split(",")] if args.subjects else None
    for ds in datasets:
        for rp in reprs:
            run_dataset(ds, rp, Path(args.data_root), Path(args.out_root),
                        targets=targets, n_seeds=args.n_seeds, repeats=args.repeats,
                        write=not args.no_write)


if __name__ == "__main__":
    main()
