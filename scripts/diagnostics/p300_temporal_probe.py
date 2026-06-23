#!/usr/bin/env python3
"""P300 temporal-frame registration probe.

Compares three accuracy points per LOSO fold:
  source_only     : classify target with SOURCE pooled ERP templates (zero-shot, no target data)
  oracle_temporal : classify target with TARGET oracle ERP templates (requires all labeled target)
  k-shot          : estimate templates from k labeled trials/class, sweep k

Temporal registration analog to spatial Riemannian Alignment (RA).
Key asymmetry: spatial RA reference can be estimated from UNLABELED trials;
temporal ERP templates require LABELED trials.

Reads : data/<dataset>/{X.npy, labels.npy, subjects.npy, meta.json}
Writes: results/diagnostics/regbound_temporal/<dataset>/
          registration_summary.csv      floor / oracle_temporal / oracle_gain / k1_acc
          kcurve_summary.csv            k vs mean balanced-acc
          per_subject.csv               per-subject detail + covariate_dist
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

K_GRID = [1, 2, 5, 10, 20, 50, 100, -1]   # -1 = all (oracle)
REPEATS = 10                                 # random draws per k

DATASETS = ["BNCI2014_009", "BNCI2015_003"]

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


def _balanced_acc(templates: dict[str, np.ndarray], X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Nearest-centroid balanced accuracy. templates: class_str -> centroid vector."""
    classes = sorted(templates.keys())
    centroids = np.stack([templates[c] for c in classes])   # (n_classes, D)
    feats = X_test.reshape(len(X_test), -1)                  # (N, ch*T)
    # L2 distance to each centroid
    dists = np.linalg.norm(feats[:, None, :] - centroids[None, :, :], axis=-1)  # (N, n_classes)
    preds = np.array([classes[i] for i in dists.argmin(axis=1)])
    return float(balanced_accuracy_score(y_test, preds))


def _oracle_templates(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Class-mean ERP templates from all labeled trials."""
    return {c: X[y == c].reshape(int((y == c).sum()), -1).mean(axis=0)
            for c in np.unique(y)}


def _kshot_templates(X: np.ndarray, y: np.ndarray, k: int, rng: np.random.Generator) -> dict[str, np.ndarray] | None:
    """Sample k trials per class; return None if any class has < k trials."""
    templates = {}
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < k:
            return None
        chosen = rng.choice(idx, size=k, replace=False)
        templates[c] = X[chosen].reshape(k, -1).mean(axis=0)
    return templates


def _covariate_dist(target_templates: dict, source_templates: dict) -> float:
    """L2 distance between oracle target templates and source templates (temporal frame distance)."""
    classes = sorted(target_templates.keys())
    diffs = [target_templates[c] - source_templates[c] for c in classes if c in source_templates]
    return float(np.mean([np.linalg.norm(d) for d in diffs])) if diffs else float("nan")


# ------------------------------------------------------------------ main loop
def run_dataset(dataset: str, data_root: Path, out_root: Path) -> None:
    data_dir = data_root / "data" / dataset
    X = np.load(data_dir / "X.npy")           # (N, ch, T) float32
    labels = np.load(data_dir / "labels.npy", allow_pickle=True).astype(str)
    subjects = np.load(data_dir / "subjects.npy")
    with open(data_dir / "meta.json") as f:
        meta = json.load(f)

    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset in EXCLUDED_SUBJECTS:
        excl = EXCLUDED_SUBJECTS[dataset]
        mask = ~np.isin(subjects, list(excl))
        X, labels, subjects = X[mask], labels[mask], subjects[mask]
        print(f"[temporal] excluded subjects {sorted(excl)} from {dataset} (amplitude outliers)", flush=True)

    subj_ids = sorted(set(subjects.tolist()))
    rng = np.random.default_rng(42)

    subj_rows, k_rows = [], []
    source_only_accs, oracle_accs = [], []

    for test_s in subj_ids:
        src_mask = subjects != test_s
        tgt_mask = subjects == test_s
        X_src, y_src = X[src_mask], labels[src_mask]
        X_tgt, y_tgt = X[tgt_mask], labels[tgt_mask]

        src_templates = _oracle_templates(X_src, y_src)
        tgt_oracle_templates = _oracle_templates(X_tgt, y_tgt)

        acc_source = _balanced_acc(src_templates, X_tgt, y_tgt)
        acc_oracle = _balanced_acc(tgt_oracle_templates, X_tgt, y_tgt)
        covar_dist = _covariate_dist(tgt_oracle_templates, src_templates)
        source_only_accs.append(acc_source)
        oracle_accs.append(acc_oracle)

        # k-shot curve: hold out k trials/class for template estimation, score on rest
        k_accs: dict[int, list[float]] = {}
        for k in K_GRID:
            if k == -1:
                k_accs[k] = [acc_oracle]
                continue
            trial_accs = []
            for _ in range(REPEATS):
                # sample k trials per class for adaptation
                tmpl = _kshot_templates(X_tgt, y_tgt, k, rng)
                if tmpl is None:
                    continue
                # evaluate on ALL target trials (consistent with oracle point)
                acc_k = _balanced_acc(tmpl, X_tgt, y_tgt)
                trial_accs.append(acc_k)
            if trial_accs:
                k_accs[k] = trial_accs

        # recovery fraction relative to oracle gain
        oracle_gain = acc_oracle - acc_source
        subj_rows.append({
            "subject": test_s,
            "source_only": round(acc_source, 4),
            "oracle_temporal": round(acc_oracle, 4),
            "oracle_gain": round(oracle_gain, 4),
            "covariate_dist": round(covar_dist, 4),
        })
        for k, accs in k_accs.items():
            mean_k = float(np.mean(accs))
            recovery = ((mean_k - acc_source) / oracle_gain) if abs(oracle_gain) > 1e-4 else float("nan")
            k_rows.append({
                "subject": test_s,
                "k": k if k != -1 else "all",
                "mean_acc": round(mean_k, 4),
                "recovery_frac": round(recovery, 4) if not np.isnan(recovery) else "",
            })

        print(f"  s{test_s:02d}: src={acc_source:.3f}  oracle={acc_oracle:.3f}  gain={oracle_gain:+.3f}  "
              f"k1={np.mean(k_accs.get(1, [float('nan')])):.3f}  dist={covar_dist:.3f}", flush=True)

    # Summary
    floor = float(np.mean(source_only_accs))
    oracle_mean = float(np.mean(oracle_accs))
    oracle_gain_mean = oracle_mean - floor
    # headroom-normalized gain
    headroom = max(1e-6, 1.0 - floor)
    oracle_gain_pct_headroom = oracle_gain_mean / headroom

    k1_vals = [r["mean_acc"] for r in k_rows if str(r["k"]) == "1"]
    k1_mean = round(float(np.mean(k1_vals)), 4) if k1_vals else ""

    summary_rows = [{
        "dataset": dataset,
        "paradigm": meta["paradigm"],
        "n_channels": meta["n_channels"],
        "n_subjects": len(subj_ids),
        "baseline_mean": round(floor, 4),
        "oracle_temporal_mean": round(oracle_mean, 4),
        "oracle_mean_gain": round(oracle_gain_mean, 4),
        "oracle_gain_pct_headroom": round(oracle_gain_pct_headroom, 4),
        "k1_mean_acc": k1_mean,
    }]

    _write_csv(out_dir / "registration_summary.csv", summary_rows)
    _write_csv(out_dir / "per_subject.csv", subj_rows)

    # k-curve: mean over subjects per k
    k_curve_rows = []
    for k in K_GRID:
        k_str = "all" if k == -1 else str(k)
        subset = [r for r in k_rows if str(r["k"]) == k_str]
        if not subset:
            continue
        mean_acc = float(np.mean([r["mean_acc"] for r in subset]))
        recov_vals = [r["recovery_frac"] for r in subset if r["recovery_frac"] != ""]
        mean_recov = float(np.mean([float(v) for v in recov_vals])) if recov_vals else float("nan")
        k_curve_rows.append({
            "k": k_str,
            "mean_acc": round(mean_acc, 4),
            "mean_recovery_frac": round(mean_recov, 4) if not np.isnan(mean_recov) else "",
        })
    _write_csv(out_dir / "kcurve_summary.csv", k_curve_rows)

    print(f"\n[{dataset}] floor={floor:.4f}  oracle_temporal={oracle_mean:.4f}  "
          f"oracle_gain={oracle_gain_mean:+.4f}  ({oracle_gain_pct_headroom*100:.1f}% headroom)")
    print(f"[{dataset}] k-curve:")
    for r in k_curve_rows:
        print(f"  k={r['k']:>4}: acc={r['mean_acc']:.4f}  recovery={r['mean_recovery_frac']}")


def main() -> None:
    p = argparse.ArgumentParser(description="P300 temporal registration probe (nearest-centroid ERP templates)")
    p.add_argument("--dataset", choices=DATASETS, default="BNCI2014_009")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--out-root", default=str(REPO_ROOT / "results/diagnostics/regbound_temporal"))
    args = p.parse_args()

    print(f"=== P300 temporal registration probe: {args.dataset} ===", flush=True)
    run_dataset(args.dataset, Path(args.data_root), Path(args.out_root))


if __name__ == "__main__":
    main()
