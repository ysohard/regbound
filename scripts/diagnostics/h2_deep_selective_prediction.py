#!/usr/bin/env python3
"""H2 main-line step 1: selective prediction on the REAL deep zero-shot model.

Probe-2 (mcid_ceiling_calibration_probe.py) established on the linear tangent
proxy that trial-level calibrated abstention works, but (a) the generative head
lost to plain softmax and (b) per-subject mean confidence did NOT predict which
subjects are recoverable. The proxy's rho=0.95 was validated for accuracy
*ranking*, never for confidence quality -- and deep softmax is famously
overconfident. So the decisive questions must be re-asked on the actual
DBConformer zero-shot outputs:

1. Does the deep model's own probability confidence separate correct from wrong
   target trials?                         -> AUROC(correct vs conf), per signal.
2. Does abstaining buy accuracy?          -> selective accuracy vs coverage, AURC.
3. Does a SOURCE-calibrated operating point transfer to the unseen target?
   -> leave-one-subject-out calibration of the coverage threshold.
4. Can per-subject mean confidence flag unrecoverable subjects?
   -> Spearman(per-subject mean conf, per-subject accuracy).

Input: the per-trial dumps written by scripts/DBConformer_LOSO_ZeroShot.py
--dump-outputs (results/h2_zeroshot_dumps/<dataset>/<backbone>_S<idt>_seed<s>.npz,
each with probs[N,C] and labels[N]). Strict zero-shot: confidence is per-trial
from the source-trained model; cross-subject aggregation is used only to
calibrate a threshold / report ceilings, never to adapt a prediction.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import ensure_dir, write_csv  # noqa: E402

SIGNALS = ["softmax", "margin", "neg_entropy"]
COVERAGE_GRID = np.round(np.arange(0.1, 1.0001, 0.05), 4)
CAL_COVERAGE = 0.6


def confidence_signals(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Probability-only confidence signals (no features needed)."""
    p = np.clip(probs, 1e-12, 1.0)
    sorted_p = np.sort(p, axis=1)
    softmax = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    neg_entropy = np.sum(p * np.log(p), axis=1)  # = -entropy; higher == more certain
    return {"softmax": softmax, "margin": margin, "neg_entropy": neg_entropy}


def selective_accuracy(conf: np.ndarray, correct: np.ndarray, coverage: float) -> tuple[float, float]:
    n = len(conf)
    k = max(1, int(round(coverage * n)))
    keep = np.argsort(conf)[::-1][:k]
    return float(np.mean(correct[keep])), k / n


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    risks = [1.0 - selective_accuracy(conf, correct, c)[0] for c in COVERAGE_GRID]
    return float(np.mean(risks))


def calibration_transfer(subj: np.ndarray, conf: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """LOSO over subjects: calibrate the coverage threshold on the other subjects,
    apply it to the held-out subject. Tests that a source-side operating point
    transfers to an unseen subject without touching that subject's labels."""
    sel_accs, covs = [], []
    for s in np.unique(subj):
        is_s = subj == s
        thr = float(np.quantile(conf[~is_s], 1.0 - CAL_COVERAGE))
        keep = is_s & (conf >= thr)
        if np.sum(keep) == 0:
            continue
        sel_accs.append(float(np.mean(correct[keep])))
        covs.append(float(np.sum(keep) / np.sum(is_s)))
    oracle = selective_accuracy(conf, correct, CAL_COVERAGE)[0]
    return {
        "transfer_selacc": float(np.mean(sel_accs)),
        "transfer_coverage": float(np.mean(covs)),
        "oracle_selacc": float(oracle),
    }


def subject_ceiling(subj: np.ndarray, conf: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    subjects = np.unique(subj)
    if len(subjects) < 4:
        return {"subject_ceiling_spearman": float("nan"), "subject_ceiling_p": float("nan")}
    mean_conf = np.asarray([np.mean(conf[subj == s]) for s in subjects])
    acc = np.asarray([np.mean(correct[subj == s]) for s in subjects])
    rho, p = spearmanr(mean_conf, acc)
    return {"subject_ceiling_spearman": float(rho), "subject_ceiling_p": float(p)}


def load_dumps(dump_root: Path, dataset: str, backbone: str) -> dict[int, list[dict[str, Any]]]:
    """Return {seed: [ {subject, probs, labels}, ... ]} for one dataset/backbone."""
    ddir = dump_root / dataset
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in sorted(ddir.glob(f"{backbone}_S*_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        by_seed[int(d["seed"])].append(
            {"subject": int(d["subject"]), "probs": d["probs"], "labels": d["labels"].astype(int)}
        )
    return by_seed


def assemble(folds: list[dict[str, Any]], signal_fn) -> dict[str, np.ndarray]:
    subj, correct = [], []
    conf = {s: [] for s in SIGNALS}
    for fold in folds:
        probs, labels = fold["probs"], fold["labels"]
        pred = np.argmax(probs, axis=1)
        subj.append(np.full(len(labels), fold["subject"]))
        correct.append((pred == labels).astype(int))
        sig = signal_fn(probs)
        for s in SIGNALS:
            conf[s].append(sig[s])
    out = {"subject": np.concatenate(subj), "correct": np.concatenate(correct)}
    for s in SIGNALS:
        out[s] = np.concatenate(conf[s])
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def main() -> None:
    parser = argparse.ArgumentParser(description="H2 step 1: deep selective prediction from per-trial dumps.")
    parser.add_argument("--dump-dir", default="results/h2_zeroshot_dumps")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--backbone", default="DBConformer")
    args = parser.parse_args()

    dump_root = Path(args.dump_dir).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "h2_deep"
    ensure_dir(out_dir)

    trial_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []

    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        by_seed = load_dumps(dump_root, dataset, args.backbone)
        if not by_seed:
            print(f"[skip] no dumps for {dataset}", flush=True)
            continue
        seeds = sorted(by_seed)
        # per-signal metrics aggregated over seeds
        per_signal: dict[str, dict[str, list[float]]] = {
            s: defaultdict(list) for s in SIGNALS
        }
        cal_per_seed: dict[str, list[float]] = defaultdict(list)
        acc_full_seeds: list[float] = []
        best_signal_votes: list[str] = []

        for seed in seeds:
            data = assemble(by_seed[seed], confidence_signals)
            acc_full = float(np.mean(data["correct"]))
            acc_full_seeds.append(acc_full)
            two_class = len(np.unique(data["correct"])) == 2
            seed_auroc = {}
            for s in SIGNALS:
                conf = data[s]
                auc = float(roc_auc_score(data["correct"], conf)) if two_class else float("nan")
                seed_auroc[s] = auc
                per_signal[s]["auroc"].append(auc)
                per_signal[s]["selacc@0.8"].append(selective_accuracy(conf, data["correct"], 0.8)[0])
                per_signal[s]["selacc@0.6"].append(selective_accuracy(conf, data["correct"], 0.6)[0])
                per_signal[s]["selacc@0.4"].append(selective_accuracy(conf, data["correct"], 0.4)[0])
                per_signal[s]["aurc"].append(aurc(conf, data["correct"]))
            # pick best signal for this seed by AUROC; calibrate/ceiling on it
            best = max(SIGNALS, key=lambda s: seed_auroc[s] if np.isfinite(seed_auroc[s]) else -1)
            best_signal_votes.append(best)
            cal = calibration_transfer(data["subject"], data[best], data["correct"])
            ceil = subject_ceiling(data["subject"], data[best], data["correct"])
            cal_per_seed["transfer_selacc"].append(cal["transfer_selacc"])
            cal_per_seed["transfer_coverage"].append(cal["transfer_coverage"])
            cal_per_seed["oracle_selacc"].append(cal["oracle_selacc"])
            cal_per_seed["subject_ceiling_spearman"].append(ceil["subject_ceiling_spearman"])

        acc_full_mean, _ = mean_std(acc_full_seeds)
        for s in SIGNALS:
            row = {"dataset": dataset, "backbone": args.backbone, "signal": s,
                   "n_seeds": len(seeds), "acc_full": round(acc_full_mean, 6)}
            for metric in ["auroc", "selacc@0.8", "selacc@0.6", "selacc@0.4", "aurc"]:
                m, sd = mean_std(per_signal[s][metric])
                row[metric] = round(m, 6)
                row[metric + "_std"] = round(sd, 6)
            trial_rows.append(row)

        # majority best signal across seeds
        best_signal = max(set(best_signal_votes), key=best_signal_votes.count)
        tt_mean, tt_sd = mean_std(cal_per_seed["transfer_selacc"])
        tc_mean, _ = mean_std(cal_per_seed["transfer_coverage"])
        rho_mean, rho_sd = mean_std(cal_per_seed["subject_ceiling_spearman"])
        cal_rows.append({
            "dataset": dataset, "backbone": args.backbone, "n_seeds": len(seeds),
            "best_signal": best_signal, "acc_full": round(acc_full_mean, 6),
            "transfer_selacc@%.2f" % CAL_COVERAGE: round(tt_mean, 6),
            "transfer_selacc_std": round(tt_sd, 6),
            "transfer_coverage": round(tc_mean, 6),
            "selective_gain": round(tt_mean - acc_full_mean, 6),
            "subject_ceiling_spearman": round(rho_mean, 6),
            "subject_ceiling_spearman_std": round(rho_sd, 6),
        })
        print(f"[{dataset}] acc_full={acc_full_mean:.3f} best={best_signal} "
              f"transfer_selacc@{CAL_COVERAGE}={tt_mean:.3f} (gain={tt_mean-acc_full_mean:+.3f}, cov={tc_mean:.2f}) "
              f"subj_ceiling_rho={rho_mean:+.3f}", flush=True)

    write_csv(out_dir / "deep_trial_metrics.csv", trial_rows)
    write_csv(out_dir / "deep_calibration_summary.csv", cal_rows)
    print(f"[done] wrote deep selective-prediction analysis to {out_dir}", flush=True)
    print("[go/no-go] H2 alive on the real model if: best AUROC > ~0.60, selective accuracy "
          "rises as coverage drops, AND transfer_selacc beats acc_full (selective_gain > 0). "
          "Subject-ceiling rho > 0 would additionally revive per-subject flagging (refuted on the proxy).",
          flush=True)


if __name__ == "__main__":
    main()
