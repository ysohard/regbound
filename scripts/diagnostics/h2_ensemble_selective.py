#!/usr/bin/env python3
"""H2 step 2b: does a deep-ensemble (seed) uncertainty beat single-model softmax
for zero-shot selective prediction?

Post-hoc feature-geometry signals lost to softmax (h2_feature_confidence.py), as
they did on the linear proxy (Probe-2). The last high-prior candidate that does
NOT need a new training scheme: average the per-seed softmax outputs we already
dumped and use the ensemble's confidence / disagreement. Deep ensembles are the
canonical thing that beats single-model MaxSoftmax (Lakshminarayanan 2017), and
they cost nothing here -- we reuse results/h2_zeroshot_dumps/<ds>/*_seed*.npz.

Two questions:
  1. ensemble accuracy vs mean single-seed accuracy (free accuracy?)
  2. selective prediction: ensemble confidence signals vs single-seed softmax,
     on AUROC, source-calibrated selective gain, and per-subject ceiling rho.

Strict zero-shot: every seed model is source-trained; ensembling is over seeds,
never over target statistics.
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
from scripts.diagnostics.h2_deep_selective_prediction import (  # noqa: E402
    CAL_COVERAGE,
    aurc,
    calibration_transfer,
    selective_accuracy,
)

ENS_SIGNALS = ["single_softmax", "ens_softmax", "ens_negdisagree", "ens_negmi"]


def load_by_subject(dump_root: Path, dataset: str, backbone: str) -> dict[int, dict[int, dict]]:
    """{subject: {seed: {probs, labels}}}."""
    out: dict[int, dict[int, dict]] = defaultdict(dict)
    for f in sorted((dump_root / dataset).glob(f"{backbone}_S*_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        out[int(d["subject"])][int(d["seed"])] = {"probs": d["probs"], "labels": d["labels"].astype(int)}
    return out


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="H2 step 2b: ensemble uncertainty vs single softmax.")
    parser.add_argument("--dump-dir", default="results/h2_zeroshot_dumps")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--backbone", default="DBConformer")
    parser.add_argument("--min-seeds", type=int, default=3)
    cli = parser.parse_args()

    dump_root = Path(cli.dump_dir).resolve()
    out_dir = Path(cli.results_dir) / "diagnostics" / "h2_deep"
    ensure_dir(out_dir)

    trial_rows, cal_rows = [], []
    for dataset in [d.strip() for d in cli.datasets.split(",") if d.strip()]:
        by_subj = load_by_subject(dump_root, dataset, cli.backbone)
        if not by_subj:
            print(f"[skip] no dumps for {dataset}", flush=True)
            continue
        seed_counts = {s: len(v) for s, v in by_subj.items()}
        n_seeds = min(seed_counts.values())
        if n_seeds < cli.min_seeds:
            print(f"[skip] {dataset}: only {n_seeds} seeds (<{cli.min_seeds})", flush=True)
            continue

        subj, correct_single, correct_ens = [], [], []
        sig: dict[str, list] = {s: [] for s in ENS_SIGNALS}
        for s in sorted(by_subj):
            seeds = sorted(by_subj[s])[:n_seeds]
            P = np.stack([by_subj[s][sd]["probs"] for sd in seeds], axis=0)  # [S, N, C]
            labels = by_subj[s][seeds[0]]["labels"]
            mean_p = P.mean(axis=0)                                          # [N, C]
            pred_ens = np.argmax(mean_p, axis=1)
            pred_single = np.argmax(P[0], axis=1)                            # seed-1 as the single model
            subj.append(np.full(len(labels), s))
            correct_ens.append((pred_ens == labels).astype(int))
            correct_single.append((pred_single == labels).astype(int))
            sig["single_softmax"].append(P[0].max(axis=1))
            sig["ens_softmax"].append(mean_p.max(axis=1))
            # disagreement: variance across seeds of the (eventually) predicted-class prob
            sig["ens_negdisagree"].append(-P.var(axis=0)[np.arange(len(labels)), pred_ens])
            # BALD mutual information (epistemic): H(mean) - mean(H); conf = -MI
            mi = entropy(mean_p) - np.mean([entropy(P[i]) for i in range(P.shape[0])], axis=0)
            sig["ens_negmi"].append(-mi)

        subj = np.concatenate(subj)
        correct_ens = np.concatenate(correct_ens)
        correct_single = np.concatenate(correct_single)
        acc_single = float(correct_single.mean())
        acc_ens = float(correct_ens.mean())
        print(f"[{dataset}] n_seeds={n_seeds} acc_single={acc_single:.3f} acc_ensemble={acc_ens:.3f} "
              f"(Δ={acc_ens-acc_single:+.3f})", flush=True)

        for s in ENS_SIGNALS:
            conf = np.concatenate(sig[s])
            # single_softmax is scored against the single model; ensemble signals against the ensemble
            corr = correct_single if s == "single_softmax" else correct_ens
            two = len(np.unique(corr)) == 2
            auc = float(roc_auc_score(corr, conf)) if two else float("nan")
            cal = calibration_transfer(subj, conf, corr)
            mean_conf = np.asarray([conf[subj == u].mean() for u in np.unique(subj)])
            acc_u = np.asarray([corr[subj == u].mean() for u in np.unique(subj)])
            rho = float(spearmanr(mean_conf, acc_u)[0]) if len(np.unique(subj)) >= 4 else float("nan")
            acc_ref = acc_single if s == "single_softmax" else acc_ens
            trial_rows.append({"dataset": dataset, "signal": s, "n_seeds": n_seeds,
                               "acc_ref": round(acc_ref, 6), "auroc": round(auc, 6),
                               "selacc@0.8": round(selective_accuracy(conf, corr, 0.8)[0], 6),
                               "selacc@0.6": round(selective_accuracy(conf, corr, 0.6)[0], 6),
                               "aurc": round(aurc(conf, corr), 6)})
            cal_rows.append({"dataset": dataset, "signal": s, "n_seeds": n_seeds,
                             "acc_ref": round(acc_ref, 6),
                             "transfer_selacc@%.2f" % CAL_COVERAGE: round(cal["transfer_selacc"], 6),
                             "transfer_coverage": round(cal["transfer_coverage"], 6),
                             "selective_gain": round(cal["transfer_selacc"] - acc_ref, 6),
                             "subject_ceiling_spearman": round(rho, 6)})
            print(f"    {s:16s} AUROC={auc:.3f}  gain={cal['transfer_selacc']-acc_ref:+.3f}  ceiling_rho={rho:+.3f}",
                  flush=True)

    write_csv(out_dir / "ensemble_trial_metrics.csv", trial_rows)
    write_csv(out_dir / "ensemble_calibration.csv", cal_rows)
    print(f"[done] wrote ensemble comparison to {out_dir}", flush=True)
    print("[verdict] ensemble wins if acc_ensemble > acc_single (free accuracy) AND/OR an ensemble "
          "signal beats single_softmax on AUROC + selective_gain consistently.", flush=True)


if __name__ == "__main__":
    main()
