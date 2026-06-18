#!/usr/bin/env python3
"""H2 main-line step 2: can a feature-space confidence beat softmax for selective
prediction on the deep zero-shot model?

Step 1 (h2_deep_selective_prediction.py) showed deep softmax already supports
selective prediction (+7..10 pts via a source-calibrated threshold). But softmax
thresholding is old; the contribution needs a signal that beats it. Hypothesis:
the source-trained DBConformer's softmax is overconfident under cross-subject
channel shift, while a signal read from the GEOMETRY of the source feature space
(distance / density relative to the source-covered manifold) flags the trials a
foreign measurement channel pushed out of support -- exactly the trials H1 could
not make the decoder invariant to. This reframes H1's failure into a detect-and-
abstain mechanism, all calibrated on SOURCE only (strict zero-shot).

No retraining: we load the checkpoints saved by DBConformer_LOSO_ZeroShot.py
(runs/<ds>/DBConformer_S<idt>_seed<seed>_noEA.ckpt), forward source+target once,
and compute per-trial confidence signals. All feature statistics are fit on the
source subjects; the target is only scored, never fitted.

Signals (higher == more confident), all scalable to high-dim features:
  softmax      max softmax prob                          (baseline to beat)
  energy       logsumexp(logits)                         (Liu et al. 2020)
  neg_centroid -dist to nearest source class centroid    (standardized feat space)
  neg_diagmaha -min_k diagonal Mahalanobis to class k    (per-dim variance)
  neg_knn      -mean dist to k nearest source features   (Sun et al. 2022 kNN-OOD)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from scripts.diagnostics.diagnose_mi_data import ensure_dir, write_csv  # noqa: E402
from scripts.diagnostics.h2_deep_selective_prediction import (  # noqa: E402
    CAL_COVERAGE,
    aurc,
    calibration_transfer,
    selective_accuracy,
)
from scripts.DBConformer_LOSO_ZeroShot import build_args, data_loader_zeroshot  # noqa: E402
from utils.dataloader import read_mi_combine_tar  # noqa: E402
from utils.network import backbone_net_dbconformer  # noqa: E402

SIGNALS = ["softmax", "energy", "neg_centroid", "neg_diagmaha", "neg_knn"]
KNN_K = 10


def forward_features(loader, model, args):
    """(features, logits) over an unshuffled loader, mirroring the Conformer path."""
    feats, logits = [], []
    model.eval()
    with torch.no_grad():
        for data in loader:
            inputs = data[0]
            if args.data_env != 'local':
                inputs = inputs.cuda()
            inputs = inputs.unsqueeze(3).permute(0, 3, 1, 2)  # DBConformer == Conformer path
            f, out = model(inputs)
            feats.append(f.float().cpu().numpy())
            logits.append(out.float().cpu().numpy())
    return np.concatenate(feats, axis=0), np.concatenate(logits, axis=0)


def compute_signals(src_f, src_y, tgt_f, tgt_logits) -> dict[str, np.ndarray]:
    mu = src_f.mean(axis=0)
    sd = src_f.std(axis=0) + 1e-6
    s = (src_f - mu) / sd
    t = (tgt_f - mu) / sd
    classes = sorted(np.unique(src_y).tolist())
    cents = np.stack([s[src_y == k].mean(axis=0) for k in classes], axis=0)
    var = np.stack([s[src_y == k].var(axis=0) + 1e-6 for k in classes], axis=0)

    probs = softmax(tgt_logits, axis=1)
    out = {"softmax": probs.max(axis=1), "energy": logsumexp(tgt_logits, axis=1)}

    cd = cdist(t, cents)  # ntgt x nclass, euclidean to centroids
    out["neg_centroid"] = -cd.min(axis=1)

    dm = np.stack([(((t - cents[i]) ** 2) / var[i]).sum(axis=1) for i in range(len(classes))], axis=1)
    out["neg_diagmaha"] = -dm.min(axis=1)

    D = cdist(t, s)  # ntgt x nsrc
    k = min(KNN_K, D.shape[1])
    out["neg_knn"] = -np.sort(D, axis=1)[:, :k].mean(axis=1)
    return out


def make_cli_args(data_root: str, gpu_id: str | None) -> SimpleNamespace:
    return SimpleNamespace(lr=0.001, batch_size=32, max_epoch=100, gpu_id=gpu_id,
                           data_root=data_root, log_dir='./logs/',
                           dump_outputs=False, dump_dir='results/h2_zeroshot_dumps')


def run_fold(dataset: str, backbone: str, idt: int, seed: int, ckpt: Path, cli_args) -> dict[str, Any]:
    args = build_args(dataset, backbone, cli_args)
    args.idt = idt
    args.SEED = seed
    args.data = dataset
    run_cwd = os.getcwd()
    try:
        os.chdir(args.data_root)
        X_src, y_src, X_tar, y_tar = read_mi_combine_tar(args)
    finally:
        os.chdir(run_cwd)
    args.chn = X_src.shape[1]
    args.time_sample_num = X_src.shape[2]
    dset_loaders = data_loader_zeroshot(X_src, y_src, X_tar, y_tar, args)

    net = backbone_net_dbconformer(args).to(args.device)
    state = torch.load(str(ckpt), map_location=args.device)
    net.load_state_dict(state)
    net.eval()

    src_f, _ = forward_features(dset_loaders["Source"], net, args)
    tgt_f, tgt_logits = forward_features(dset_loaders["Target"], net, args)
    src_y = y_src.reshape(-1).astype(int)
    tgt_y = y_tar.reshape(-1).astype(int)
    correct = (np.argmax(tgt_logits, axis=1) == tgt_y).astype(int)
    signals = compute_signals(src_f, src_y, tgt_f, tgt_logits)
    del net
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return {"subject": idt, "seed": seed, "correct": correct, "feat_dim": src_f.shape[1], "signals": signals}


def discover(runs_dir: Path, dataset: str, backbone: str, seeds: list[int] | None):
    out = []
    for f in sorted((runs_dir / dataset).glob(f"{backbone}_S*_seed*_noEA.ckpt")):
        stem = f.stem  # DBConformer_S3_seed2_noEA
        idt = int(stem.split("_S")[1].split("_")[0])
        seed = int(stem.split("_seed")[1].split("_")[0])
        if seeds is None or seed in seeds:
            out.append((idt, seed, f))
    return out


def aggregate(folds: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Per-signal trial metrics and per-signal calibration/transfer, averaged over seeds."""
    seeds = sorted({fd["seed"] for fd in folds})
    trial_acc: dict[str, dict[str, list[float]]] = {s: {} for s in SIGNALS}
    cal_acc: dict[str, dict[str, list[float]]] = {s: {} for s in SIGNALS}
    acc_full_seeds = []
    for seed in seeds:
        sf = [fd for fd in folds if fd["seed"] == seed]
        subj = np.concatenate([np.full(len(fd["correct"]), fd["subject"]) for fd in sf])
        correct = np.concatenate([fd["correct"] for fd in sf])
        acc_full_seeds.append(float(correct.mean()))
        two = len(np.unique(correct)) == 2
        for sig in SIGNALS:
            conf = np.concatenate([fd["signals"][sig] for fd in sf])
            auc = float(roc_auc_score(correct, conf)) if two else float("nan")
            for key, val in [("auroc", auc),
                             ("selacc@0.8", selective_accuracy(conf, correct, 0.8)[0]),
                             ("selacc@0.6", selective_accuracy(conf, correct, 0.6)[0]),
                             ("selacc@0.4", selective_accuracy(conf, correct, 0.4)[0]),
                             ("aurc", aurc(conf, correct))]:
                trial_acc[sig].setdefault(key, []).append(val)
            cal = calibration_transfer(subj, conf, correct)
            cal_acc[sig].setdefault("transfer_selacc", []).append(cal["transfer_selacc"])
            cal_acc[sig].setdefault("transfer_coverage", []).append(cal["transfer_coverage"])
            mean_conf = np.asarray([conf[subj == u].mean() for u in np.unique(subj)])
            acc_u = np.asarray([correct[subj == u].mean() for u in np.unique(subj)])
            rho = spearmanr(mean_conf, acc_u)[0] if len(np.unique(subj)) >= 4 else float("nan")
            cal_acc[sig].setdefault("subject_ceiling_spearman", []).append(float(rho))

    def ms(xs):
        a = np.asarray([v for v in xs if np.isfinite(v)], dtype=float)
        return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))

    acc_full = ms(acc_full_seeds)[0]
    trial_rows, cal_rows = [], []
    for sig in SIGNALS:
        row = {"signal": sig, "n_seeds": len(seeds), "acc_full": round(acc_full, 6)}
        for key in ["auroc", "selacc@0.8", "selacc@0.6", "selacc@0.4", "aurc"]:
            m, sd = ms(trial_acc[sig][key])
            row[key] = round(m, 6)
            row[key + "_std"] = round(sd, 6)
        trial_rows.append(row)
        tt_m, tt_sd = ms(cal_acc[sig]["transfer_selacc"])
        tc_m, _ = ms(cal_acc[sig]["transfer_coverage"])
        rho_m, rho_sd = ms(cal_acc[sig]["subject_ceiling_spearman"])
        cal_rows.append({"signal": sig, "n_seeds": len(seeds), "acc_full": round(acc_full, 6),
                         "transfer_selacc@%.2f" % CAL_COVERAGE: round(tt_m, 6),
                         "transfer_selacc_std": round(tt_sd, 6), "transfer_coverage": round(tc_m, 6),
                         "selective_gain": round(tt_m - acc_full, 6),
                         "subject_ceiling_spearman": round(rho_m, 6),
                         "subject_ceiling_spearman_std": round(rho_sd, 6)})
    return trial_rows, cal_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="H2 step 2: feature-space confidence vs softmax (no retrain).")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--data-root", default=str(REPO_ROOT))
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--backbone", default="DBConformer")
    parser.add_argument("--seeds", default=None, help="Optional comma seeds, e.g. 1 for a fast first pass.")
    parser.add_argument("--gpu-id", default=None)
    args_cli = parser.parse_args()

    runs_dir = Path(args_cli.runs_dir).resolve()
    out_dir = Path(args_cli.results_dir) / "diagnostics" / "h2_deep"
    ensure_dir(out_dir)
    seeds = [int(x) for x in args_cli.seeds.split(",")] if args_cli.seeds else None
    cli_args = make_cli_args(os.path.abspath(args_cli.data_root), args_cli.gpu_id)

    all_trial, all_cal = [], []
    for dataset in [d.strip() for d in args_cli.datasets.split(",") if d.strip()]:
        jobs = discover(runs_dir, dataset, args_cli.backbone, seeds)
        if not jobs:
            print(f"[skip] no checkpoints for {dataset}", flush=True)
            continue
        print(f"[load] {dataset}: {len(jobs)} checkpoints", flush=True)
        folds = []
        for idt, seed, ckpt in jobs:
            fd = run_fold(dataset, args_cli.backbone, idt, seed, ckpt, cli_args)
            folds.append(fd)
            print(f"  s{idt} seed{seed}: acc={fd['correct'].mean():.3f} feat_dim={fd['feat_dim']}", flush=True)
        trial_rows, cal_rows = aggregate(folds)
        for r in trial_rows:
            r["dataset"] = dataset
        for r in cal_rows:
            r["dataset"] = dataset
        all_trial.extend(trial_rows)
        all_cal.extend(cal_rows)
        print(f"[{dataset}] signal comparison (AUROC | selective_gain):", flush=True)
        for tr, cr in zip(trial_rows, cal_rows):
            print(f"    {tr['signal']:12s} AUROC={tr['auroc']:.3f}  gain={cr['selective_gain']:+.3f}  "
                  f"ceiling_rho={cr['subject_ceiling_spearman']:+.3f}", flush=True)

    write_csv(out_dir / "feature_signal_trial_metrics.csv", all_trial)
    write_csv(out_dir / "feature_signal_calibration.csv", all_cal)
    print(f"[done] wrote feature-confidence comparison to {out_dir}", flush=True)
    print("[verdict] innovation lives if a feature signal beats softmax on AUROC AND selective_gain "
          "consistently across datasets. A feature signal with POSITIVE ceiling_rho where softmax is "
          "negative would additionally revive per-subject flagging.", flush=True)


if __name__ == "__main__":
    main()
