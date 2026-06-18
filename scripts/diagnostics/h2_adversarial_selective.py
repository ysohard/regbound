#!/usr/bin/env python3
"""H2 innovation axis: adversarial robustness of zero-shot selective prediction.

We have a source-trained DBConformer deployed on an unseen subject (strict zero-
shot) plus a source-calibrated abstention mechanism (softmax threshold transfers,
+7..10 pts; see h2_deep_selective_prediction.py). This script asks the question
that REQUIRES strict zero-shot (no target data ever touches the model): under a
white-box adversarial perturbation of the target EEG, does the abstention catch
the attacked trials, or does the model fail confidently?

Threat model (defaults, all overridable):
  - white-box, untargeted FGSM / PGD on the raw EEG input of the source model;
  - perturbation crafted with the TRUE label (standard worst-case robustness
    eval -- NOT a deployment assumption);
  - L_inf budget eps expressed relative to the per-trial signal std.

No retraining: loads runs/<ds>/DBConformer_S<idt>_seed<seed>_noEA.ckpt.

Decisive readouts, per (dataset, eps):
  - robust accuracy (clean vs adversarial);
  - confidence on FOOLED trials (correct->wrong): high == confidently wrong ==
    abstention fails;
  - detection AUROC: can the confidence flag adversarial trials (clean vs adv)?
  - adversarial selective prediction: AUROC(correct_adv vs conf_adv) and whether
    the CLEAN source-calibrated threshold still buys accuracy under attack.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from scripts.diagnostics.diagnose_mi_data import ensure_dir, write_csv  # noqa: E402
from scripts.diagnostics.h2_deep_selective_prediction import selective_accuracy  # noqa: E402
from scripts.diagnostics.h2_feature_confidence import discover, make_cli_args  # noqa: E402
from scripts.DBConformer_LOSO_ZeroShot import build_args  # noqa: E402
from utils.dataloader import read_mi_combine_tar  # noqa: E402
from utils.network import backbone_net_dbconformer  # noqa: E402

CAL_COVERAGE = 0.6


def to_model_input(x: torch.Tensor) -> torch.Tensor:
    """(N, chn, time) -> (N, 1, chn, time) as DBConformer/Conformer expects."""
    return x.unsqueeze(1)


def logits_of(model, x: torch.Tensor) -> torch.Tensor:
    _, out = model(to_model_input(x))
    return out


def fgsm_pgd(model, x: torch.Tensor, y: torch.Tensor, eps: float, n_iter: int, alpha: float) -> torch.Tensor:
    """Untargeted L_inf attack. n_iter==1 with alpha==eps is FGSM; else PGD."""
    crit = nn.CrossEntropyLoss()
    x_orig = x.detach()
    x_adv = x_orig.clone()
    if n_iter > 1:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)  # random start
    for _ in range(n_iter):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = crit(logits_of(model, x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = x_orig + delta
    return x_adv.detach()


def chanmix_pgd(model, x: torch.Tensor, y: torch.Tensor, rho: float, n_iter: int, alpha: float) -> torch.Tensor:
    """Untargeted channel-MIXING attack: x -> (I+E)x, per-trial E in R^{CxC},
    ||E||_F <= rho. PGD ascends on E (n_iter==1 == single step). This is the
    covariance-drift threat the cross-subject geometry actually lives in -- the
    legitimate arena for channel-mix AT (vs isotropic L_inf which spends budget
    on dimensions the model is not sensitive to)."""
    crit = nn.CrossEntropyLoss()
    x_orig = x.detach()                                   # (N, C, T)
    N, C, T = x_orig.shape
    E = torch.zeros(N, C, C, device=x.device)
    for _ in range(n_iter):
        E = E.detach().requires_grad_(True)
        x_adv = x_orig + torch.einsum('nij,njt->nit', E, x_orig)
        loss = crit(logits_of(model, x_adv), y)
        grad = torch.autograd.grad(loss, E)[0]
        E = E.detach() + alpha * grad.sign()
        enorm = E.reshape(N, -1).norm(dim=1).clamp_min(1e-8)
        E = E * (rho / enorm).clamp(max=1.0).reshape(N, 1, 1)   # project onto Frobenius ball radius rho
    return (x_orig + torch.einsum('nij,njt->nit', E, x_orig)).detach()


def softmax_conf(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    return p.max(axis=1)


def run_fold(dataset, backbone, idt, seed, ckpt, cli_args, eps_list, n_iter, alpha_frac, attack="linf"):
    args = build_args(dataset, backbone, cli_args)
    args.idt = idt
    args.SEED = seed
    args.data = dataset
    run_cwd = os.getcwd()
    try:
        os.chdir(args.data_root)
        _, _, X_tar, y_tar = read_mi_combine_tar(args)
    finally:
        os.chdir(run_cwd)
    args.chn = X_tar.shape[1]
    args.time_sample_num = X_tar.shape[2]

    net = backbone_net_dbconformer(args).to(args.device)
    net.load_state_dict(torch.load(str(ckpt), map_location=args.device))
    net.eval()

    x = torch.from_numpy(X_tar).to(torch.float32).to(args.device)
    y = torch.from_numpy(y_tar.reshape(-1)).to(torch.long).to(args.device)
    sigma = float(x.std().item())

    with torch.no_grad():
        clean_logits = logits_of(net, x).cpu().numpy()
    y_np = y.cpu().numpy()
    correct_clean = (clean_logits.argmax(1) == y_np).astype(int)
    conf_clean = softmax_conf(clean_logits)

    per_eps = {}
    for eps_rel in eps_list:
        if eps_rel == 0.0:
            adv_logits = clean_logits
        elif attack == "chanmix":
            # eps_rel is the Frobenius budget rho on E (no signal-std scaling needed).
            alpha = alpha_frac * eps_rel if n_iter > 1 else eps_rel
            x_adv = chanmix_pgd(net, x, y, eps_rel, n_iter, alpha)
            with torch.no_grad():
                adv_logits = logits_of(net, x_adv).cpu().numpy()
        else:
            eps = eps_rel * sigma
            alpha = alpha_frac * eps if n_iter > 1 else eps
            x_adv = fgsm_pgd(net, x, y, eps, n_iter, alpha)
            with torch.no_grad():
                adv_logits = logits_of(net, x_adv).cpu().numpy()
        per_eps[eps_rel] = {
            "correct_adv": (adv_logits.argmax(1) == y_np).astype(int),
            "conf_adv": softmax_conf(adv_logits),
        }
    del net
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return {"subject": idt, "seed": seed, "correct_clean": correct_clean,
            "conf_clean": conf_clean, "per_eps": per_eps}


def main() -> None:
    p = argparse.ArgumentParser(description="Adversarial robustness of zero-shot selective prediction.")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--backbone", default="DBConformer")
    p.add_argument("--seeds", default="1")
    p.add_argument("--gpu-id", default=None)
    p.add_argument("--eps", default="0,0.005,0.01,0.02,0.05,0.1",
                   help="Budgets per step: L_inf eps relative to signal std (linf), or Frobenius rho on E (chanmix).")
    p.add_argument("--n-iter", type=int, default=1, help="1=single-step (FGSM); >1=PGD iterations.")
    p.add_argument("--alpha-frac", type=float, default=0.25, help="PGD step size as fraction of the budget.")
    p.add_argument("--attack", default="linf", choices=["linf", "chanmix"],
                   help="linf = isotropic L_inf FGSM/PGD; chanmix = channel-mixing x->(I+E)x attack (the arena for chanmix-AT).")
    cli = p.parse_args()

    runs_dir = Path(cli.runs_dir).resolve()
    out_dir = Path(cli.results_dir) / "diagnostics" / "h2_adv"
    ensure_dir(out_dir)
    seeds = [int(x) for x in cli.seeds.split(",")]
    eps_list = [float(x) for x in cli.eps.split(",")]
    cli_args = make_cli_args(os.path.abspath(cli.data_root), cli.gpu_id)
    prefix = "chanmix" if cli.attack == "chanmix" else ""
    attack = prefix + ("FGSM" if cli.n_iter == 1 else f"PGD{cli.n_iter}")

    rows = []
    for dataset in [d.strip() for d in cli.datasets.split(",") if d.strip()]:
        jobs = discover(runs_dir, dataset, cli.backbone, seeds)
        if not jobs:
            print(f"[skip] no checkpoints for {dataset}", flush=True)
            continue
        print(f"[load] {dataset}: {len(jobs)} checkpoints, attack={attack}", flush=True)
        folds = [run_fold(dataset, cli.backbone, idt, seed, ckpt, cli_args, eps_list, cli.n_iter, cli.alpha_frac, cli.attack)
                 for idt, seed, ckpt in jobs]

        subj = np.concatenate([np.full(len(f["correct_clean"]), f["subject"]) for f in folds])
        correct_clean = np.concatenate([f["correct_clean"] for f in folds])
        conf_clean = np.concatenate([f["conf_clean"] for f in folds])
        clean_acc = float(correct_clean.mean())
        # clean source-calibrated threshold (LOSO over subjects) at target coverage
        thr_clean = float(np.quantile(conf_clean, 1.0 - CAL_COVERAGE))

        print(f"  clean_acc={clean_acc:.3f}", flush=True)
        for eps_rel in eps_list:
            correct_adv = np.concatenate([f["per_eps"][eps_rel]["correct_adv"] for f in folds])
            conf_adv = np.concatenate([f["per_eps"][eps_rel]["conf_adv"] for f in folds])
            adv_acc = float(correct_adv.mean())
            fooled = (correct_clean == 1) & (correct_adv == 0)
            conf_when_fooled = float(conf_adv[fooled].mean()) if fooled.any() else float("nan")
            # detection: does confidence separate clean (1) from adv (0)?
            det_labels = np.concatenate([np.ones_like(conf_clean), np.zeros_like(conf_adv)])
            det_scores = np.concatenate([conf_clean, conf_adv])
            det_auroc = float(roc_auc_score(det_labels, det_scores)) if eps_rel > 0 else float("nan")
            # adversarial selective prediction: does conf still rank correctness under attack?
            adv_sel_auroc = (float(roc_auc_score(correct_adv, conf_adv))
                             if len(np.unique(correct_adv)) == 2 else float("nan"))
            # apply the CLEAN-calibrated threshold to adv trials: accuracy on kept trials
            keep = conf_adv >= thr_clean
            adv_selacc = float(correct_adv[keep].mean()) if keep.any() else float("nan")
            adv_cov = float(keep.mean())
            row = {"dataset": dataset, "attack": attack, "eps_rel": eps_rel,
                   "clean_acc": round(clean_acc, 4), "adv_acc": round(adv_acc, 4),
                   "acc_drop": round(clean_acc - adv_acc, 4),
                   "conf_when_fooled": round(conf_when_fooled, 4),
                   "detect_auroc": round(det_auroc, 4),
                   "adv_sel_auroc": round(adv_sel_auroc, 4),
                   "adv_selacc@thr": round(adv_selacc, 4), "adv_coverage@thr": round(adv_cov, 4)}
            rows.append(row)
            print(f"    eps={eps_rel:<6} adv_acc={adv_acc:.3f} drop={clean_acc-adv_acc:+.3f} "
                  f"conf_fooled={conf_when_fooled:.3f} detect_auroc={det_auroc:.3f} "
                  f"adv_selacc@thr={adv_selacc:.3f}(cov={adv_cov:.2f})", flush=True)

    write_csv(out_dir / f"adv_{attack.lower()}_summary.csv", rows)
    print(f"[done] wrote adversarial selective-prediction summary to {out_dir}", flush=True)
    print("[read] conf_when_fooled HIGH -> confidently wrong (abstention fails, false security). "
          "detect_auroc >> 0.5 -> confidence flags adversarial trials (selective prediction is a defense).",
          flush=True)


if __name__ == "__main__":
    main()
