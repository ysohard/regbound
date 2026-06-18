#!/usr/bin/env python3
"""H2 manifold-AT post-mortem: WHERE do the adversarial directions live?

Manifold-AT (candidate A) hardens the model against perturbations confined to the
between-subject mean-difference subspace U (rank r, L2 ball). On 4 datasets it did
NOT recover robustness vs L_inf-AT and barely beat no-defense. This script asks the
single question that decides whether the direction is fixable: do the adversarial
directions actually live in U?

Three energy-fraction readouts per (dataset), all on the CLEAN model, U built from
SOURCE only (strict zero-shot, identical construction to training):
  R_grad  : ||proj_U g||^2 / ||g||^2  for the loss gradient g = d loss / d x.
            g is the L2-steepest direction -> this is the MECHANISM test
            (is the model's sensitivity concentrated on the between-subject manifold?),
            independent of attack norm.
  R_linf  : same ratio for the actual L_inf PGD perturbation delta* = x_adv - x.
            L_inf saturates every coordinate (+-eps) so it is maximally spread ->
            this quantifies the THREAT-NORM orthogonality that makes an L2-in-U
            defense unable to cover dense L_inf attacks.
  R_rand  : same ratio for g projected onto a RANDOM orthonormal subspace of rank r
            (build_subject_manifold source_kind='random'); plus the analytic
            expectation r/D. This is the null: how much energy a meaningless
            subspace captures by chance.

Decision:
  R_grad >> r/D (and >> R_rand)  -> sensitivity IS on the between-subject manifold.
      Failure is the constraint/threat-norm (modelo 1): fixable by L2/manifold-attack
      eval + rho/rank sweep. The direction has a chance.
  R_grad ~ r/D                   -> the gradient ignores U. The mean-difference
      manifold is the wrong object (modelo 2/3): pivot to covariance / tangent-space.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from scripts.diagnostics.diagnose_mi_data import ensure_dir, write_csv  # noqa: E402
from scripts.diagnostics.h2_feature_confidence import discover, make_cli_args  # noqa: E402
from scripts.diagnostics.h2_adversarial_selective import fgsm_pgd, logits_of  # noqa: E402
from scripts.DBConformer_LOSO_ZeroShot import build_args, build_subject_manifold  # noqa: E402
from utils.dataloader import read_mi_combine_tar  # noqa: E402
from utils.network import backbone_net_dbconformer  # noqa: E402


def proj_energy_ratio(V: torch.Tensor, U: torch.Tensor) -> np.ndarray:
    """Per-row ||proj_U v||^2 / ||v||^2. V (N, D), U (D, r) orthonormal columns."""
    coeff = V @ U                                  # (N, r) = U^T v
    num = (coeff ** 2).sum(dim=1)
    den = (V ** 2).sum(dim=1).clamp_min(1e-12)
    return (num / den).detach().cpu().numpy()


def run_fold(dataset, backbone, idt, seed, ckpt, cli_args, rank, eps_rel, n_iter, alpha_frac):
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
    args.chn = X_tar.shape[1]
    args.time_sample_num = X_tar.shape[2]

    # between-subject manifold U and a random-subspace null, SOURCE-only (zero-shot).
    U_bs, _ = build_subject_manifold(X_src, y_src, args.N - 1, rank, 'between_subject')
    U_rd, _ = build_subject_manifold(X_src, y_src, args.N - 1, rank, 'random')
    U_bs = U_bs.to(args.device)
    U_rd = U_rd.to(args.device)
    D = U_bs.shape[0]

    net = backbone_net_dbconformer(args).to(args.device)
    net.load_state_dict(torch.load(str(ckpt), map_location=args.device))
    net.eval()

    x = torch.from_numpy(X_tar).to(torch.float32).to(args.device)
    y = torch.from_numpy(y_tar.reshape(-1)).to(torch.long).to(args.device)
    sigma = float(x.std().item())

    # loss gradient g = d loss / d x  (L2-steepest direction = mechanism probe)
    x_g = x.clone().requires_grad_(True)
    loss = nn.CrossEntropyLoss()(logits_of(net, x_g), y)
    g = torch.autograd.grad(loss, x_g)[0].reshape(x.shape[0], D)

    # actual L_inf PGD perturbation delta* = x_adv - x
    eps = eps_rel * sigma
    alpha = alpha_frac * eps if n_iter > 1 else eps
    x_adv = fgsm_pgd(net, x, y, eps, n_iter, alpha)
    delta = (x_adv - x).reshape(x.shape[0], D)

    out = {
        "R_grad": proj_energy_ratio(g, U_bs),
        "R_linf": proj_energy_ratio(delta, U_bs),
        "R_rand": proj_energy_ratio(g, U_rd),
        "D": D,
    }
    del net
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Where do adversarial directions live relative to the between-subject manifold?")
    p.add_argument("--runs-dir", default="runs", help="clean (no-defense) checkpoints by default.")
    p.add_argument("--results-dir", default="results/diagnostics/h2_manifold_proj")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--backbone", default="DBConformer")
    p.add_argument("--seeds", default="1")
    p.add_argument("--gpu-id", default=None)
    p.add_argument("--rank", type=int, default=8, help="manifold rank (match training --manifold-rank).")
    p.add_argument("--eps", type=float, default=0.02, help="L_inf budget (rel to signal std) for the delta* readout.")
    p.add_argument("--n-iter", type=int, default=7)
    p.add_argument("--alpha-frac", type=float, default=0.25)
    cli = p.parse_args()

    runs_dir = Path(cli.runs_dir).resolve()
    out_dir = Path(cli.results_dir)
    ensure_dir(out_dir)
    seeds = [int(x) for x in cli.seeds.split(",")]
    cli_args = make_cli_args(os.path.abspath(cli.data_root), cli.gpu_id)

    rows = []
    for dataset in [d.strip() for d in cli.datasets.split(",") if d.strip()]:
        jobs = discover(runs_dir, dataset, cli.backbone, seeds)
        if not jobs:
            print(f"[skip] no checkpoints for {dataset}", flush=True)
            continue
        print(f"[load] {dataset}: {len(jobs)} checkpoints, rank={cli.rank}", flush=True)
        folds = [run_fold(dataset, cli.backbone, idt, seed, ckpt, cli_args,
                          cli.rank, cli.eps, cli.n_iter, cli.alpha_frac)
                 for idt, seed, ckpt in jobs]

        R_grad = np.concatenate([f["R_grad"] for f in folds])
        R_linf = np.concatenate([f["R_linf"] for f in folds])
        R_rand = np.concatenate([f["R_rand"] for f in folds])
        D = folds[0]["D"]
        r_over_D = cli.rank / D
        row = {
            "dataset": dataset, "D": D, "rank": cli.rank,
            "r_over_D": round(r_over_D, 6),
            "R_grad_mean": round(float(R_grad.mean()), 5),
            "R_linf_mean": round(float(R_linf.mean()), 5),
            "R_rand_mean": round(float(R_rand.mean()), 5),
            "grad_over_rand": round(float(R_grad.mean() / max(R_rand.mean(), 1e-9)), 2),
            "grad_over_null": round(float(R_grad.mean() / max(r_over_D, 1e-9)), 2),
        }
        rows.append(row)
        print(f"  R_grad={row['R_grad_mean']}  R_linf={row['R_linf_mean']}  "
              f"R_rand={row['R_rand_mean']}  r/D={row['r_over_D']}  "
              f"grad/null={row['grad_over_null']}x", flush=True)

    write_csv(out_dir / "projection_overlap.csv", rows)
    print(f"[done] wrote {out_dir/'projection_overlap.csv'}", flush=True)
    print("[read] R_grad >> r/D (and >> R_rand) -> sensitivity IS on the between-subject "
          "manifold: failure is constraint/threat-norm, fixable (sweep + L2/manifold attack). "
          "R_grad ~ r/D -> gradient ignores U: pivot to covariance/tangent-space.", flush=True)


if __name__ == "__main__":
    main()
