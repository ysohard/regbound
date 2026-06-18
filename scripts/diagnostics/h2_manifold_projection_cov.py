#!/usr/bin/env python3
"""Candidate B post-mortem: is the model's adversarial sensitivity in the
covariance / channel-mixing geometry (where cross-subject EEG variation actually
lives), rather than in candidate A's additive mean-difference subspace?

First principles. Cross-subject EEG variation is a transform of the spatial
covariance Sigma = X X^T / T (head geometry, electrode placement, impedance) --
i.e. a channel-mixing map X -> A X (A in R^{CxC}), MULTIPLICATIVE and trial-
dependent. Candidate A modeled it as an ADDITIVE, trial-independent offset
Delta in R^{CxT} (mean difference) and the gradient ignored that subspace.
Candidate B's perturbation directions must therefore be {M_k . x}: channel
mixings of the trial itself.

Nested readouts, all on the CLEAN model, gradient g = d loss / d x:
  R_A        : energy of g in candidate-A additive between-subject subspace U (rank r).
  R_chanmix  : energy of g in the FULL channel-mix subspace {M x : M in R^{CxC}}
               (dim C*rank(x)); no source stats -- "is sensitivity channel-structured
               AT ALL?" This is the upper bound for any covariance method.
  R_B        : energy of g in the BETWEEN-SUBJECT covariance-tangent subspace
               span{M_k x}, M_k = top-r PCA dirs of {Sigma_s - Rbar} over source
               subjects (rank r). The actual candidate-B manifold.
  R_B_rand   : same with random symmetric M_k (null for R_B).
  nulls      : r/D (additive null), C/T (channel-mix null).

Decision tree:
  R_chanmix high, R_B high  -> candidate B alive: move perturbation to channel-mix /
      tangent space and retrain.
  R_chanmix high, R_B low   -> channel structure matters but the between-subject
      directions miss it: raise rank / change basis (e.g. Riemannian log, congruence).
  R_chanmix low             -> sensitivity is NOT channel-structured (likely temporal /
      diffuse): the low-rank manifold-AT family is the wrong tool; pivot to the
      detect-and-abstain line or natural-shift framing.

Strict zero-shot: Sigma_s, Rbar, M_k built from SOURCE subjects only; target trials
are only forwarded to read the gradient, never fitted.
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
from scripts.diagnostics.h2_adversarial_selective import logits_of  # noqa: E402
from scripts.DBConformer_LOSO_ZeroShot import build_args, build_subject_manifold  # noqa: E402
from utils.dataloader import read_mi_combine_tar  # noqa: E402
from utils.network import backbone_net_dbconformer  # noqa: E402


def subject_blocks(X_src, n_src):
    """(N,C,T) source concat -> list of per-subject (n_s,C,T) equal blocks."""
    assert X_src.shape[0] % n_src == 0, f"{X_src.shape[0]} trials not divisible by {n_src} subjects"
    return np.split(X_src, n_src)


def cov_tangent_basis(X_src, n_src, rank, kind):
    """Top-r PCA directions of between-subject covariance tangent {Sigma_s - Rbar}.

    kind='between_subject' -> real source directions; 'random' -> random symmetric
    null of same rank. Returns M (rank, C, C) float32 tensor (symmetric)."""
    C = X_src.shape[1]
    if kind == 'random':
        rng = np.random.RandomState(0)
        A = rng.randn(rank, C, C)
        M = 0.5 * (A + np.transpose(A, (0, 2, 1)))           # symmetric random null
        # orthonormalize in vectorized C*C space
        Mf = M.reshape(rank, C * C)
        Q, _ = np.linalg.qr(Mf.T)
        M = Q[:, :rank].T.reshape(rank, C, C)
        return torch.from_numpy(np.ascontiguousarray(M.astype(np.float32)))
    blocks = subject_blocks(X_src, n_src)
    covs = []
    for b in blocks:                                          # b: (n_s, C, T)
        # pooled spatial covariance for the subject (class-agnostic: subject identity
        # dominates spatial structure, standard EA/Riemannian practice)
        s = np.einsum('nct,ndt->cd', b, b) / (b.shape[0] * b.shape[2])
        covs.append(s)
    covs = np.stack(covs, 0)                                  # (n_src, C, C)
    Rbar = covs.mean(0)
    S = covs - Rbar                                           # (n_src, C, C) symmetric tangents
    Sf = S.reshape(n_src, C * C)
    _, _, Vt = np.linalg.svd(Sf, full_matrices=False)
    M = Vt[:rank].reshape(rank, C, C)
    M = 0.5 * (M + np.transpose(M, (0, 2, 1)))                # enforce symmetry
    return torch.from_numpy(np.ascontiguousarray(M.astype(np.float32)))


def proj_energy_fixed(g_flat, U):
    """g_flat (N,D), U (D,r) orthonormal -> per-trial ||proj_U g||^2/||g||^2."""
    coeff = g_flat @ U
    return ((coeff ** 2).sum(1) / (g_flat ** 2).sum(1).clamp_min(1e-12)).cpu().numpy()


def proj_energy_chanmix(g, x):
    """Energy of g in {M x : M in R^{CxC}} = rows of g projected on rowspace(x).
    g, x: (N,C,T). Returns per-trial ratio."""
    # economy SVD per trial: x = U S Vh, rowspace basis = Vh (N, C, T) rows
    Vh = torch.linalg.svd(x, full_matrices=False).Vh          # (N, C, T) orthonormal rows
    gV = torch.matmul(g, Vh.transpose(-1, -2))                # (N, C, C): rows of g in rowspace(x)
    num = (gV ** 2).sum((-1, -2))
    den = (g ** 2).sum((-1, -2)).clamp_min(1e-12)
    return (num / den).cpu().numpy()


def proj_energy_trialbasis(g, x, M):
    """Energy of g in per-trial span{M_k x}. g,x: (N,C,T); M:(r,C,C). Non-orthonormal
    basis -> g^T B (B^T B)^-1 B^T g. Returns per-trial ratio."""
    N, C, T = x.shape
    r = M.shape[0]
    B = torch.einsum('rci,nit->nrct', M, x).reshape(N, r, C * T)   # (N,r,D)
    gf = g.reshape(N, C * T)
    Btg = torch.einsum('nrd,nd->nr', B, gf)                   # (N,r)
    BtB = torch.einsum('nrd,nsd->nrs', B, B)                  # (N,r,r)
    ridge = 1e-6 * BtB.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    BtB = BtB + ridge.view(N, 1, 1) * torch.eye(r, device=x.device).unsqueeze(0)
    sol = torch.linalg.solve(BtB, Btg.unsqueeze(-1)).squeeze(-1)   # (N,r)
    num = (Btg * sol).sum(1)
    den = (gf ** 2).sum(1).clamp_min(1e-12)
    return (num / den).clamp(0, 1).cpu().numpy()


def run_fold(dataset, backbone, idt, seed, ckpt, cli_args, rank):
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
    n_src = args.N - 1

    U_A, _ = build_subject_manifold(X_src, y_src, n_src, rank, 'between_subject')
    U_A = U_A.to(args.device)
    M_B = cov_tangent_basis(X_src, n_src, rank, 'between_subject').to(args.device)
    M_rand = cov_tangent_basis(X_src, n_src, rank, 'random').to(args.device)
    D = U_A.shape[0]

    net = backbone_net_dbconformer(args).to(args.device)
    net.load_state_dict(torch.load(str(ckpt), map_location=args.device))
    net.eval()

    x = torch.from_numpy(X_tar).to(torch.float32).to(args.device)
    y = torch.from_numpy(y_tar.reshape(-1)).to(torch.long).to(args.device)
    x_g = x.clone().requires_grad_(True)
    loss = nn.CrossEntropyLoss()(logits_of(net, x_g), y)
    g = torch.autograd.grad(loss, x_g)[0]                     # (N,C,T)

    out = {
        "R_A": proj_energy_fixed(g.reshape(g.shape[0], D), U_A),
        "R_chanmix": proj_energy_chanmix(g, x),
        "R_B": proj_energy_trialbasis(g, x, M_B),
        "R_B_rand": proj_energy_trialbasis(g, x, M_rand),
        "D": D, "C": x.shape[1], "T": x.shape[2],
    }
    del net
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Candidate B: covariance / channel-mix sensitivity probe.")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results-dir", default="results/diagnostics/h2_manifold_proj")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--backbone", default="DBConformer")
    p.add_argument("--seeds", default="1")
    p.add_argument("--gpu-id", default=None)
    p.add_argument("--rank", type=int, default=8)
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
        folds = [run_fold(dataset, cli.backbone, idt, seed, ckpt, cli_args, cli.rank)
                 for idt, seed, ckpt in jobs]

        def cat(k):
            return np.concatenate([f[k] for f in folds])
        D, C, T = folds[0]["D"], folds[0]["C"], folds[0]["T"]
        row = {
            "dataset": dataset, "C": C, "T": T, "D": D, "rank": cli.rank,
            "R_A": round(float(cat("R_A").mean()), 5),
            "R_B": round(float(cat("R_B").mean()), 5),
            "R_B_rand": round(float(cat("R_B_rand").mean()), 5),
            "R_chanmix": round(float(cat("R_chanmix").mean()), 5),
            "null_r_over_D": round(cli.rank / D, 6),
            "null_C_over_T": round(C / T, 6),
            "B_over_rand": round(float(cat("R_B").mean() / max(cat("R_B_rand").mean(), 1e-9)), 2),
        }
        rows.append(row)
        print(f"  R_A={row['R_A']}  R_B={row['R_B']}  R_B_rand={row['R_B_rand']}  "
              f"R_chanmix={row['R_chanmix']}  (null r/D={row['null_r_over_D']}, C/T={row['null_C_over_T']})  "
              f"B/rand={row['B_over_rand']}x", flush=True)

    write_csv(out_dir / "projection_cov.csv", rows)
    print(f"[done] wrote {out_dir/'projection_cov.csv'}", flush=True)
    print("[read] R_chanmix high & R_B high -> candidate B alive (move AT to channel-mix/tangent). "
          "R_chanmix high & R_B low -> right geometry, wrong dirs (raise rank/Riemannian). "
          "R_chanmix low -> sensitivity not channel-structured: pivot off manifold-AT.", flush=True)


if __name__ == "__main__":
    main()
