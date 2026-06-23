'''
=================================================
coding:utf-8
@Time:      2025/5/6 10:58
@File:      DBConformer_LOSO.py
@Author:    Ziwei Wang
@Function: Leave-One-Subject-Out (LOSO) scenario
=================================================
'''
import math
import numpy as np
import argparse
import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import torch.utils.data as Data
from utils.network import backbone_net, backbone_net_deep, backbone_net_shallow, backbone_net_ifnet, \
    backbone_net_fbcnet, backbone_net_adfcnn, backbone_net_conformer, backbone_net_fbmsnet, backbone_net_dbconformer
from utils.LogRecord import LogRecord
from utils.dataloader import read_mi_combine_tar
from utils.utils import fix_random_seed, cal_acc_comb
from models.dg_methods import (install_mixstyle_hooks, grad_reverse, DomainDiscriminator,
                               dann_lambda, irm_penalty, vrex_penalty, penalty_weight,
                               volpi_perturb, install_style_hooks, advstyle_craft)
import gc
import warnings
warnings.filterwarnings('ignore')

DATA_ROOT = os.getenv('DBCONFORMER_DATA_ROOT', REPO_ROOT)


DATASET_CONFIGS = {
    'BNCI2014001': ('MI', 9, 22, 2, 1001, 250, 144),
    'BNCI2014002': ('MI', 14, 15, 2, 2561, 512, 100),
    'BNCI2014004': ('MI', 9, 3, 2, 1126, 250, 120),
    'BNCI2015001': ('MI', 12, 13, 2, 2561, 512, 200),
    'BNCI2014001-4': ('MI', 9, 22, 4, 1001, 250, 288),
    'MI1-7': ('MI', 7, 59, 2, 750, 250, 200),
    'MI1': ('MI', 5, 59, 2, 750, 250, 200),
    'Zhou2016': ('MI', 4, 14, 2, 1251, 250, -1),
    'Zhou2016_3': ('MI', 4, 14, 3, 1251, 250, -1),
}


def parse_csv(value):
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_int_csv(value):
    return [int(item.strip()) for item in value.split(',') if item.strip()]


def conformer_feature_dim(time_sample_num, emb_size=40):
    patch_count = math.floor((time_sample_num - 99) / 15) + 1
    return emb_size * patch_count


def ensure_dataset_files(data_name, data_root):
    if data_name in {'MI1', 'MI1-7'}:
        return
    data_dir = os.path.join(data_root, 'data', 'BNCI2014001' if data_name == 'BNCI2014001-4' else data_name)
    x_path = os.path.join(data_dir, 'X.npy')
    y_path = os.path.join(data_dir, 'labels.npy')
    if os.path.exists(x_path) and os.path.exists(y_path):
        return

    os.makedirs(data_dir, exist_ok=True)
    from utils.utils import dataset_to_file

    run_cwd = os.getcwd()
    try:
        os.chdir(data_root)
        print(f'[prepare] {data_name}: creating {x_path} and {y_path} via MOABB')
        dataset_to_file('BNCI2014001' if data_name == 'BNCI2014001-4' else data_name, True)
    finally:
        os.chdir(run_cwd)


def build_args(data_name, backbone, cli_args):
    if data_name not in DATASET_CONFIGS:
        raise ValueError(f'Unsupported dataset: {data_name}')
    paradigm, N, chn, class_num, time_sample_num, sample_rate, trial_num = DATASET_CONFIGS[data_name]
    F1, D, F2 = 4, 2, 8
    weight = 1

    args = argparse.Namespace(trial_num=trial_num,
                              time_sample_num=time_sample_num, sample_rate=sample_rate,
                              N=N, chn=chn, class_num=class_num, paradigm=paradigm, data_name=data_name,
                              F1=F1, D=D, F2=F2, weight=weight)

    args.backbone = backbone
    args.method = args.backbone + '_' + data_name
    args.gate_flag = False
    args.posemb_flag = True
    args.chn_atten_flag = True
    args.branch = 'all'
    args.emb_size = 40
    args.spa_dim = 16
    args.transformer_depth_tem = 2 if data_name in {'BNCI2014001', 'BNCI2014004'} else 6
    args.transformer_depth_chn = 2 if data_name in {'BNCI2014001', 'BNCI2014004'} else 6
    args.patch_size = 128 if data_name in {'BNCI2015001', 'BNCI2014002'} else 125
    args.feature_deep_dim = conformer_feature_dim(time_sample_num, emb_size=40)
    args.nBands = 2 if chn % 2 == 0 or data_name == 'BNCI2015001' else 1
    args.in_chans = 1
    args.embed_dims = 64
    args.dropout_rate = 0.25
    args.align = False
    args.dropoutRate = 0.25
    args.lr = cli_args.lr
    args.batch_size = cli_args.batch_size
    args.max_epoch = cli_args.max_epoch
    args.data_env = 'gpu' if torch.cuda.is_available() and cli_args.gpu_id is not None else 'local'
    args.device = torch.device('cuda' if args.data_env == 'gpu' else 'cpu')
    args.data_root = os.path.abspath(cli_args.data_root)
    args.local_dir = os.path.join(args.data_root, 'data', str(data_name)) + '/'
    args.result_dir = cli_args.log_dir
    args.dump_outputs = getattr(cli_args, 'dump_outputs', False)
    args.dump_dir = getattr(cli_args, 'dump_dir', 'results/h2_zeroshot_dumps')
    args.runs_dir = getattr(cli_args, 'runs_dir', 'runs')
    args.adv_train = getattr(cli_args, 'adv_train', False)
    args.adv_eps = getattr(cli_args, 'adv_eps', 0.02)
    args.adv_iter = getattr(cli_args, 'adv_iter', 7)
    args.manifold_at = getattr(cli_args, 'manifold_at', False)
    args.manifold_rank = getattr(cli_args, 'manifold_rank', 8)
    args.manifold_rho_rel = getattr(cli_args, 'manifold_rho_rel', 0.05)
    args.manifold_source = getattr(cli_args, 'manifold_source', 'between_subject')
    args.chanmix_at = getattr(cli_args, 'chanmix_at', False)
    args.chanmix_rho = getattr(cli_args, 'chanmix_rho', 0.1)
    args.swad = getattr(cli_args, 'swad', False)
    args.swad_val_frac = getattr(cli_args, 'swad_val_frac', 0.2)
    args.swad_ns = getattr(cli_args, 'swad_ns', 3)
    args.swad_ne = getattr(cli_args, 'swad_ne', 6)
    args.swad_r = getattr(cli_args, 'swad_r', 1.3)
    args.dg_domain_balanced = getattr(cli_args, 'dg_domain_balanced', False)
    args.dg_k_per_domain = getattr(cli_args, 'dg_k_per_domain', 0)
    args.mixstyle = getattr(cli_args, 'mixstyle', False)
    args.mixstyle_p = getattr(cli_args, 'mixstyle_p', 0.5)
    args.mixstyle_alpha = getattr(cli_args, 'mixstyle_alpha', 0.1)
    args.mixstyle_layers = getattr(cli_args, 'mixstyle_layers', 2)
    args.dann = getattr(cli_args, 'dann', False)
    args.dann_lambda = getattr(cli_args, 'dann_lambda', 1.0)
    args.irm = getattr(cli_args, 'irm', False)
    args.irm_lambda = getattr(cli_args, 'irm_lambda', 100.0)
    args.irm_anneal_iters = getattr(cli_args, 'irm_anneal_iters', 500)
    args.vrex = getattr(cli_args, 'vrex', False)
    args.vrex_beta = getattr(cli_args, 'vrex_beta', 10.0)
    args.vrex_anneal_iters = getattr(cli_args, 'vrex_anneal_iters', 500)
    args.volpi = getattr(cli_args, 'volpi', False)
    args.volpi_gamma = getattr(cli_args, 'volpi_gamma', 1.0)
    args.volpi_iter = getattr(cli_args, 'volpi_iter', 15)
    args.volpi_eta = getattr(cli_args, 'volpi_eta', 1.0)
    args.advstyle = getattr(cli_args, 'advstyle', False)
    args.advstyle_eps = getattr(cli_args, 'advstyle_eps', 1.0)
    args.advstyle_iter = getattr(cli_args, 'advstyle_iter', 5)
    args.advstyle_fgsm = getattr(cli_args, 'advstyle_fgsm', False)
    args.advstyle_p = getattr(cli_args, 'advstyle_p', 0.5)
    args.advstyle_layers = getattr(cli_args, 'advstyle_layers', 1)
    args.advstyle_consistency = getattr(cli_args, 'advstyle_consistency', False)
    args.advstyle_cons_lambda = getattr(cli_args, 'advstyle_cons_lambda', 1.0)
    return args


# -------- Zero-shot LOSO helpers (no target-online adaptation) --------
def collect_target_outputs(loader, model, args):
    """Per-trial target softmax probs + labels for selective-prediction (H2) analysis.

    Mirrors cal_acc_comb's forward path exactly so the dumped probabilities match
    the reported zero-shot accuracy. Strict zero-shot: a pure forward pass on the
    source-trained model, no target statistic is fitted.
    """
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for data in loader:
            inputs, labels = data[0], data[1]
            if args.data_env != 'local':
                inputs = inputs.cuda()
            if args.backbone == 'ADFCNN' or 'Conformer' in args.backbone or 'CTNet' in args.backbone:
                inputs = inputs.unsqueeze(3).permute(0, 3, 1, 2)
            _, outputs = model(inputs)
            probs_all.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())
            labels_all.append(labels.cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(labels_all, axis=0)


def adv_perturb_train(model, x, y, criterion, eps_rel, n_iter):
    """PGD L_inf adversarial example for SOURCE-side adversarial training (Madry et al.).

    Strict zero-shot defense: only source batches are perturbed; the target is never
    touched. eps = eps_rel * batch signal std; model params are frozen while crafting.
    """
    eps = eps_rel * float(x.detach().std())
    if eps == 0.0:
        return x
    alpha = 2.0 * eps / n_iter
    was_training = model.training
    model.eval()  # craft without dropout/BN noise, then restore
    x_orig = x.detach()
    x_adv = (x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)).detach()
    for _ in range(n_iter):
        x_adv.requires_grad_(True)
        _, out = model(x_adv)
        loss = criterion(out, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = (x_adv.detach() + alpha * grad.sign())
        x_adv = (x_orig + torch.clamp(x_adv - x_orig, min=-eps, max=eps)).detach()
    if was_training:
        model.train()
    return x_adv


def build_subject_manifold(X_src, y_src, n_src, rank, source_kind):
    """Between-subject variation basis U for manifold-constrained AT (candidate A).

    STRICT ZERO-SHOT: built ONLY from source subjects. X_src is the concatenation
    of equal per-subject blocks (traintest_split_cross_subject uses np.split), so
    source-subject identity is recovered by equal-split. We take per-(subject,class)
    raw-input means and form SAME-CLASS between-subject mean differences (subtracting
    within the same class cancels class signal, leaving subject-variation). The top-r
    right singular vectors of these differences span the perturbation manifold.

    source_kind='random' returns an orthonormal RANDOM subspace of the same rank --
    the key control proving any robustness gain is due to the *between-subject*
    directions, not merely a low-rank constraint.

    Returns (U  [D, rank] float32 tensor, per_sample_l2  float).
    """
    N = X_src.shape[0]
    D = X_src.shape[1] * X_src.shape[2]
    Xf = X_src.reshape(N, D)
    per_sample_l2 = float(np.sqrt((Xf ** 2).sum(axis=1).mean()))
    if source_kind == 'random':
        rng = np.random.RandomState(0)
        U, _ = np.linalg.qr(rng.randn(D, rank))          # orthonormal random-subspace control
        U = U[:, :rank]
    else:
        assert N % n_src == 0, 'source block split failed: {} trials not divisible by {} source subjects'.format(N, n_src)
        blocks = np.split(Xf, n_src)
        ylab = np.split(y_src.reshape(-1), n_src)
        classes = np.unique(y_src.reshape(-1))
        means = {}                                        # (subject, class) -> mean raw-input vector
        for s in range(n_src):
            for c in classes:
                sel = blocks[s][ylab[s] == c]
                if len(sel):
                    means[(s, c)] = sel.mean(0)
        diffs = []
        for c in classes:
            subs = [s for s in range(n_src) if (s, c) in means]
            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    diffs.append(means[(subs[i], c)] - means[(subs[j], c)])
        Dmat = np.stack(diffs, 0)                         # (n_diff, D)
        _, _, Vt = np.linalg.svd(Dmat, full_matrices=False)
        U = Vt[:rank].T                                   # (D, rank), orthonormal principal directions
    return torch.from_numpy(np.ascontiguousarray(U.astype(np.float32))), per_sample_l2


def manifold_perturb_train(model, x, y, criterion, U, rho, n_iter):
    """AT perturbation CONSTRAINED to the between-subject manifold (replaces L_inf ball).

    PGD ascends in the r-dim coefficient space delta with ||delta||_2 <= rho; the
    input perturbation is U @ delta, an L2-bounded move along the manifold (U is
    orthonormal so ||U delta||_2 == ||delta||_2). Strict zero-shot: U and rho are
    source-only; the target is never perturbed.
    """
    if rho == 0.0:
        return x
    shape = x.shape
    r = U.shape[1]
    alpha = 2.0 * rho / n_iter
    was_training = model.training
    model.eval()
    x_orig = x.detach()
    Ut = U.t()                                            # (r, D)
    delta = torch.randn(shape[0], r, device=x.device)
    delta = delta / delta.norm(dim=1, keepdim=True).clamp_min(1e-8) * rho * torch.rand(shape[0], 1, device=x.device)
    delta = delta.detach()
    for _ in range(n_iter):
        delta.requires_grad_(True)
        _, out = model(x_orig + (delta @ Ut).view(shape))
        loss = criterion(out, y)
        grad = torch.autograd.grad(loss, delta)[0]
        delta = delta.detach() + alpha * grad.sign()
        factor = (rho / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
        delta = (delta * factor).detach()                 # project onto L2 ball radius rho
    if was_training:
        model.train()
    return (x_orig + (delta @ Ut).view(shape)).detach()


def chanmix_perturb_train(model, x, y, criterion, rho, n_iter):
    """AT against channel-MIXING (covariance-drift) perturbations: x -> (I+E)x,
    with a per-sample E in R^{CxC}, ||E||_F <= rho, PGD ascending on E.

    First principles: cross-subject EEG shift is a MULTIPLICATIVE, trial-dependent
    channel mixing of the spatial covariance (montage / impedance / head geometry),
    and the model's adversarial sensitivity concentrates in exactly this C^2
    channel-mix group -- not in candidate A's additive mean-offset subspace
    (h2_manifold_projection_cov: R_chanmix >> additive R_A). So unlike isotropic
    L_inf or the additive manifold, this attacks/defends the geometry the threat
    actually lives in. No source basis is needed: the full C^2 group is the target.
    Strict zero-shot: E is crafted only on SOURCE batches; the target is never
    perturbed and no target statistic is fitted.
    """
    if rho == 0.0:
        return x
    shape = x.shape                                       # (N, 1, C, T) for DBConformer
    N, _, C, T = shape
    xs = x.detach().reshape(N, C, T)
    alpha = 2.0 * rho / n_iter
    was_training = model.training
    model.eval()                                          # craft without dropout noise, then restore
    E = torch.zeros(N, C, C, device=x.device)
    for _ in range(n_iter):
        E = E.detach().requires_grad_(True)
        x_adv = (xs + torch.einsum('nij,njt->nit', E, xs)).reshape(shape)
        _, out = model(x_adv)
        loss = criterion(out, y)
        grad = torch.autograd.grad(loss, E)[0]
        E = E.detach() + alpha * grad.sign()
        enorm = E.reshape(N, -1).norm(dim=1).clamp_min(1e-8)
        E = (E * (rho / enorm).clamp(max=1.0).reshape(N, 1, 1)).detach()   # project onto Frobenius ball
    if was_training:
        model.train()
    return (xs + torch.einsum('nij,njt->nit', E, xs)).reshape(shape).detach()


def data_loader_zeroshot(Xs=None, Ys=None, Xt=None, Yt=None, args=None):
    dset_loaders = {}
    train_bs = args.batch_size

    Xs, Ys = torch.from_numpy(Xs).to(torch.float32), torch.from_numpy(Ys.reshape(-1, )).to(torch.long)
    Xt, Yt = torch.from_numpy(Xt).to(torch.float32), torch.from_numpy(Yt.reshape(-1, )).to(torch.long)
    if 'EEGNet' in args.backbone or 'deep' in args.backbone or 'shallow' in args.backbone:
        Xs = Xs.unsqueeze_(3)
        Xs = Xs.permute(0, 3, 1, 2)
        Xt = Xt.unsqueeze_(3)
        Xt = Xt.permute(0, 3, 1, 2)

    if args.data_env != 'local':
        Xs, Ys, Xt, Yt = Xs.to(args.device), Ys.to(args.device), Xt.to(args.device), Yt.to(args.device)

    data_src = Data.TensorDataset(Xs, Ys)
    data_tar = Data.TensorDataset(Xt, Yt)

    dset_loaders["source"] = Data.DataLoader(data_src, batch_size=train_bs, shuffle=True, drop_last=True)
    dset_loaders["target"] = Data.DataLoader(data_tar, batch_size=train_bs, shuffle=True, drop_last=True)
    dset_loaders["Source"] = Data.DataLoader(data_src, batch_size=train_bs * 3, shuffle=False, drop_last=False)
    dset_loaders["Target"] = Data.DataLoader(data_tar, batch_size=train_bs * 3, shuffle=False, drop_last=False)

    return dset_loaders


def build_source_domains(X_src, n_src):
    """Per-trial SOURCE-subject domain id for multi-domain DG losses (DANN/IRM/VREx).

    Strict zero-shot: derived purely from the source array's block structure. X_src is the
    concatenation of equal per-subject blocks (traintest_split_cross_subject = np.split over
    subjects then pop the target subject), so domain id == block index. The TARGET subject is
    already removed upstream and is never referenced here. Backbone-agnostic (pure numpy).
    """
    N = X_src.shape[0]
    assert N % n_src == 0, \
        'source block split failed: {} trials not divisible by {} source subjects'.format(N, n_src)
    per_block = N // n_src
    return np.repeat(np.arange(n_src, dtype=np.int64), per_block)


class DomainBalancedSource:
    """Infinite domain-balanced SOURCE batch stream for multi-domain DG (DANN/IRM/VREx).

    Holds one shuffled index stream per source domain; each __next__ draws k trials from
    EVERY source domain and concatenates them, yielding (x, y, d) with d the per-sample
    domain id -- so per-domain loss/gradient partitions are clean even when a uniform random
    minibatch would give 1-2 samples per domain. Strict zero-shot: built only from source
    tensors; the target is never referenced. Backbone-agnostic: input reshaping mirrors
    data_loader_zeroshot (EEGNet/deep/shallow get the channel-dim unsqueeze at load time;
    conformer-like backbones are reshaped later in the train loop, exactly as the single-pool
    path). Shuffling is seeded by args.SEED for determinism.
    """
    def __init__(self, X_src, y_src, d_src, args, k_per_domain=0):
        d_src = np.asarray(d_src).reshape(-1)
        domains = np.unique(d_src)
        self.n_dom = int(len(domains))
        self.k = int(k_per_domain) if k_per_domain and int(k_per_domain) > 0 \
            else max(1, int(round(args.batch_size / self.n_dom)))
        self.eff_bs = self.k * self.n_dom
        self.rng = np.random.RandomState(args.SEED)
        need_unsqueeze = ('EEGNet' in args.backbone or 'deep' in args.backbone or 'shallow' in args.backbone)
        Xs = torch.from_numpy(X_src).to(torch.float32)
        if need_unsqueeze:
            Xs = Xs.unsqueeze(3).permute(0, 3, 1, 2)
        Ys = torch.from_numpy(y_src.reshape(-1)).to(torch.long)
        Ds = torch.from_numpy(d_src).to(torch.long)
        if args.data_env != 'local':
            Xs, Ys, Ds = Xs.to(args.device), Ys.to(args.device), Ds.to(args.device)
        self.Xs, self.Ys, self.Ds = Xs, Ys, Ds
        self.idx_by_dom = [np.where(d_src == d)[0] for d in domains]
        self.cursors = [self._fresh(i) for i in range(self.n_dom)]
        self.pos = [0] * self.n_dom

    def _fresh(self, i):
        order = self.idx_by_dom[i].copy()
        self.rng.shuffle(order)
        return order

    def __iter__(self):
        return self

    def __next__(self):
        batch_idx = []
        for i in range(self.n_dom):
            need, picks = self.k, []
            while need > 0:
                cur, p = self.cursors[i], self.pos[i]
                take = cur[p:p + need]
                picks.append(take)
                self.pos[i] = p + len(take)
                need -= len(take)
                if self.pos[i] >= len(cur):
                    self.cursors[i] = self._fresh(i)
                    self.pos[i] = 0
            batch_idx.append(np.concatenate(picks))
        sel = torch.from_numpy(np.concatenate(batch_idx)).long().to(self.Xs.device)
        return self.Xs[sel], self.Ys[sel], self.Ds[sel]


def _conformer_like(args):
    # Backbones whose forward expects an explicit channel-dim via unsqueeze(3).permute,
    # mirroring cal_acc_comb's branch (note 'Conformer' in 'DBConformer' is True).
    return args.backbone == 'ADFCNN' or 'Conformer' in args.backbone or 'CTNet' in args.backbone


def swad_eval_val_loss(loader, model, criterion, args):
    """Mean source-held-out validation loss for the SWAD overfit-aware window criterion.
    Strict zero-shot: this loader holds SOURCE trials only; the target is never seen."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            if args.data_env != 'local':
                inputs = inputs.cuda()
            if _conformer_like(args):
                inputs = inputs.unsqueeze(3).permute(0, 3, 1, 2)
            _, outputs = model(inputs)
            bs = labels.size(0)
            total += float(criterion(outputs, labels)) * bs
            n += bs
    if was_training:
        model.train()
    return total / max(n, 1)


def swad_select_window(losses, ns, ne, r):
    """Overfit-aware window [ts, te] (inclusive) over per-epoch source-val losses.
    Mirrors SWAD's LossValley (Cha et al. 2021): start (ts) once the loss bottoms out
    (the oldest entry of an Ns-window is its minimum); stop (te) once the minimum over an
    Ne-window exceeds r * loss(ts) (overfit onset). If it never converges in-criterion,
    fall back to averaging the final Ns snapshots."""
    T = len(losses)
    if T == 0:
        return 0, -1
    ts = None
    for i in range(ns - 1, T):
        window = losses[i - ns + 1:i + 1]
        if min(window) == window[0]:
            ts = i - ns + 1
            break
    if ts is None:
        ts = max(0, T - ns)
    threshold = losses[ts] * r
    te = T - 1
    for j in range(ts + ne - 1, T):
        if min(losses[j - ne + 1:j + 1]) > threshold:
            te = j
            break
    return ts, te


def swad_average_states(states):
    """Element-wise mean of a list of state_dicts (float tensors only; ints copied)."""
    ref = states[0]
    avg = {}
    for k, v in ref.items():
        if v.is_floating_point():
            acc = torch.zeros_like(v, dtype=torch.float64)
            for s in states:
                acc += s[k].to(torch.float64)
            avg[k] = (acc / len(states)).to(v.dtype)
        else:
            avg[k] = v.clone()
    return avg


def swad_update_bn(loader, model, args):
    """Recompute BatchNorm running stats for the averaged weights via a cumulative
    forward pass over the SOURCE-train loader (averaged BN stats are otherwise stale)."""
    momenta = {}
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            momenta[m] = m.momentum
            m.momentum = None  # cumulative moving average
    if not momenta:
        return
    model.train()
    with torch.no_grad():
        for inputs, _labels in loader:
            if args.data_env != 'local':
                inputs = inputs.cuda()
            if _conformer_like(args):
                inputs = inputs.unsqueeze(3).permute(0, 3, 1, 2)
            model(inputs)
    for m, mom in momenta.items():
        m.momentum = mom


def train_target(args):
    run_cwd = os.getcwd()
    try:
        if args.data_root:
            os.chdir(args.data_root)
        X_src, y_src, X_tar, y_tar = read_mi_combine_tar(args)
    finally:
        os.chdir(run_cwd)
    args.chn = X_src.shape[1]
    args.time_sample_num = X_src.shape[2]
    if args.backbone == 'Conformer':
        args.feature_deep_dim = conformer_feature_dim(args.time_sample_num, emb_size=40)
    if args.backbone == 'FBCNet':
        args.nBands = 2 if args.chn % 2 == 0 or args.data_name == 'BNCI2015001' else 1
    swad_val_loader = None
    if getattr(args, 'swad', False):
        # Hold out a stratified source slice for the SWAD window criterion (strict
        # zero-shot: target untouched). Excluded from training and BN recompute.
        rng = np.random.RandomState(args.SEED)
        y_flat = y_src.reshape(-1)
        val_idx = []
        for c in np.unique(y_flat):
            c_idx = np.where(y_flat == c)[0]
            rng.shuffle(c_idx)
            n_val = max(1, int(round(len(c_idx) * args.swad_val_frac)))
            val_idx.extend(c_idx[:n_val].tolist())
        val_idx = np.array(sorted(val_idx))
        tr_mask = np.ones(len(y_flat), dtype=bool)
        tr_mask[val_idx] = False
        X_val, y_val = X_src[val_idx], y_flat[val_idx]
        X_src, y_src = X_src[tr_mask], y_flat[tr_mask]
        args.log.record('[SWAD] source split: train={} val={} (val_frac={})'.format(
            len(y_src), len(y_val), args.swad_val_frac))
    print('X_src, y_src, X_tar, y_tar:', X_src.shape, y_src.shape, X_tar.shape, y_tar.shape)
    dset_loaders = data_loader_zeroshot(X_src, y_src, X_tar, y_tar, args)
    if getattr(args, 'swad', False):
        Xv = torch.from_numpy(X_val).to(torch.float32)
        yv = torch.from_numpy(y_val.reshape(-1)).to(torch.long)
        if 'EEGNet' in args.backbone or 'deep' in args.backbone or 'shallow' in args.backbone:
            Xv = Xv.unsqueeze(3).permute(0, 3, 1, 2)
        if args.data_env != 'local':
            Xv, yv = Xv.to(args.device), yv.to(args.device)
        swad_val_loader = Data.DataLoader(Data.TensorDataset(Xv, yv),
                                          batch_size=args.batch_size * 3, shuffle=False, drop_last=False)
    # network selection
    if args.backbone == 'EEGNet':
        netF, netC = backbone_net(args, return_type='xy')
    elif args.backbone == 'deep':
        netF, netC = backbone_net_deep(args, return_type='xy')
    elif args.backbone == 'shallow':
        netF, netC = backbone_net_shallow(args, return_type='xy')
    elif args.backbone == 'IFNet':
        netF, netC = backbone_net_ifnet(args, return_type='xy')
    elif args.backbone == 'FBCNet':
        netF = backbone_net_fbcnet(args, return_type='xy')
    elif args.backbone == 'ADFCNN':
        netF, netC = backbone_net_adfcnn(args, return_type='xy')
    elif args.backbone == 'Conformer':
        netF = backbone_net_conformer(args, return_type='xy')
    elif args.backbone == 'FBMSNet':
        netF, netC = backbone_net_fbmsnet(args, return_type='xy')
    elif args.backbone == 'DBConformer':
        netF = backbone_net_dbconformer(args)
    if args.backbone == 'FBCNet' or args.backbone == 'Conformer' or args.backbone == 'DBConformer':
        netF = netF.to(args.device)
        base_network = netF
        optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
    else:
        netF, netC = netF.to(args.device), netC.to(args.device)
        base_network = nn.Sequential(netF, netC)
        optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
        optimizer_c = optim.Adam(netC.parameters(), lr=args.lr)
    if getattr(args, 'mixstyle', False):
        # Backbone-agnostic: hook MixStyle onto the first conv layers; network untouched.
        install_mixstyle_hooks(base_network, args.mixstyle_p, args.mixstyle_alpha, args.mixstyle_layers)
        args.log.record('[MixStyle] p={} alpha={} on first {} conv layers (random shuffle, '
                        'forward-hook; backbone-agnostic, no network edit)'.format(
                            args.mixstyle_p, args.mixstyle_alpha, args.mixstyle_layers))
    style_hooks = []
    if getattr(args, 'advstyle', False):
        # Our new method: adversarial feature-statistic style augmentation (MaxStyle-like).
        style_hooks, _ = install_style_hooks(base_network, args.advstyle_layers, args.advstyle_eps)
        args.log.record('[AdvStyle] feature-statistic style {} on first {} conv layer(s): '
                        'eps={} iter={} p={} (source-only worst-case subject style; backbone-'
                        'agnostic hooks; strict zero-shot, target untouched)'.format(
                            'FGSM' if args.advstyle_fgsm else 'PGD', args.advstyle_layers,
                            args.advstyle_eps, 1 if args.advstyle_fgsm else args.advstyle_iter, args.advstyle_p))
    if args.class_num == 2:
        class_weight = torch.tensor([1., args.weight], dtype=torch.float32, device=args.device)  # class imbalance
        criterion = nn.CrossEntropyLoss(weight=class_weight)
    else:
        criterion = nn.CrossEntropyLoss()
    criterion_dom = nn.CrossEntropyLoss()  # DANN domain loss (domains are balanced -> no reweight)
    max_iter = args.max_epoch * len(dset_loaders["source"])
    interval_iter = max_iter // args.max_epoch
    args.max_iter = max_iter
    if getattr(args, 'manifold_at', False):
        # Source-only manifold basis (strict zero-shot: target never touched).
        U, per_sample_l2 = build_subject_manifold(X_src, y_src, args.N - 1,
                                                  args.manifold_rank, args.manifold_source)
        args.manifold_U = U.to(args.device)
        args.manifold_rho = args.manifold_rho_rel * per_sample_l2
        args.log.record('[manifold-AT] source={} rank={} rho={:.4f} (rho_rel={} x per-sample-L2={:.4f})'.format(
            args.manifold_source, args.manifold_rank, args.manifold_rho, args.manifold_rho_rel, per_sample_l2))
    if getattr(args, 'chanmix_at', False):
        # No source basis needed: the full C^2 channel-mix group is the perturbation set.
        args.log.record('[chanmix-AT] rho={} (Frobenius budget on per-sample channel-mix E in R^{}x{})'.format(
            args.chanmix_rho, args.chn, args.chn))
    # DANN/IRM/VREx need clean per-domain partitions -> they imply the balanced loader.
    dg_balanced = (getattr(args, 'dg_domain_balanced', False) or getattr(args, 'dann', False)
                   or getattr(args, 'irm', False) or getattr(args, 'vrex', False))
    dom_source = None
    domain_head, optimizer_d = None, None  # DANN: built lazily once feature dim is known
    if dg_balanced:
        # Shared DG infra: domain-balanced SOURCE minibatches (strict zero-shot, target
        # untouched). DANN/IRM/VREx consume domains_source; on its own this is plain ERM.
        d_src = build_source_domains(X_src, args.N - 1)
        dom_source = DomainBalancedSource(X_src, y_src, d_src, args, getattr(args, 'dg_k_per_domain', 0))
        args.log.record('[DG] domain-balanced source (strict zero-shot, target untouched): '
                        'n_dom={} k={} eff_bs={}'.format(dom_source.n_dom, dom_source.k, dom_source.eff_bs))
    iter_num = 0
    swad_losses, swad_states = [], []
    base_network.train()
    while iter_num < max_iter:
        if dg_balanced:
            inputs_source, labels_source, domains_source = next(dom_source)
        else:
            try:
                inputs_source, labels_source = next(iter_source)
            except:
                iter_source = iter(dset_loaders["source"])
                inputs_source, labels_source = next(iter_source)
            if inputs_source.size(0) == 1:
                continue
        iter_num += 1
        style_attacked = False  # AdvStyle: whether a worst-case style was crafted this batch
        if 'ADFCNN' in args.backbone or 'Conformer' in args.backbone or args.backbone == 'DBConformer':
            inputs_source = inputs_source.unsqueeze_(3)
            inputs_source = inputs_source.permute(0, 3, 1, 2)
        if getattr(args, 'adv_train', False):
            inputs_source = adv_perturb_train(base_network, inputs_source, labels_source,
                                              criterion, args.adv_eps, args.adv_iter)
        elif getattr(args, 'manifold_at', False):
            inputs_source = manifold_perturb_train(base_network, inputs_source, labels_source,
                                                   criterion, args.manifold_U, args.manifold_rho, args.adv_iter)
        elif getattr(args, 'chanmix_at', False):
            inputs_source = chanmix_perturb_train(base_network, inputs_source, labels_source,
                                                  criterion, args.chanmix_rho, args.adv_iter)
        elif getattr(args, 'volpi', False):
            # Train on x_orig U x_adv (adversarial data augmentation, semantic-bounded).
            x_adv = volpi_perturb(base_network, inputs_source, labels_source, criterion,
                                  args.volpi_gamma, args.volpi_iter, args.volpi_eta)
            inputs_source = torch.cat([inputs_source, x_adv], dim=0)
            labels_source = torch.cat([labels_source, labels_source], dim=0)
        elif getattr(args, 'advstyle', False):
            # Craft worst-case per-instance feature STYLE (mu,sig) on SOURCE via PGD/FGSM;
            # the shared forward below then trains on it (hooks apply the crafted shift).
            # Prob-gated: clean ERM batch otherwise. Target never touched.
            if torch.rand(1, device=inputs_source.device).item() < args.advstyle_p:
                advstyle_craft(base_network, inputs_source, labels_source, criterion, style_hooks,
                               args.advstyle_eps, 1 if args.advstyle_fgsm else args.advstyle_iter)
                style_attacked = True
        # NOTE (Iter-7, reverted): freezing BN on the styled forward (BN-safe) was tested and
        # HURT -- it destroyed the hard-dataset gain (2014004 +2.07 -> -0.29), confirming the
        # styled forward's BN update is part of the regularization mechanism. So BN stays in
        # train mode here (the styled stats SHOULD flow into BN, MixStyle-style).
        features_source, outputs_source = base_network(inputs_source)
        # ---- DG loss assembly (default = plain CE; one DG branch at most) ----
        if getattr(args, 'dann', False):
            if domain_head is None:
                domain_head = DomainDiscriminator(features_source.shape[1], dom_source.n_dom).to(args.device)
                optimizer_d = optim.Adam(domain_head.parameters(), lr=args.lr)
                args.log.record('[DANN] domain head {}->64->{} (source-subject adversary); '
                                'lambda_max={} ramp'.format(features_source.shape[1], dom_source.n_dom, args.dann_lambda))
            lambd = dann_lambda(iter_num, max_iter, args.dann_lambda)
            dom_logits = domain_head(grad_reverse(features_source, lambd))
            classifier_loss = criterion(outputs_source, labels_source) + criterion_dom(dom_logits, domains_source)
        elif getattr(args, 'irm', False) or getattr(args, 'vrex', False):
            ce_list, pen_list = [], []
            for d in torch.unique(domains_source):
                m = domains_source == d
                ce_list.append(criterion(outputs_source[m], labels_source[m]))
                if getattr(args, 'irm', False):
                    pen_list.append(irm_penalty(outputs_source[m], labels_source[m], criterion))
            mean_ce = torch.stack(ce_list).mean()
            if getattr(args, 'irm', False):
                w = penalty_weight(iter_num, args.irm_anneal_iters, args.irm_lambda)
                classifier_loss = mean_ce + w * torch.stack(pen_list).mean()
                if w > 1.0:
                    classifier_loss = classifier_loss / w   # IRMv1 rescaling for magnitude stability
            else:
                beta = penalty_weight(iter_num, args.vrex_anneal_iters, args.vrex_beta)
                classifier_loss = mean_ce + beta * vrex_penalty(ce_list)
        elif getattr(args, 'advstyle', False) and getattr(args, 'advstyle_consistency', False) and style_attacked:
            # Content-preserving variant: learn the TASK from CLEAN features (CE on clean),
            # and use the worst-case style only to enforce prediction INVARIANCE (KL), never
            # to relabel. Motivated by Iter-1: in EEG-MI the feature statistics (mu,sig) ARE
            # the discriminative ERD/ERS signal, so CE-on-styled attacks content. outputs_source
            # above is the STYLED forward (hooks left in attack mode after craft).
            for _h in style_hooks:
                _h.mode = 'off'
            _, out_clean = base_network(inputs_source)
            ce_clean = criterion(out_clean, labels_source)
            logp_styled = torch.log_softmax(outputs_source, dim=1)
            p_clean = torch.softmax(out_clean.detach(), dim=1)
            cons = torch.nn.functional.kl_div(logp_styled, p_clean, reduction='batchmean')
            classifier_loss = ce_clean + args.advstyle_cons_lambda * cons
        else:
            classifier_loss = criterion(outputs_source, labels_source)
        optimizer_f.zero_grad()
        if optimizer_d is not None:
            optimizer_d.zero_grad()
        if args.backbone != 'FBCNet' and args.backbone != 'Conformer' and args.backbone != 'DBConformer':
            optimizer_c.zero_grad()
        classifier_loss.backward()
        optimizer_f.step()
        if optimizer_d is not None:
            optimizer_d.step()
        if args.backbone != 'FBCNet' and args.backbone != 'Conformer' and args.backbone != 'DBConformer':
            optimizer_c.step()
        if getattr(args, 'advstyle', False):
            for _h in style_hooks:
                _h.mode = 'off'   # reset so eval / next-batch clean forwards stay identity
        if iter_num % interval_iter == 0 or iter_num == max_iter:
            # Fair zero-shot model selection: do NOT score the target during
            # training (no test-set peeking, no implicit best-epoch selection).
            # Log the source training loss for progress only. The target is
            # evaluated once after training at the fixed final epoch -- a
            # pre-committed operating point, identical for every backbone.
            log_str = 'Task: {}, Iter:{}/{}; Train Loss = {:.4f}'.format(args.task_str, int(iter_num // len(dset_loaders["source"])), int(max_iter // len(dset_loaders["source"])), classifier_loss.item())
            args.log.record(log_str)
            if getattr(args, 'swad', False):
                # Dense per-epoch snapshot + source-val loss for overfit-aware averaging.
                swad_losses.append(swad_eval_val_loss(swad_val_loader, base_network, criterion, args))
                swad_states.append({k: v.detach().cpu().clone() for k, v in base_network.state_dict().items()})
                base_network.train()
    if getattr(args, 'swad', False) and len(swad_states) > 0:
        ts, te = swad_select_window(swad_losses, args.swad_ns, args.swad_ne, args.swad_r)
        window_states = swad_states[ts:te + 1]
        base_network.load_state_dict(swad_average_states(window_states))
        swad_update_bn(dset_loaders["Source"], base_network, args)  # source-train only
        args.log.record('[SWAD] window ts={} te={} of {} snapshots (n_avg={}); val_loss ts={:.4f} te={:.4f}'.format(
            ts, te, len(swad_losses), len(window_states), swad_losses[ts], swad_losses[te]))
    base_network.eval()
    acc_t_te, _ = cal_acc_comb(dset_loaders["Target"], base_network, args=args)  # strict zero-shot, final epoch only
    print('Test Acc = {:.2f}%'.format(acc_t_te))
    if getattr(args, 'dump_outputs', False):
        probs, labels = collect_target_outputs(dset_loaders["Target"], base_network, args)
        dump_dir = os.path.join(args.dump_dir, str(args.data_name))
        os.makedirs(dump_dir, exist_ok=True)
        dump_path = os.path.join(dump_dir, '{}_S{}_seed{}.npz'.format(args.backbone, args.idt, args.SEED))
        np.savez_compressed(dump_path, probs=probs, labels=labels, subject=args.idt,
                            seed=args.SEED, backbone=args.backbone, dataset=args.data_name, acc=acc_t_te)
        print('[dump] per-trial target outputs -> {} probs={}'.format(dump_path, probs.shape))
    print('saving model...')
    runs_root = getattr(args, 'runs_dir', 'runs')
    run_dir = os.path.join(runs_root, str(args.data_name))
    os.makedirs(run_dir, exist_ok=True)
    ckpt_tag = '' if args.align else '_noEA'
    if getattr(args, 'swad', False):
        ckpt_tag += '_swad'
    for _flag, _tag in [('mixstyle', '_mixstyle'), ('dann', '_dann'), ('irm', '_irm'),
                        ('vrex', '_vrex'), ('volpi', '_volpi'), ('advstyle', '_advstyle')]:
        if getattr(args, _flag, False):
            ckpt_tag += _tag
    torch.save(base_network.state_dict(),
               os.path.join(run_dir, '{}_S{}_seed{}{}.ckpt'.format(args.backbone, args.idt, args.SEED, ckpt_tag)))
    gc.collect()
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return acc_t_te


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run strict zero-shot LOSO MI baselines.')
    parser.add_argument('legacy_gpu_id', nargs='?', default=None, help='Optional legacy positional CUDA device id.')
    parser.add_argument('--datasets', default='BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001')
    parser.add_argument('--backbones', default='EEGNet,shallow,deep,FBCNet,Conformer,DBConformer')
    parser.add_argument('--seeds', default='1,2,3,4,5')
    parser.add_argument('--subjects', default=None, help='Optional comma-separated subject ids for smoke tests.')
    parser.add_argument('--max-epoch', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gpu-id', default=None)
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--log-dir', default='./logs/')
    parser.add_argument('--no-prepare-data', action='store_true')
    parser.add_argument('--dump-outputs', action='store_true',
                        help='Dump per-trial target softmax probs + labels for selective-prediction (H2) analysis.')
    parser.add_argument('--dump-dir', default='results/h2_zeroshot_dumps')
    parser.add_argument('--runs-dir', default='runs', help='Where to save checkpoints (use a separate dir for adv-train).')
    parser.add_argument('--adv-train', action='store_true',
                        help='PGD source-side adversarial training (defense; strict zero-shot, target untouched).')
    parser.add_argument('--adv-eps', type=float, default=0.02, help='AT L_inf budget relative to batch signal std.')
    parser.add_argument('--adv-iter', type=int, default=7, help='PGD iterations for adversarial training.')
    parser.add_argument('--manifold-at', action='store_true',
                        help='Manifold-constrained AT: perturb along between-subject variation manifold (strict zero-shot, source-only).')
    parser.add_argument('--manifold-rank', type=int, default=8, help='Manifold dimension r.')
    parser.add_argument('--manifold-rho-rel', type=float, default=0.05,
                        help='Manifold L2 budget as fraction of per-sample signal L2 norm.')
    parser.add_argument('--manifold-source', default='between_subject', choices=['between_subject', 'random'],
                        help='between_subject = candidate A; random = orthonormal random-subspace CONTROL.')
    parser.add_argument('--chanmix-at', action='store_true',
                        help='Channel-mixing AT: perturb x -> (I+E)x, E in R^{CxC}, ||E||_F<=rho (strict zero-shot, source-only).')
    parser.add_argument('--chanmix-rho', type=float, default=0.1,
                        help='Frobenius-norm budget on the per-sample channel-mix matrix E.')
    parser.add_argument('--swad', action='store_true',
                        help='Faithful SWAD (Cha et al. 2021): dense weight averaging over an '
                             'overfit-aware window picked by SOURCE-held-out validation loss. '
                             'Strict zero-shot: target is never touched.')
    parser.add_argument('--swad-val-frac', type=float, default=0.2,
                        help='Fraction of source trials held out (stratified) for the SWAD window criterion.')
    parser.add_argument('--swad-ns', type=int, default=3, help='SWAD optimum patience N_s (in epochs).')
    parser.add_argument('--swad-ne', type=int, default=6, help='SWAD overfit patience N_e (in epochs).')
    parser.add_argument('--swad-r', type=float, default=1.3, help='SWAD tolerance ratio r.')
    parser.add_argument('--dg-domain-balanced', action='store_true',
                        help='Shared DG infra: domain-balanced SOURCE minibatches (one stream per '
                             'source subject; k trials/domain/batch, balanced per-domain partitions). '
                             'Strict zero-shot: target untouched. Backbone-agnostic. Plain CE on its '
                             'own; DANN/IRM/VREx add their penalty on top.')
    parser.add_argument('--dg-k-per-domain', type=int, default=0,
                        help='Trials drawn per source domain per batch (0 = auto: round(batch_size / n_domains)).')
    # ---- Tier1 training-time DG baselines (backbone-agnostic; models/dg_methods.py) ----
    parser.add_argument('--mixstyle', action='store_true',
                        help='MixStyle (Zhou 2021): mix conv feature statistics across the batch '
                             '(random shuffle; forward-hooks, no network edit). Single-pool loader.')
    parser.add_argument('--mixstyle-p', type=float, default=0.5, help='MixStyle apply probability.')
    parser.add_argument('--mixstyle-alpha', type=float, default=0.1, help='MixStyle Beta(alpha, alpha).')
    parser.add_argument('--mixstyle-layers', type=int, default=2,
                        help='Apply MixStyle after the first N conv layers of the backbone.')
    parser.add_argument('--dann', action='store_true',
                        help='DANN (Ganin 2015): source-subject adversary via GRL (implies domain-balanced '
                             'loader). Strict zero-shot: no unlabeled target.')
    parser.add_argument('--dann-lambda', type=float, default=1.0, help='DANN GRL weight ceiling (ramped).')
    parser.add_argument('--irm', action='store_true',
                        help='IRMv1 (Arjovsky 2019): invariant-predictor gradient penalty (implies '
                             'domain-balanced loader).')
    parser.add_argument('--irm-lambda', type=float, default=100.0, help='IRM penalty weight after anneal.')
    parser.add_argument('--irm-anneal-iters', type=int, default=500, help='IRM warm-up iters (penalty=1 before).')
    parser.add_argument('--vrex', action='store_true',
                        help='VREx (Krueger 2021): penalise variance of per-domain risks (implies '
                             'domain-balanced loader).')
    parser.add_argument('--vrex-beta', type=float, default=10.0, help='VREx risk-variance weight after anneal.')
    parser.add_argument('--vrex-anneal-iters', type=int, default=500, help='VREx warm-up iters (penalty=1 before).')
    parser.add_argument('--volpi', action='store_true',
                        help='Volpi/ADA (Volpi 2018): train on x_orig U semantic-bounded adversarial x_adv. '
                             'Single-pool loader; strict zero-shot, target untouched.')
    parser.add_argument('--volpi-gamma', type=float, default=1.0, help='Volpi semantic (feature) constraint weight.')
    parser.add_argument('--volpi-iter', type=int, default=15, help='Volpi inner gradient-ascent steps.')
    parser.add_argument('--volpi-eta', type=float, default=1.0, help='Volpi inner step size.')
    # ---- AdvStyle: our new method -- adversarial feature-statistic style augmentation ----
    parser.add_argument('--advstyle', action='store_true',
                        help='AdvStyle (ours): PGD/FGSM worst-case per-instance feature STYLE (mu,sig) '
                             'augmentation on source (MixStyle->MaxStyle for EEG subject style). '
                             'Strict zero-shot: source-only craft, clean forward at inference.')
    parser.add_argument('--advstyle-eps', type=float, default=1.0,
                        help='Style budget as a fraction of the per-batch style spread (ratio space).')
    parser.add_argument('--advstyle-iter', type=int, default=5, help='AdvStyle PGD inner steps.')
    parser.add_argument('--advstyle-fgsm', action='store_true', help='Use single-step FGSM instead of PGD.')
    parser.add_argument('--advstyle-p', type=float, default=0.5, help='Per-batch probability of applying the style attack.')
    parser.add_argument('--advstyle-layers', type=int, default=1,
                        help='Apply the style attack after the first N conv layers of the backbone.')
    parser.add_argument('--advstyle-consistency', action='store_true',
                        help='Content-preserving AdvStyle: CE on the CLEAN forward + KL(clean||styled) '
                             'invariance instead of CE on the styled forward (the worst-case style never '
                             'relabels). For EEG where (mu,sig) carry the discriminative signal.')
    parser.add_argument('--advstyle-cons-lambda', type=float, default=1.0,
                        help='Weight of the style-invariance KL term in --advstyle-consistency.')
    parser.add_argument('--summary-csv', default='results/loso_zeroshot_summary.csv',
                        help='Output CSV for the per-(dataset,backbone) summary (use a separate path '
                             'for SWAD/DG runs so the ERM baseline is not overwritten).')
    cli_args = parser.parse_args()
    _exclusive = [cli_args.adv_train, cli_args.manifold_at, cli_args.chanmix_at,
                  cli_args.swad, cli_args.dg_domain_balanced, cli_args.mixstyle,
                  cli_args.dann, cli_args.irm, cli_args.vrex, cli_args.volpi, cli_args.advstyle]
    if sum(bool(x) for x in _exclusive) > 1:
        parser.error('--adv-train / --manifold-at / --chanmix-at / --swad / --dg-domain-balanced / '
                     '--mixstyle / --dann / --irm / --vrex / --volpi / --advstyle are mutually '
                     'exclusive (each owns a distinct train-loop path).')
    if cli_args.gpu_id is None and cli_args.legacy_gpu_id is not None:
        cli_args.gpu_id = cli_args.legacy_gpu_id
    # Must set before ANY torch CUDA call (e.g. torch.cuda.is_available in build_args),
    # otherwise CUDA inits on physical GPU0 and CUDA_VISIBLE_DEVICES is ignored.
    if cli_args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cli_args.gpu_id)

    cpu_num = 8
    torch.set_num_threads(cpu_num)
    data_name_list = parse_csv(cli_args.datasets)
    backbone_list = parse_csv(cli_args.backbones)
    seed_list = parse_int_csv(cli_args.seeds)
    subject_list = parse_int_csv(cli_args.subjects) if cli_args.subjects else None
    dct = pd.DataFrame(columns=['dataset', 'avg', 'std', 's0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13'])
    skip_data_names = {'MI1', 'MI1-7'}
    summary_rows = []

    for data_name in data_name_list:
        if data_name in skip_data_names:
            print(f'[skip] {data_name} is unavailable for moabb download now, skip for now.')
            continue
        if not cli_args.no_prepare_data:
            ensure_dataset_files(data_name, os.path.abspath(cli_args.data_root))

        for backbone in backbone_list:
            args = build_args(data_name, backbone, cli_args)
            total_acc = []
            run_subjects = subject_list if subject_list is not None else list(range(args.N))
            for s in seed_list:
                args.SEED = s
                fix_random_seed(args.SEED)
                torch.backends.cudnn.deterministic = True
                args.data = data_name
                print(args.data)
                print(args.method)
                print(args.SEED)
                print(args)
                my_log = LogRecord(args)
                my_log.log_init()
                my_log.record('=' * 50 + '\n' + os.path.basename(__file__) + '\n' + '=' * 50)
                sub_acc_all = np.full(args.N, np.nan)
                for idt in run_subjects:
                    args.idt = idt
                    source_str = 'Except_S' + str(idt)
                    target_str = 'S' + str(idt)
                    args.task_str = source_str + '_2_' + target_str
                    info_str = '\n========================== Transfer to ' + target_str + ' =========================='
                    print(info_str)
                    my_log.record(info_str)
                    args.log = my_log
                    sub_acc_all[idt] = train_target(args)
                print('Sub acc: ', np.round(sub_acc_all, 3))
                print('Avg acc: ', np.round(np.nanmean(sub_acc_all), 3))
                total_acc.append(sub_acc_all)
                acc_sub_str = str(np.round(sub_acc_all, 3).tolist())
                acc_mean_str = str(np.round(np.nanmean(sub_acc_all), 3).tolist())
                args.log.record("\n==========================================")
                args.log.record(acc_sub_str)
                args.log.record(acc_mean_str)
            args.log.record('\n' + '#' * 20 + 'final results' + '#' * 20)
            print(str(total_acc))
            args.log.record(str(total_acc))
            subject_mean = np.round(np.nanmean(total_acc, axis=0), 5)
            seed_means = np.nanmean(total_acc, axis=1)
            total_mean = np.round(np.nanmean(seed_means), 5)
            total_std = np.round(np.nanstd(seed_means), 5)
            print(subject_mean)
            print(args.method)
            print(total_mean)
            print(total_std)
            args.log.record(str(subject_mean))
            args.log.record(str(total_mean))
            args.log.record(str(total_std))

            row = {'dataset': data_name, 'backbone': backbone, 'avg': total_mean, 'std': total_std}
            for idx, value in enumerate(subject_mean):
                row[f's{idx}'] = value
            summary_rows.append(row)
            summary_csv = getattr(cli_args, 'summary_csv', 'results/loso_zeroshot_summary.csv')
            os.makedirs(os.path.dirname(summary_csv) or '.', exist_ok=True)
            pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
