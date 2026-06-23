#!/usr/bin/env python3
"""WHERE in the trained DBConformer does cross-subject STYLE live, and is it SEPARABLE
   from class CONTENT?  -- an evidence-based choice of the AdvStyle depth (not random).

Why this probe. AdvStyle perturbs per-token feature statistics (style = channel-wise
mu/sigma over the token axis). Adversarially flattening the decision along those style
directions HELPS cross-subject generalization ONLY where the style (i) actually encodes the
SUBJECT nuisance (otherwise there is nothing transferable to remove) AND (ii) is NOT itself
class-discriminative (otherwise perturbing it attacks the ERD/ERS CONTENT, not the subject
frame -- the failure mode of an image-style transplant on EEG). The current AdvStyle hook
sits at the FIRST 1x1 conv -- the shallowest possible point, where style and content are most
entangled. This probe settles, layer by layer, whether a DEEPER token statistic is a cleaner
style (more subject, less class) BEFORE committing any GPU training run.

Per depth, from the per-trial style vector s = [mean_token(f) ; std_token(f)] we measure:
  style_subj_acc  : linear subject-id decodability of s among SOURCE subjects (stratified CV).
                    HIGH => the style carries subject nuisance (transferable lever exists here).
  style_class_acc : LOSO class decodability of s (source-train, target-test).
                    HIGH => the style carries CONTENT => perturbing it destroys the signal.
  feat_class_acc  : LOSO class decodability of the token-mean-pooled feature (content reference;
                    is there usable discriminative signal at this depth at all?).
  sep_index = style_subj_acc - style_class_acc.

Read-out. A depth is a GOOD AdvStyle target iff style_subj_acc >> chance(=1/n_src) AND
style_class_acc ~= chance. If the shallow conv has HIGH style_class_acc (style==content) and a
deeper token has high subject / chance class, that is the evidence for going deep -- and the
reverse justifies the current shallow placement. Either way the choice is grounded.

Depths (DBConformer forward path):
  D0_input     raw x                (B, C, T)   token=time,  chan=electrode  [input level, ties to prior probes]
  D1_sconv     Stem.sconv out       (B, 40, T)  token=time,  chan=conv       [== current AdvStyle hook]
  D2_embed     patch embedding      (B, P, 40)  token=patch, chan=embed      [after full spatio-temporal stem]
  D3_temporal  temporal transformer (B, P, 40)  token=patch, chan=embed      [temporal-branch tokens]
  D4_spatial   spatial transformer  (B, C, 40)  token=chan,  chan=embed      [spatial-branch tokens]

Strict zero-shot. The model is the CLEAN ERM `_noEA` checkpoint (an AdvStyle model would be
circular). Subject-id CV uses SOURCE subjects only; class LOSO trains on source and tests on the
held-out target. Hooks only READ activations; nothing is fit on the target.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.DBConformer import DBConformer  # noqa: E402
from utils.dataloader import data_process  # noqa: E402
from scripts.diagnostics.diagnose_mi_data import ensure_dir, write_csv  # noqa: E402

import argparse as _ap

# (paradigm, N, chn, class_num, time_sample_num, sample_rate, trial_num) -- mirrors LOSO script.
DATASET_CONFIGS = {
    'BNCI2014001': ('MI', 9, 22, 2, 1001, 250, 144),
    'BNCI2014002': ('MI', 14, 15, 2, 2561, 512, 100),
    'BNCI2014004': ('MI', 9, 3, 2, 1126, 250, 120),
    'BNCI2015001': ('MI', 12, 13, 2, 2561, 512, 200),
}


def build_args(dataset: str) -> _ap.Namespace:
    """Replicate the LOSO script's build_args defaults needed to instantiate DBConformer."""
    _, N, chn, class_num, T, srate, trial_num = DATASET_CONFIGS[dataset]
    a = _ap.Namespace()
    a.data = dataset
    a.data_name = dataset
    a.backbone = 'DBConformer'
    a.N, a.chn, a.class_num = N, chn, class_num
    a.time_sample_num = T
    a.gate_flag = False
    a.posemb_flag = True
    a.chn_atten_flag = True
    a.branch = 'all'
    a.emb_size = 40
    a.spa_dim = 16
    a.transformer_depth_tem = 2 if dataset in {'BNCI2014001', 'BNCI2014004'} else 6
    a.transformer_depth_chn = 2 if dataset in {'BNCI2014001', 'BNCI2014004'} else 6
    a.patch_size = 128 if dataset in {'BNCI2015001', 'BNCI2014002'} else 125
    return a


# depth name -> (module attribute path or None for input, token_axis, chan_axis)
DEPTHS = [
    ('D0_input',    None,                   2, 1),
    ('D1_sconv',    'embedding.stem.sconv', 2, 1),
    ('D2_embed',    'embedding',            1, 2),
    ('D3_temporal', 'temporal_transformer', 1, 2),
    ('D4_spatial',  'spatial_transformer',  1, 2),
]


def _get_module(model, path):
    m = model
    for p in path.split('.'):
        m = getattr(m, p)
    return m


@torch.no_grad()
def extract(model, X, device, chunk=256):
    """Forward X (numpy [n,C,T]) once; return per-depth (style[n,2c], pooled[n,c]) numpy."""
    captured = {}
    handles = []
    for name, path, _, _ in DEPTHS:
        if path is None:
            continue
        mod = _get_module(model, path)
        handles.append(mod.register_forward_hook(
            lambda m, inp, out, nm=name: captured.__setitem__(nm, out)))

    style = {name: [] for name, *_ in DEPTHS}
    pooled = {name: [] for name, *_ in DEPTHS}
    n = X.shape[0]
    for i in range(0, n, chunk):
        xb = torch.from_numpy(X[i:i + chunk]).to(torch.float32).to(device)
        captured.clear()
        captured['D0_input'] = xb
        model(xb)
        for name, _, tok, _ in DEPTHS:
            f = captured[name]
            mu = f.mean(dim=tok)
            sd = f.std(dim=tok, unbiased=False)
            style[name].append(torch.cat([mu, sd], dim=1).cpu().numpy())
            pooled[name].append(mu.cpu().numpy())
    for h in handles:
        h.remove()
    return ({k: np.concatenate(v, 0) for k, v in style.items()},
            {k: np.concatenate(v, 0) for k, v in pooled.items()})


def _lda():
    return LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')


def subj_cv_acc(feat, subj):
    """Subject-id decodability among SOURCE subjects via 5-fold stratified CV."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accs = []
    for tr, te in skf.split(feat, subj):
        clf = _lda().fit(feat[tr], subj[tr])
        accs.append(clf.score(feat[te], subj[te]))
    return float(np.mean(accs))


def loso_acc(feat_src, y_src, feat_tar, y_tar):
    return float(_lda().fit(feat_src, y_src).score(feat_tar, y_tar))


def main():
    p = argparse.ArgumentParser(description='Layer-resolved subject-vs-class style separability in DBConformer.')
    p.add_argument('--datasets', default='BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001')
    p.add_argument('--seed', type=int, default=1, help='checkpoint seed to load (clean runs/).')
    p.add_argument('--runs-dir', default='runs')
    p.add_argument('--results-dir', default='results')
    p.add_argument('--gpu-id', type=int, default=0)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.results_dir) / 'diagnostics' / 'deep_token_style'
    ensure_dir(out_dir)

    rows, summary = [], []
    for dataset in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        a = build_args(dataset)
        N = a.N
        X_all, y_all, num_subjects, *_ = data_process(a, dataset)
        X_all = np.asarray(X_all, dtype=np.float32)
        y_all = np.asarray(y_all).reshape(-1).astype(int)
        assert num_subjects == N, f'{dataset}: N mismatch {num_subjects} vs {N}'
        Xs = np.split(X_all, N, axis=0)       # per-subject blocks (equal trials)
        ys = np.split(y_all, N, axis=0)
        print(f'[load] {dataset}: {X_all.shape} -> {N} subjects x {Xs[0].shape[0]} trials', flush=True)

        # accumulate per-depth metrics over folds
        acc = {name: {'subj': [], 'style_cls': [], 'feat_cls': []} for name, *_ in DEPTHS}
        for t in range(N):
            ckpt = Path(args.runs_dir) / dataset / f'DBConformer_S{t}_seed{args.seed}_noEA.ckpt'
            if not ckpt.exists():
                print(f'[skip] missing {ckpt}', flush=True)
                continue
            model = DBConformer(a, emb_size=a.emb_size, tem_depth=a.transformer_depth_tem,
                                chn_depth=a.transformer_depth_chn, chn=a.chn, n_classes=a.class_num)
            model.load_state_dict(torch.load(ckpt, map_location='cpu'))
            model.to(device).eval()

            srcs = [s for s in range(N) if s != t]
            X_src = np.concatenate([Xs[s] for s in srcs], 0)
            y_src = np.concatenate([ys[s] for s in srcs], 0)
            subj_src = np.concatenate([np.full(Xs[s].shape[0], s) for s in srcs], 0)

            style_s, pool_s = extract(model, X_src, device)
            style_t, pool_t = extract(model, Xs[t], device)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            for name, *_ in DEPTHS:
                sa = subj_cv_acc(style_s[name], subj_src)
                sc = loso_acc(style_s[name], y_src, style_t[name], ys[t])
                fc = loso_acc(pool_s[name], y_src, pool_t[name], ys[t])
                acc[name]['subj'].append(sa)
                acc[name]['style_cls'].append(sc)
                acc[name]['feat_cls'].append(fc)
                rows.append({'dataset': dataset, 'target': t, 'seed': args.seed, 'depth': name,
                             'style_subj_acc': round(sa, 6), 'style_class_acc': round(sc, 6),
                             'feat_class_acc': round(fc, 6), 'n_src': len(srcs)})
            print(f'[fold] {dataset}-s{t}: ' + ' | '.join(
                f"{n}(subj{acc[n]['subj'][-1]:.2f}/cls{acc[n]['style_cls'][-1]:.2f}/feat{acc[n]['feat_cls'][-1]:.2f})"
                for n, *_ in DEPTHS), flush=True)

        chance = 1.0 / (N - 1)
        for name, *_ in DEPTHS:
            if not acc[name]['subj']:
                continue
            sm = float(np.mean(acc[name]['subj']))
            cm = float(np.mean(acc[name]['style_cls']))
            fm = float(np.mean(acc[name]['feat_cls']))
            s = {'dataset': dataset, 'depth': name, 'n_subjects': N,
                 'subj_chance': round(chance, 4),
                 'style_subj_mean': round(sm, 6), 'style_class_mean': round(cm, 6),
                 'feat_class_mean': round(fm, 6), 'sep_index': round(sm - cm, 6)}
            summary.append(s)
            print(f'[summary] {dataset} {name}: subj={sm:.3f}(chance {chance:.3f}) '
                  f'style_cls={cm:.3f} feat_cls={fm:.3f} sep={sm-cm:+.3f}', flush=True)

    write_csv(out_dir / 'deep_token_style_results.csv', rows)
    write_csv(out_dir / 'deep_token_style_summary.csv', summary)
    print(f'[done] wrote to {out_dir}', flush=True)
    print('[read-out] AdvStyle target depth = high style_subj_mean (>>chance) AND low style_class_mean '
          '(~majority). High style_class_mean => style==content there (perturbing it eats signal).', flush=True)


if __name__ == '__main__':
    main()
