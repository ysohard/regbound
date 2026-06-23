#!/usr/bin/env python3
"""Is there cross-subject DISCRIMINATIVE spectral structure that the wideband (8-30 Hz)
   covariance -- the representation behind the +1.5 band -- throws away?  (tangent+LDA)

Motivation. All prior style probes (Probe-1, manifold-AT, covariance-transport, style-
sensitivity) operated on a FIXED 8-30 Hz bandpass covariance, i.e. the spatial axis only.
That is the vision-transplant view of "style" (per-channel feature statistics). EEG style
also lives in the SPECTRUM: individual mu/beta PEAK FREQUENCY (8-13 Hz, varies by subject),
1/f slope, peak bandwidth -- and ERD/ERS is defined at each subject's OWN rhythm. Wideband
8-30 Hz filtering was DESIGNED to be robust to individual peak frequency, so it may have
already absorbed (or DILUTED) this. This probe settles, cheaply, whether spectral style is
a live lever at all, BEFORE designing any spectral-style augmentation:

  Q1  Does a FILTER-BANK tangent representation (sub-band covariances concatenated) beat the
      single wideband one for cross-subject LOSO?  FB >> wideband  =>  discriminative
      spectral structure is being thrown away  =>  spectral style is worth pursuing.
      FB ~= wideband  =>  wideband already absorbs it  =>  spectral axis is dead too.
  Q2  Where does it sit (per-band LOSO acc) -- is one narrow band carrying it, or is the gain
      from combining bands (the cross-band profile = the spectral "style")?

Strict zero-shot: every band's reference (Riemannian mean) is the SOURCE mean; target only
projected. No target statistic fitted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import (  # noqa: E402
    DATASET_SPECS,
    bandpass,
    covariances,
    encode_labels,
    ensure_dir,
    experimental_indices,
    riemannian_mean,
    tangent_features,
    write_csv,
)
from scripts.diagnostics.mcid_channel_invariance_probe import (  # noqa: E402
    parse_csv_list,
    parse_int_csv,
)

# MI-relevant sub-bands (Hz). Wideband 8-30 is the incumbent (the +1.5-band representation).
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30)]
WIDEBAND = (8, 30)


def per_subject_band_covs(dataset: str, data_root: Path, bands):
    """Load X once; return {subject: {band: covs}} and {subject: labels}. Covariances are
    trace-normalized per band so band scale does not dominate the tangent features."""
    spec = DATASET_SPECS[dataset]
    dd = data_root / "data" / dataset
    labels_full = np.load(dd / "labels.npy", allow_pickle=True)
    X_full = np.load(dd / "X.npy", mmap_mode="r")
    sel, subj_ids = experimental_indices(dataset, labels_full)
    y_enc, _ = encode_labels(labels_full[sel])
    X = np.asarray(X_full[sel], dtype=np.float64)

    covs_by_subj: dict[int, dict[tuple, np.ndarray]] = {}
    labels_by_subj: dict[int, np.ndarray] = {}
    for s in range(spec.subjects):
        pos = np.where(subj_ids == s)[0]
        labels_by_subj[s] = y_enc[pos]
        covs_by_subj[s] = {b: covariances(bandpass(X[pos], spec.sfreq, b[0], b[1])) for b in bands}
        print(f"[geom] {dataset}-s{s}: {len(pos)} trials x {len(bands)} bands", flush=True)
    return covs_by_subj, labels_by_subj


def _loso_acc(covs_by_subj, labels_by_subj, target, band_list) -> float:
    """Concatenate tangent features over band_list (each wrt its SOURCE Riemannian mean)."""
    sources = [s for s in covs_by_subj if s != target]
    src_feats, tgt_feats = [], []
    for b in band_list:
        src_covs = np.concatenate([covs_by_subj[s][b] for s in sources], axis=0)
        ref = riemannian_mean(np.asarray([riemannian_mean(covs_by_subj[s][b]) for s in sources]))
        src_feats.append(tangent_features(src_covs, ref))
        tgt_feats.append(tangent_features(covs_by_subj[target][b], ref))
    src_y = np.concatenate([labels_by_subj[s] for s in sources], axis=0)
    Xs = np.concatenate(src_feats, axis=1)
    Xt = np.concatenate(tgt_feats, axis=1)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xs, src_y)
    return float(lda.score(Xt, labels_by_subj[target]))


def main() -> None:
    p = argparse.ArgumentParser(description="Filter-bank spectral probe: is spectral discriminative structure thrown away by wideband?")
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    p.add_argument("--subjects", default=None)
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "covstyle_probe"
    ensure_dir(out_dir)
    subject_filter = parse_int_csv(args.subjects) if args.subjects else None
    all_bands = BANDS + [WIDEBAND]

    rows, summary = [], []
    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset}", flush=True)
        covs_by_subj, labels_by_subj = per_subject_band_covs(dataset, data_root, all_bands)
        targets = subject_filter if subject_filter is not None else sorted(covs_by_subj)
        wide_accs, fb_accs, band_accs = [], [], {b: [] for b in BANDS}
        for t in targets:
            wide = _loso_acc(covs_by_subj, labels_by_subj, t, [WIDEBAND])
            fb = _loso_acc(covs_by_subj, labels_by_subj, t, BANDS)
            per_band = {b: _loso_acc(covs_by_subj, labels_by_subj, t, [b]) for b in BANDS}
            wide_accs.append(wide); fb_accs.append(fb)
            for b in BANDS:
                band_accs[b].append(per_band[b])
            row = {"dataset": dataset, "subject": t, "wideband_acc": round(wide, 6),
                   "filterbank_acc": round(fb, 6), "fb_gain": round(fb - wide, 6)}
            row.update({f"band_{b[0]}_{b[1]}": round(per_band[b], 6) for b in BANDS})
            rows.append(row)
            print(f"[probe] {dataset}-s{t}: wide={wide:.3f} FB={fb:.3f} ({fb-wide:+.3f}) "
                  f"bands=" + ",".join(f"{b[0]}-{b[1]}:{per_band[b]:.2f}" for b in BANDS), flush=True)
        wide_m, fb_m = float(np.mean(wide_accs)), float(np.mean(fb_accs))
        s = {"dataset": dataset, "n_subjects": len(targets),
             "wideband_mean": round(wide_m, 6), "filterbank_mean": round(fb_m, 6),
             "fb_mean_gain": round(fb_m - wide_m, 6),
             "fb_worst": round(float(np.min(fb_accs)), 6), "wide_worst": round(float(np.min(wide_accs)), 6)}
        s.update({f"band_{b[0]}_{b[1]}_mean": round(float(np.mean(band_accs[b])), 6) for b in BANDS})
        summary.append(s)
        print(f"[summary] {s}", flush=True)

    write_csv(out_dir / "filterbank_results.csv", rows)
    write_csv(out_dir / "filterbank_summary.csv", summary)
    print(f"[done] wrote filter-bank probe to {out_dir}", flush=True)
    print("[go/no-go] spectral style is LIVE if fb_mean_gain > 0 consistently (wideband throws away "
          "discriminative spectral structure). If fb ~= wideband across datasets, the spectral axis is "
          "absorbed by wideband too -> spectral style is also dead.", flush=True)


if __name__ == "__main__":
    main()
