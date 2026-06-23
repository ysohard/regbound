#!/usr/bin/env python3
"""
Preprocess Cho2017 (GigaScience 2017 MI dataset) for DBConformer.

Output layout  data/Cho2017/
  X.npy        float32  (N_trials, 64, 768)  bandpass-filtered + resampled epochs
  labels.npy   object   (N_trials,)           'left_hand' / 'right_hand'
  subjects.npy int64    (N_trials,)           0-indexed subject ID per trial
  meta.json    dict     paradigm / sfreq / filter / class / per-subject counts

Zero-leakage contract
---------------------
Same guarantees as prep_physionet_mi.py:
1. MOABB MotorImagery.get_data() applies bandpass [8, 32] Hz and resampling to
   256 Hz per epoch independently — no cross-trial or cross-subject contamination.
2. No normalization, centering, or scaling is applied here.
   EA is computed downstream inside the LOSO loop on already-split subsets.
3. subjects.npy carries per-trial subject ownership for strict LOSO enforcement.

Note: MOABB prints "Trials demeaned and stacked with zero buffer -- edge effects
present" for Cho2017. This is a known MOABB message about how the raw continuous
.mat data is reconstructed internally; it does not affect the output epochs which
are extracted from the correct trial windows.

Usage
-----
    python scripts/prep_cho2017.py           # all 52 subjects
    python scripts/prep_cho2017.py --smoke   # subjects [1, 2, 3]
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]

# Cho2017 raw .mat files are in the standard MNE gigadb cache
_GIGADB_DATA = "/home/ubuntu/mne_data"
os.environ.setdefault("MNE_DATA", _GIGADB_DATA)

SFREQ      = 256.0        # downsample from 512 Hz original
FMIN, FMAX = 8.0, 32.0   # MI band, consistent with all other MI datasets
CLASSES    = ["left_hand", "right_hand"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess Cho2017 → data/Cho2017/")
    p.add_argument("--smoke", action="store_true",
                   help="Quick check on subjects [1, 2, 3] only.")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "Cho2017"),
                   help="Output directory (default: ./data/Cho2017).")
    return p


def export(subjects: list[int], out_dir: Path) -> None:
    import moabb.datasets as D
    from moabb.paradigms import MotorImagery

    dataset  = D.Cho2017()
    paradigm = MotorImagery(
        events=CLASSES,
        n_classes=len(CLASSES),
        resample=SFREQ,
    )
    assert paradigm.filters == [[FMIN, FMAX]], (
        f"Unexpected filters {paradigm.filters}, expected [[8, 32]]."
    )

    all_X, all_y, all_subj = [], [], []
    failed: list[int] = []
    trials_per_subject: dict[int, int] = {}

    for idx, sid in enumerate(subjects):
        try:
            X_s, y_s, _ = paradigm.get_data(dataset, subjects=[sid])
            got = set(y_s.tolist())
            unexpected = got - set(CLASSES)
            if unexpected:
                raise ValueError(f"Unexpected classes {unexpected}")
            if len(got) < 2:
                raise ValueError(f"Only {got} found — need both classes.")

            n = len(y_s)
            all_X.append(X_s.astype(np.float32))
            all_y.append(y_s.astype(object))
            all_subj.append(np.full(n, idx, dtype=np.int64))
            trials_per_subject[idx] = int(n)
            print(f"  [S{sid:03d} idx={idx}] OK  trials={n}  "
                  f"shape={X_s.shape}  classes={sorted(got)}", flush=True)
        except Exception as exc:
            print(f"  [S{sid:03d} idx={idx}] SKIP  reason: {exc}", flush=True)
            failed.append(sid)

    if not all_X:
        raise RuntimeError("No subjects loaded successfully.")

    X       = np.concatenate(all_X,    axis=0)
    labels  = np.concatenate(all_y,    axis=0)
    subj_id = np.concatenate(all_subj, axis=0)

    final_classes = sorted(set(labels.tolist()))
    assert final_classes == sorted(CLASSES), (
        f"Final labels mismatch: {final_classes}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy",        X)
    np.save(out_dir / "labels.npy",   labels)
    np.save(out_dir / "subjects.npy", subj_id)

    n_ok = len(subjects) - len(failed)
    meta = {
        "dataset":            "Cho2017",
        "paradigm":           "MotorImagery",
        "source_dataset":     "Cho2017 (GigaScience, 52 subjects, 512 Hz → 256 Hz)",
        "classes":            sorted(CLASSES),
        "n_subjects":         n_ok,
        "failed_subject_ids": failed,
        "n_channels":         int(X.shape[1]),
        "n_times":            int(X.shape[2]),
        "sfreq":              SFREQ,
        "fmin":               FMIN,
        "fmax":               FMAX,
        "tmin":               0.0,
        "subject_ids":        [s for s in subjects if s not in failed],
        "trials_per_subject": {int(k): v for k, v in trials_per_subject.items()},
        "leakage_notes": (
            "Bandpass and resample applied per-epoch by MOABB — no cross-trial "
            "or cross-subject contamination. No normalization applied here. "
            "EA is applied downstream post-LOSO-split."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n[done] X={X.shape}  labels={labels.shape}  "
          f"subjects={np.unique(subj_id).tolist()[:5]}...")
    print(f"[done] classes={final_classes}")
    print(f"[done] n_subjects_ok={n_ok}  failed={failed}")
    print(f"[done] written to {out_dir}")


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)

    import moabb.datasets as D
    all_subjects = D.Cho2017().subject_list

    subjects = all_subjects[:3] if args.smoke else all_subjects
    mode = "SMOKE" if args.smoke else "FULL"
    print(f"=== {mode} RUN: {len(subjects)} subjects ===")
    print(f"Paradigm : MotorImagery  events={CLASSES}  "
          f"bandpass=[{FMIN},{FMAX}] Hz  resample={SFREQ} Hz")
    print(f"Output   : {out_dir}\n")

    export(subjects, out_dir)


if __name__ == "__main__":
    main()
