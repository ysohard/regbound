#!/usr/bin/env python3
"""
Preprocess PhysionetMI (EEG Motor Movement/Imagery Dataset) for DBConformer.

Output layout  data/PhysionetMI/
  X.npy        float32  (N_trials, 64, T)   bandpass-filtered + resampled epochs
  labels.npy   object   (N_trials,)          string class names ('left_hand' / 'right_hand')
  subjects.npy int64    (N_trials,)          0-indexed subject ID per trial
  meta.json    dict     paradigm / sfreq / filter / class / per-subject counts

Zero-leakage contract
---------------------
1. MOABB MotorImagery.get_data() applies bandpass [8, 32] Hz and resampling
   per epoch independently — no information crosses trial or subject boundaries.
2. Nothing else is computed here: no mean-centering, no variance scaling,
   no covariance reference.  Euclidean Alignment (EA) is applied downstream
   inside the LOSO training loop, on the already-split train and test sets
   separately (utils/utils.py::data_alignment).
3. subjects.npy encodes the per-trial subject ownership so the downstream
   loader can enforce a strict held-out split with zero overlap.

Usage
-----
    # full run (all 109 subjects, ~30 min)
    python scripts/prep_physionet_mi.py

    # smoke test on 3 subjects
    python scripts/prep_physionet_mi.py --smoke

    # custom output dir (default: ./data/PhysionetMI)
    python scripts/prep_physionet_mi.py --out-dir /path/to/out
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

# MOABB reads eegbci data from MNE_DATASETS_EEGBCI_PATH.
# The raw .edf files live under Jialu_Sun/mne_data — point both vars there
# so MOABB never re-downloads the 1.6 GB corpus.
_EEGBCI_DATA = "/home/ubuntu/Jialu_Sun/mne_data"
os.environ.setdefault("MNE_DATASETS_EEGBCI_PATH", _EEGBCI_DATA)
os.environ.setdefault("MNE_DATA", _EEGBCI_DATA)

# ── paradigm constants ────────────────────────────────────────────────────────
SFREQ     = 160.0          # original PhysionetMI rate; resample keeps it as-is
FMIN, FMAX = 8.0, 32.0    # MI band, same as BNCI2014001 / BNCI2014004
CLASSES   = ["left_hand", "right_hand"]   # only these two runs are kept


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess PhysionetMI → data/PhysionetMI/")
    p.add_argument("--smoke", action="store_true",
                   help="Quick check on subjects [1, 2, 3] only.")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "PhysionetMI"),
                   help="Output directory (default: ./data/PhysionetMI).")
    return p


def export(subjects: list[int], out_dir: Path) -> None:
    import moabb.datasets as D
    from moabb.paradigms import MotorImagery

    dataset  = D.PhysionetMI()
    paradigm = MotorImagery(
        events=CLASSES,
        n_classes=len(CLASSES),
        resample=SFREQ,
        # filters defaults to [[8, 32]] — the MI bandpass; made explicit below
    )
    # Sanity: confirm bandpass matches the project standard
    assert paradigm.filters == [[FMIN, FMAX]], (
        f"Unexpected paradigm filters: {paradigm.filters}. "
        "Expected [[8, 32]] to match other MI datasets."
    )

    all_X, all_y, all_subj = [], [], []
    failed: list[int] = []
    trials_per_subject: dict[int, int] = {}

    for idx, sid in enumerate(subjects):
        try:
            X_s, y_s, meta_s = paradigm.get_data(dataset, subjects=[sid])
            # ── class guard ─────────────────────────────────────────────────
            got = set(y_s.tolist())
            unexpected = got - set(CLASSES)
            if unexpected:
                raise ValueError(
                    f"Subject {sid}: unexpected classes {unexpected}. "
                    "Paradigm filter did not work as expected."
                )
            if len(got) < 2:
                raise ValueError(
                    f"Subject {sid}: only {got} found — need both classes."
                )
            # ── accumulate ───────────────────────────────────────────────────
            n = len(y_s)
            all_X.append(X_s.astype(np.float32))
            all_y.append(y_s.astype(object))
            all_subj.append(np.full(n, idx, dtype=np.int64))   # 0-indexed
            trials_per_subject[idx] = int(n)
            print(f"  [S{sid:03d} idx={idx}] OK  trials={n} "
                  f"shape={X_s.shape}  classes={sorted(got)}", flush=True)
        except Exception as exc:
            print(f"  [S{sid:03d} idx={idx}] SKIP  reason: {exc}", flush=True)
            failed.append(sid)

    if not all_X:
        raise RuntimeError("No subjects loaded successfully.")

    X       = np.concatenate(all_X,   axis=0)   # (N_trials, 64, T)
    labels  = np.concatenate(all_y,   axis=0)
    subj_id = np.concatenate(all_subj, axis=0)

    # ── final class check ────────────────────────────────────────────────────
    final_classes = sorted(set(labels.tolist()))
    assert final_classes == sorted(CLASSES), (
        f"Final labels mismatch: got {final_classes}, expected {sorted(CLASSES)}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy",        X)
    np.save(out_dir / "labels.npy",   labels)
    np.save(out_dir / "subjects.npy", subj_id)

    n_subjects_ok = len(subjects) - len(failed)
    meta = {
        "dataset":            "PhysionetMI",
        "paradigm":           "MotorImagery",
        "source_dataset":     "PhysionetMI (eegmmidb, runs R04/R06/R08/R10/R12/R14)",
        "classes":            sorted(CLASSES),
        "n_subjects":         n_subjects_ok,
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

    print(f"\n[done] X={X.shape}  labels={labels.shape}  subjects unique={np.unique(subj_id).tolist()}")
    print(f"[done] classes={final_classes}")
    print(f"[done] n_subjects_ok={n_subjects_ok}  failed={failed}")
    print(f"[done] written to {out_dir}")


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)

    import moabb.datasets as D
    all_subjects = D.PhysionetMI().subject_list   # [1..109]

    if args.smoke:
        subjects = all_subjects[:3]
        print(f"=== SMOKE RUN: subjects {subjects} ===")
    else:
        subjects = all_subjects
        print(f"=== FULL RUN: {len(subjects)} subjects ===")

    print(f"Paradigm : MotorImagery  events={CLASSES}  "
          f"bandpass=[{FMIN},{FMAX}] Hz  resample={SFREQ} Hz")
    print(f"Output   : {out_dir}\n")

    export(subjects, out_dir)


if __name__ == "__main__":
    main()
