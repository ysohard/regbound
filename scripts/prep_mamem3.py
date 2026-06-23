#!/usr/bin/env python3
"""
Preprocess MAMEM3 SSVEP dataset for DBConformer (bypass MOABB, read .mat directly).

Input : /tmp/mamem3_raw/U{sub:03d}{session}{i|ii}.mat  (128 Hz, 14 ch + Status)
Output: data/MAMEM3/
  X.npy        float32  (N_trials, 14, 640)   bandpass [7,45] Hz, 128 Hz, 5 s epochs
  labels.npy   object   (N_trials,)            '6.66'/'7.50'/'8.57'/'10.00'/'12.00'
  subjects.npy int64    (N_trials,)            0-indexed subject ID per trial
  meta.json    dict

Zero-leakage contract
---------------------
1. Bandpass [7, 45] Hz applied per epoch independently (sosfiltfilt over 640 samples).
   No filter state carries across trial boundaries.
2. No normalization / scaling. EA applied downstream post-LOSO-split.
3. subjects.npy provides per-trial subject ownership for strict LOSO.

Event code mapping (from MOABB MAMEM3 source / dataset paper):
  32779 → trial start    32780 → trial end
  33025 → 12.00 Hz      33026 → 10.00 Hz    33027 → 8.57 Hz
  33028 →  7.50 Hz      33029 →  6.66 Hz

Usage
-----
    python scripts/prep_mamem3.py                         # default raw dir
    python scripts/prep_mamem3.py --raw-dir /tmp/mamem3_raw --smoke
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

warnings.filterwarnings("ignore")

REPO_ROOT   = Path(__file__).resolve().parents[1]
DEFAULT_RAW = Path("/tmp/mamem3_raw")

SFREQ         = 128.0
FMIN, FMAX    = 7.0, 45.0
TRIAL_SAMPLES = 640          # 5 s × 128 Hz
N_EEG_CH      = 14           # exclude Status channel (index 14)
N_SUBJECTS    = 11
SESSIONS      = list("abcde")
RUNS          = ["i", "ii"]

TRIAL_START   = 32779
LABEL_CODES   = {33025: "12.00", 33026: "10.00", 33027: "8.57",
                 33028: "7.50",  33029: "6.66"}


def bandpass_epoch(epoch: np.ndarray) -> np.ndarray:
    """Apply [7, 45] Hz bandpass to a single epoch (ch, time) at 128 Hz."""
    fmax_safe = min(FMAX, SFREQ / 2.0 - 1.0)
    sos = signal.butter(4, [FMIN, fmax_safe], btype="bandpass",
                        fs=SFREQ, output="sos")
    return signal.sosfiltfilt(sos, epoch, axis=-1).astype(np.float32)


def extract_trials(mat_path: Path) -> tuple[np.ndarray, list[str]]:
    """
    Parse one .mat file and return (epochs, labels).
    epochs shape: (N_trials_in_file, 14, 640)
    Labels are string frequency values ('6.66' etc.)
    """
    mat    = loadmat(str(mat_path))
    eeg    = mat["eeg"].astype(np.float64)          # (15, T)
    events = mat["events"].astype(np.int64)          # (N_events, 4)

    # columns: [idx, code, sample_onset, idx_again]
    codes   = events[:, 1]
    onsets  = events[:, 2]

    # find all trial starts
    start_mask  = (codes == TRIAL_START)
    start_onsets = onsets[start_mask]

    # find all label events
    label_mask   = np.isin(codes, list(LABEL_CODES.keys()))
    label_onsets = onsets[label_mask]
    label_vals   = codes[label_mask]

    epochs_out, labels_out = [], []

    for onset in start_onsets:
        # label event immediately preceding this trial start
        preceding_mask = label_onsets < onset
        if not preceding_mask.any():
            continue                          # no label found → skip
        label_code = label_vals[preceding_mask][-1]
        label      = LABEL_CODES[int(label_code)]

        end = onset + TRIAL_SAMPLES
        if end > eeg.shape[1]:
            continue                          # incomplete trial at file end → skip

        epoch_raw = eeg[:N_EEG_CH, onset:end]   # (14, 640)
        epoch_bp  = bandpass_epoch(epoch_raw)    # bandpass per epoch — no cross-trial state
        epochs_out.append(epoch_bp)
        labels_out.append(label)

    if not epochs_out:
        return np.empty((0, N_EEG_CH, TRIAL_SAMPLES), dtype=np.float32), []

    return np.stack(epochs_out, axis=0), labels_out


def process_subject(subj_idx: int, raw_dir: Path) -> tuple[np.ndarray, list[str]]:
    """
    Load all session files for one subject (1-indexed).
    Skips 'x' (adaptation) files — adaptation trials use a different sequence
    and are not labelled identically to experimental sessions.
    """
    sub_str = f"{subj_idx:03d}"
    all_X, all_y = [], []

    for sess in SESSIONS:
        for run in RUNS:
            fname = raw_dir / f"U{sub_str}{sess}{run}.mat"
            if not fname.exists():
                continue
            X_f, y_f = extract_trials(fname)
            if len(y_f) == 0:
                print(f"    {fname.name}: 0 trials (skipped)", flush=True)
                continue
            all_X.append(X_f)
            all_y.extend(y_f)

    if not all_X:
        return np.empty((0, N_EEG_CH, TRIAL_SAMPLES), dtype=np.float32), []
    return np.concatenate(all_X, axis=0), all_y


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess MAMEM3 → data/MAMEM3/")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW),
                   help="Directory with extracted .mat files (default: /tmp/mamem3_raw).")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "MAMEM3"),
                   help="Output directory (default: ./data/MAMEM3).")
    p.add_argument("--smoke", action="store_true",
                   help="Process subjects [1, 2] only.")
    return p


def main() -> None:
    args    = build_parser().parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    subjects = list(range(1, N_SUBJECTS + 1))
    if args.smoke:
        subjects = subjects[:2]
        print(f"=== SMOKE RUN: subjects {subjects} ===")
    else:
        print(f"=== FULL RUN: {len(subjects)} subjects ===")

    print(f"Raw dir  : {raw_dir}")
    print(f"Output   : {out_dir}")
    print(f"Paradigm : SSVEP  bandpass=[{FMIN},{FMAX}] Hz  sfreq={SFREQ} Hz  "
          f"trial={TRIAL_SAMPLES} samples (5 s)\n")

    all_X, all_y, all_subj = [], [], []
    failed: list[int] = []
    trials_per_subject: dict[int, int] = {}

    EXPECTED_CLASSES = sorted(LABEL_CODES.values())

    for idx, sid in enumerate(subjects):
        X_s, y_s = process_subject(sid, raw_dir)
        if len(y_s) == 0:
            print(f"  [S{sid:03d} idx={idx}] SKIP — no trials found", flush=True)
            failed.append(sid)
            continue

        got = sorted(set(y_s))
        n   = len(y_s)
        all_X.append(X_s)
        all_y.extend(y_s)
        all_subj.append(np.full(n, idx, dtype=np.int64))
        trials_per_subject[idx] = int(n)
        print(f"  [S{sid:03d} idx={idx}] OK  trials={n}  "
              f"classes={got}  shape={X_s.shape}", flush=True)

    if not all_X:
        raise RuntimeError("No subjects loaded successfully.")

    X       = np.concatenate(all_X,    axis=0)
    labels  = np.array(all_y,          dtype=object)
    subj_id = np.concatenate(all_subj, axis=0)

    final_classes = sorted(set(labels.tolist()))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy",        X)
    np.save(out_dir / "labels.npy",   labels)
    np.save(out_dir / "subjects.npy", subj_id)

    n_ok = len(subjects) - len(failed)
    meta = {
        "dataset":            "MAMEM3",
        "paradigm":           "SSVEP",
        "source":             "MAMEM EEG SSVEP Dataset III (Figshare 3413851)",
        "classes":            final_classes,
        "freqs_hz":           [6.66, 7.50, 8.57, 10.00, 12.00],
        "n_subjects":         n_ok,
        "failed_subject_ids": failed,
        "n_channels":         int(X.shape[1]),
        "n_times":            int(X.shape[2]),
        "sfreq":              SFREQ,
        "fmin":               FMIN,
        "fmax":               FMAX,
        "trial_duration_s":   5.0,
        "subject_ids":        [s for s in subjects if s not in failed],
        "trials_per_subject": {int(k): v for k, v in trials_per_subject.items()},
        "leakage_notes": (
            "Bandpass applied per epoch independently (sosfiltfilt, no cross-trial state). "
            "No normalization. EA applied downstream post-LOSO-split."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n[done] X={X.shape}  labels={labels.shape}  "
          f"subjects unique={np.unique(subj_id).tolist()}")
    print(f"[done] classes={final_classes}")
    print(f"[done] n_subjects_ok={n_ok}  failed={failed}")
    print(f"[done] written to {out_dir}")


if __name__ == "__main__":
    main()
