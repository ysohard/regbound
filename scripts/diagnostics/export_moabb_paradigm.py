#!/usr/bin/env python3
"""Export a MOABB P300/SSVEP dataset to the project's npy format for the registration-bound battery.

Writes data/<dataset>/{X.npy, labels.npy, subjects.npy, meta.json}:
  X.npy        float32  (n_trials, n_channels, n_times)   epoched, paradigm-bandlimited
  labels.npy   object   (n_trials,)                        string class names (as MOABB returns)
  subjects.npy int64    (n_trials,)                        subject id per trial (0-indexed)
  meta.json    dict     dataset/paradigm/sfreq/channels/classes/freqs

Unlike the MI loader (which reverse-engineers subject boundaries from trial counts), we store the
subject id per trial explicitly, so the paradigm-general geometry loader needs no per-dataset logic.
Covariance representation (MI bandpass / P300 ERP-aug / SSVEP filterbank) is built later in
regbound_geometry, NOT here -- this script only produces clean epochs.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[2]

# dataset key -> (moabb dataset class name, paradigm, resample Hz, fmin, fmax)
REGISTRY = {
    "BNCI2014_009": ("BNCI2014_009", "P300", 128, 1.0, 24.0),
    "BNCI2015_003": ("BNCI2015_003", "P300", 128, 1.0, 24.0),
    "Nakanishi2015": ("Nakanishi2015", "SSVEP", 256, 7.0, 45.0),
    "Kalunga2016": ("Kalunga2016", "SSVEP", 256, 7.0, 45.0),
}


def stim_freqs(event_id: dict) -> list[float]:
    """Numeric stimulus frequencies from a SSVEP event_id (skip non-numeric like 'rest')."""
    freqs = []
    for k in event_id:
        m = re.fullmatch(r"\d+(\.\d+)?", str(k))
        if m:
            freqs.append(float(k))
    return sorted(freqs)


def main() -> None:
    p = argparse.ArgumentParser(description="Export a MOABB P300/SSVEP dataset to project npy format.")
    p.add_argument("--dataset", required=True, choices=list(REGISTRY))
    p.add_argument("--data-root", default=str(REPO_ROOT))
    p.add_argument("--subjects", default=None, help="Comma-separated subset for smoke; default all.")
    args = p.parse_args()

    import moabb.datasets as D
    from moabb.paradigms import P300, SSVEP

    ds_name, paradigm_name, resample, fmin, fmax = REGISTRY[args.dataset]
    dataset = getattr(D, ds_name)()
    paradigm = (P300(resample=resample) if paradigm_name == "P300"
                else SSVEP(fmin=fmin, fmax=fmax, resample=resample))

    subj = ([int(s) for s in args.subjects.split(",")] if args.subjects else dataset.subject_list)
    print(f"[export] {args.dataset} ({paradigm_name}) subjects={subj}", flush=True)

    X, labels, meta = paradigm.get_data(dataset, subjects=subj)
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels, dtype=object)
    raw_subj = meta["subject"].to_numpy()
    uniq = sorted(np.unique(raw_subj).tolist())
    remap = {s: i for i, s in enumerate(uniq)}          # 0-index subjects in encounter order
    subjects = np.asarray([remap[s] for s in raw_subj], dtype=np.int64)

    out_dir = Path(args.data_root) / "data" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "labels.npy", labels)
    np.save(out_dir / "subjects.npy", subjects)
    meta_json = {
        "dataset": args.dataset,
        "paradigm": paradigm_name,
        "n_subjects": len(uniq),
        "n_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "sfreq": float(resample),
        "fmin": fmin, "fmax": fmax,
        "classes": sorted(np.unique(labels).tolist()),
        "freqs": stim_freqs(getattr(dataset, "event_id", {})) if paradigm_name == "SSVEP" else [],
        "subject_ids": uniq,
        "trials_per_subject": {int(i): int((subjects == i).sum()) for i in range(len(uniq))},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_json, indent=2))
    print(f"[export] X={X.shape} classes={meta_json['classes']} freqs={meta_json['freqs']}", flush=True)
    print(f"[export] wrote {out_dir} ({len(uniq)} subjects, {len(labels)} trials)", flush=True)


if __name__ == "__main__":
    main()
