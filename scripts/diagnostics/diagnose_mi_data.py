#!/usr/bin/env python3
"""Model-free MI data diagnostics for zero-shot LOSO failures.

The script mirrors the dataset slices used by DBConformer_LOSO_ZeroShot.py and
then computes three independent diagnostic layers:

1. metadata / label / trial-count audit
2. PSD, band-power separability, and artifact proxies
3. covariance geometry on the SPD manifold
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, signal, stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score


@dataclass(frozen=True)
class DatasetSpec:
    subjects: int
    channels: int
    sfreq: float
    expected_trials: int


DATASET_SPECS = {
    "BNCI2014001": DatasetSpec(subjects=9, channels=22, sfreq=250.0, expected_trials=144),
    "BNCI2014002": DatasetSpec(subjects=14, channels=15, sfreq=512.0, expected_trials=100),
    "BNCI2014004": DatasetSpec(subjects=9, channels=3, sfreq=250.0, expected_trials=120),
    "BNCI2015001": DatasetSpec(subjects=12, channels=13, sfreq=512.0, expected_trials=200),
}

BNCI2014004_TRIALS = np.array(
    [
        [120, 120, 160, 160, 160],
        [120, 120, 160, 120, 160],
        [120, 120, 160, 160, 160],
        [120, 140, 160, 160, 160],
        [120, 140, 160, 160, 160],
        [120, 120, 160, 160, 160],
        [120, 120, 160, 160, 160],
        [160, 120, 160, 160, 160],
        [120, 120, 160, 160, 160],
    ]
)


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: list[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value: Any) -> float:
    try:
        if value == "" or value is None:
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def load_meta(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def experimental_indices(dataset: str, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return original row indices and zero-based subject ids used by current training."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    spec = DATASET_SPECS[dataset]
    all_indices: list[int] = []
    all_subjects: list[int] = []

    if dataset == "BNCI2014001":
        for subject in range(spec.subjects):
            candidate = np.arange(288) + (576 * subject)
            keep = [idx for idx in candidate if str(labels[idx]) in {"left_hand", "right_hand"}]
            all_indices.extend(keep)
            all_subjects.extend([subject] * len(keep))
    elif dataset == "BNCI2014002":
        for subject in range(spec.subjects):
            candidate = np.arange(100) + (160 * subject)
            all_indices.extend(candidate.tolist())
            all_subjects.extend([subject] * len(candidate))
    elif dataset == "BNCI2014004":
        starts = np.cumsum(np.r_[0, BNCI2014004_TRIALS.sum(axis=1)[:-1]])
        for subject, start in enumerate(starts):
            candidate = np.arange(120) + int(start)
            all_indices.extend(candidate.tolist())
            all_subjects.extend([subject] * len(candidate))
    elif dataset == "BNCI2015001":
        for subject in range(spec.subjects):
            if subject in [7, 8, 9, 10]:
                start = (400 * 7) + 600 * (subject - 7)
            elif subject == 11:
                start = (400 * 7) + 600 * (subject - 7)
            else:
                start = 400 * subject
            candidate = np.arange(200) + start
            all_indices.extend(candidate.tolist())
            all_subjects.extend([subject] * len(candidate))
    return np.asarray(all_indices, dtype=int), np.asarray(all_subjects, dtype=int)


def encode_labels(raw_labels: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    if raw_labels.dtype.kind in {"i", "u"}:
        unique = sorted(np.unique(raw_labels).tolist())
    else:
        unique = sorted(np.unique(raw_labels).tolist(), key=str)
    mapping = {value: idx for idx, value in enumerate(unique)}
    encoded = np.asarray([mapping[value] for value in raw_labels], dtype=int)
    inverse = {idx: str(value) for value, idx in mapping.items()}
    return encoded, inverse


def label_run_stats(labels: np.ndarray) -> tuple[int, float]:
    if len(labels) == 0:
        return 0, float("nan")
    switches = int(np.sum(labels[1:] != labels[:-1]))
    longest = 1
    current = 1
    for left, right in zip(labels[:-1], labels[1:]):
        if left == right:
            current += 1
        else:
            longest = max(longest, current)
            current = 1
    longest = max(longest, current)
    return longest, switches / max(len(labels) - 1, 1)


def metadata_audit(
    dataset: str,
    labels_raw: np.ndarray,
    labels_encoded: np.ndarray,
    selected_indices: np.ndarray,
    subject_ids: np.ndarray,
    meta: list[dict[str, str]],
    label_map: dict[int, str],
) -> list[dict[str, Any]]:
    spec = DATASET_SPECS[dataset]
    rows = []
    for subject in range(spec.subjects):
        pos = np.where(subject_ids == subject)[0]
        idx = selected_indices[pos]
        y = labels_encoded[pos]
        counts = Counter(y.tolist())
        longest_run, switch_rate = label_run_stats(y)
        meta_rows = [meta[i] for i in idx if i < len(meta)]
        session_counts = Counter(row.get("session", "") for row in meta_rows)
        run_counts = Counter(row.get("run", "") for row in meta_rows)
        class_counts = {f"class{klass}_count": counts.get(klass, 0) for klass in sorted(label_map)}
        min_count = min(class_counts.values()) if class_counts else 0
        max_count = max(class_counts.values()) if class_counts else 0
        imbalance_ratio = max_count / min_count if min_count else float("inf")
        rows.append(
            {
                "dataset": dataset,
                "subject": subject,
                "n_trials": int(len(idx)),
                "expected_trials": spec.expected_trials,
                "trial_count_delta": int(len(idx) - spec.expected_trials),
                "n_classes": len(counts),
                **class_counts,
                "imbalance_ratio": round(imbalance_ratio, 6),
                "label_longest_run": longest_run,
                "label_switch_rate": round(switch_rate, 6),
                "raw_label_values": json.dumps(label_map, ensure_ascii=True, sort_keys=True),
                "orig_index_min": int(idx.min()) if len(idx) else "",
                "orig_index_max": int(idx.max()) if len(idx) else "",
                "meta_rows_found": len(meta_rows),
                "meta_sessions": json.dumps(dict(session_counts), ensure_ascii=True, sort_keys=True),
                "meta_runs": json.dumps(dict(run_counts), ensure_ascii=True, sort_keys=True),
                "metadata_flag": int(
                    len(idx) != spec.expected_trials
                    or len(counts) != 2
                    or imbalance_ratio > 1.25
                    or len(meta_rows) not in {0, len(idx)}
                ),
            }
        )
    return rows


def bandpower_from_welch(data: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(data.shape[-1], int(round(2.0 * sfreq)))
    noverlap = nperseg // 2
    freqs, psd = signal.welch(data, fs=sfreq, axis=-1, nperseg=nperseg, noverlap=noverlap)
    return freqs, psd


def integrate_band(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return np.full(psd.shape[:-1], np.nan)
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return float("nan")
    return float((np.mean(b) - np.mean(a)) / pooled)


def robust_outlier_mask(values: np.ndarray, z: float = 6.0) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    med = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - med))
    if mad == 0 or not np.isfinite(mad):
        return np.zeros(values.shape, dtype=bool)
    robust_z = 0.6745 * (values - med) / mad
    return np.abs(robust_z) > z


def signal_quality_rows(dataset: str, X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray) -> list[dict[str, Any]]:
    spec = DATASET_SPECS[dataset]
    rows = []
    for subject in range(spec.subjects):
        pos = np.where(subject_ids == subject)[0]
        data = np.asarray(X[pos], dtype=np.float64)
        labels = y[pos]
        freqs, psd = bandpower_from_welch(data, spec.sfreq)
        delta = integrate_band(freqs, psd, 1.0, 4.0)
        mu = integrate_band(freqs, psd, 8.0, 13.0)
        beta = integrate_band(freqs, psd, 13.0, 30.0)
        broadband = integrate_band(freqs, psd, 8.0, 30.0)
        high = integrate_band(freqs, psd, 35.0, min(45.0, spec.sfreq / 2.0 - 1.0))
        line50 = integrate_band(freqs, psd, 49.0, min(51.0, spec.sfreq / 2.0 - 1.0))

        log_mu = np.log(mu + 1e-20)
        log_beta = np.log(beta + 1e-20)
        log_broad = np.log(broadband + 1e-20)
        classes = sorted(np.unique(labels).tolist())
        if len(classes) == 2:
            c0, c1 = classes
            trial_mu = np.nanmean(log_mu, axis=1)
            trial_beta = np.nanmean(log_beta, axis=1)
            trial_broad = np.nanmean(log_broad, axis=1)
            mu_d = cohen_d(trial_mu[labels == c0], trial_mu[labels == c1])
            beta_d = cohen_d(trial_beta[labels == c0], trial_beta[labels == c1])
            broad_d = cohen_d(trial_broad[labels == c0], trial_broad[labels == c1])
            channel_mu_d = [
                abs(cohen_d(log_mu[labels == c0, ch], log_mu[labels == c1, ch]))
                for ch in range(log_mu.shape[1])
            ]
            channel_beta_d = [
                abs(cohen_d(log_beta[labels == c0, ch], log_beta[labels == c1, ch]))
                for ch in range(log_beta.shape[1])
            ]
        else:
            mu_d = beta_d = broad_d = float("nan")
            channel_mu_d = channel_beta_d = [float("nan")]

        trial_rms = np.sqrt(np.nanmean(data**2, axis=(1, 2)))
        trial_p2p = np.nanmax(data, axis=(1, 2)) - np.nanmin(data, axis=(1, 2))
        artifact_mask = robust_outlier_mask(trial_rms) | robust_outlier_mask(trial_p2p)
        channel_var = np.nanvar(data, axis=(0, 2))
        bad_channel_mask = robust_outlier_mask(np.log(channel_var + 1e-20), z=4.0)

        rows.append(
            {
                "dataset": dataset,
                "subject": subject,
                "mu_power_mean": round(float(np.nanmean(mu)), 8),
                "beta_power_mean": round(float(np.nanmean(beta)), 8),
                "broadband_8_30_power_mean": round(float(np.nanmean(broadband)), 8),
                "delta_to_mu_beta_ratio": round(float(np.nanmean(delta) / (np.nanmean(mu + beta) + 1e-20)), 8),
                "high_to_mu_beta_ratio": round(float(np.nanmean(high) / (np.nanmean(mu + beta) + 1e-20)), 8),
                "line50_to_8_30_ratio": round(float(np.nanmean(line50) / (np.nanmean(broadband) + 1e-20)), 8),
                "mu_class_cohen_d": round(float(mu_d), 8),
                "beta_class_cohen_d": round(float(beta_d), 8),
                "broadband_class_cohen_d": round(float(broad_d), 8),
                "max_abs_channel_mu_d": round(float(np.nanmax(channel_mu_d)), 8),
                "max_abs_channel_beta_d": round(float(np.nanmax(channel_beta_d)), 8),
                "artifact_trial_ratio": round(float(np.mean(artifact_mask)), 8),
                "bad_channel_count": int(np.sum(bad_channel_mask)),
                "trial_rms_median": round(float(np.nanmedian(trial_rms)), 8),
                "trial_p2p_median": round(float(np.nanmedian(trial_p2p)), 8),
            }
        )
    return rows


def bandpass(data: np.ndarray, sfreq: float, low: float = 8.0, high: float = 30.0) -> np.ndarray:
    high = min(high, sfreq / 2.0 - 1.0)
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def covariances(data: np.ndarray, trace_normalize: bool = True) -> np.ndarray:
    centered = data - np.mean(data, axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", centered, centered) / max(centered.shape[-1] - 1, 1)
    eye = np.eye(covs.shape[-1])
    for i in range(covs.shape[0]):
        tr = float(np.trace(covs[i]))
        if trace_normalize and tr > 0:
            covs[i] /= tr
            tr = 1.0
        covs[i] += eye * (1e-6 * tr / covs.shape[-1] + 1e-10)
    return covs


def spd_eigh(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = linalg.eigh((matrix + matrix.T) / 2.0)
    vals = np.maximum(vals, 1e-12)
    return vals, vecs


def spd_log(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = spd_eigh(matrix)
    return (vecs * np.log(vals)) @ vecs.T


def spd_exp(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = spd_eigh(matrix)
    return (vecs * np.exp(vals)) @ vecs.T


def spd_sqrt(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = spd_eigh(matrix)
    return (vecs * np.sqrt(vals)) @ vecs.T


def spd_invsqrt(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = spd_eigh(matrix)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def riemannian_mean(covs: np.ndarray, max_iter: int = 15, tol: float = 1e-7) -> np.ndarray:
    mean = np.mean(covs, axis=0)
    for _ in range(max_iter):
        sqrt_mean = spd_sqrt(mean)
        invsqrt_mean = spd_invsqrt(mean)
        tangent = np.mean([spd_log(invsqrt_mean @ cov @ invsqrt_mean) for cov in covs], axis=0)
        step = np.linalg.norm(tangent, ord="fro")
        mean = sqrt_mean @ spd_exp(tangent) @ sqrt_mean
        mean = (mean + mean.T) / 2.0
        if step < tol:
            break
    return mean


def riemannian_distance(a: np.ndarray, b: np.ndarray) -> float:
    invsqrt_a = spd_invsqrt(a)
    eigvals = linalg.eigvalsh(invsqrt_a @ b @ invsqrt_a)
    eigvals = np.maximum(eigvals, 1e-12)
    return float(np.linalg.norm(np.log(eigvals)))


def tangent_features(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    invsqrt_ref = spd_invsqrt(reference)
    feats = []
    tri = np.triu_indices(reference.shape[0])
    weights = np.ones(reference.shape)
    weights[tri[0], tri[1]] = np.where(tri[0] == tri[1], 1.0, math.sqrt(2.0))
    for cov in covs:
        logm = spd_log(invsqrt_ref @ cov @ invsqrt_ref)
        feats.append((logm * weights)[tri])
    return np.asarray(feats)


def lda_cv_accuracy(features: np.ndarray, labels: np.ndarray) -> float:
    counts = Counter(labels.tolist())
    if len(counts) != 2 or min(counts.values()) < 3:
        return float("nan")
    splits = min(5, min(counts.values()))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=7)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return float(np.mean(cross_val_score(lda, features, labels, cv=cv)))


def geometry_rows(dataset: str, X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray) -> list[dict[str, Any]]:
    spec = DATASET_SPECS[dataset]
    per_subject_covs: dict[int, np.ndarray] = {}
    per_subject_labels: dict[int, np.ndarray] = {}
    per_subject_mean: dict[int, np.ndarray] = {}
    per_subject_class_mean: dict[tuple[int, int], np.ndarray] = {}
    for subject in range(spec.subjects):
        pos = np.where(subject_ids == subject)[0]
        data = np.asarray(X[pos], dtype=np.float64)
        filtered = bandpass(data, spec.sfreq)
        per_subject_covs[subject] = covariances(filtered)
        per_subject_labels[subject] = y[pos]
        per_subject_mean[subject] = riemannian_mean(per_subject_covs[subject])
        for klass in sorted(np.unique(y[pos]).tolist()):
            per_subject_class_mean[(subject, klass)] = riemannian_mean(per_subject_covs[subject][y[pos] == klass])

    rows = []
    for target in range(spec.subjects):
        target_covs = per_subject_covs[target]
        target_y = per_subject_labels[target]
        source_subjects = [subject for subject in range(spec.subjects) if subject != target]
        source_covs = np.concatenate([per_subject_covs[subject] for subject in source_subjects], axis=0)
        source_y = np.concatenate([per_subject_labels[subject] for subject in source_subjects], axis=0)

        # Two-level approximation: compute the LOSO source center from subject
        # centers rather than re-solving over all source trials for every target.
        # This keeps the geometry diagnostic tractable on small CPU instances
        # while preserving the target-vs-source domain-shift signal.
        source_mean = riemannian_mean(np.asarray([per_subject_mean[subject] for subject in source_subjects]))
        target_mean = per_subject_mean[target]
        target_to_source = riemannian_distance(target_mean, source_mean)

        classes = sorted(np.unique(np.concatenate([source_y, target_y])).tolist())
        class_metrics: dict[str, float] = {}
        source_class_means: dict[int, np.ndarray] = {}
        target_class_means: dict[int, np.ndarray] = {}
        if len(classes) == 2:
            for klass in classes:
                source_class_means[klass] = riemannian_mean(
                    np.asarray([per_subject_class_mean[(subject, klass)] for subject in source_subjects])
                )
                target_class_means[klass] = per_subject_class_mean[(target, klass)]
                class_metrics[f"dist_target_class{klass}_to_source_class{klass}"] = riemannian_distance(
                    target_class_means[klass], source_class_means[klass]
                )
            c0, c1 = classes
            target_class_distance = riemannian_distance(target_class_means[c0], target_class_means[c1])
            source_class_distance = riemannian_distance(source_class_means[c0], source_class_means[c1])
            correct_sum = class_metrics[f"dist_target_class{c0}_to_source_class{c0}"] + class_metrics[
                f"dist_target_class{c1}_to_source_class{c1}"
            ]
            swapped_sum = riemannian_distance(target_class_means[c0], source_class_means[c1]) + riemannian_distance(
                target_class_means[c1], source_class_means[c0]
            )
            swap_risk_margin = correct_sum - swapped_sum
        else:
            target_class_distance = source_class_distance = swap_risk_margin = float("nan")

        source_ref = source_mean
        source_features = tangent_features(source_covs, source_ref)
        target_features = tangent_features(target_covs, source_ref)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        try:
            lda.fit(source_features, source_y)
            tangent_source_to_target_acc = float(lda.score(target_features, target_y))
        except Exception:
            tangent_source_to_target_acc = float("nan")

        target_ref = target_mean
        target_features_self = tangent_features(target_covs, target_ref)
        tangent_within_cv_acc = lda_cv_accuracy(target_features_self, target_y)

        row = {
            "dataset": dataset,
            "subject": target,
            "riemann_dist_target_to_source": round(target_to_source, 8),
            "riemann_target_class_distance": round(float(target_class_distance), 8),
            "riemann_source_class_distance": round(float(source_class_distance), 8),
            "riemann_swap_risk_margin": round(float(swap_risk_margin), 8),
            "tangent_lda_source_to_target_acc": round(float(tangent_source_to_target_acc), 8),
            "tangent_lda_within_subject_cv_acc": round(float(tangent_within_cv_acc), 8),
        }
        for key, value in class_metrics.items():
            row[key] = round(float(value), 8)
        rows.append(row)
    return rows


def accuracy_rows(results_dir: Path) -> list[dict[str, Any]]:
    path = results_dir / "tables" / "loso_zeroshot_subject_summary.csv"
    rows = read_csv_rows(path)
    if not rows:
        path = results_dir / "loso_zeroshot_subject_summary.csv"
        rows = read_csv_rows(path)
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    by_backbone: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    dataset_backbone_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        dataset = row["dataset"]
        subject = int(row["subject"])
        backbone = row["backbone"]
        acc = safe_float(row["mean_acc"])
        grouped[(dataset, subject)].append(acc)
        by_backbone[(dataset, subject)][backbone] = acc
        dataset_backbone_values[(dataset, backbone)].append(acc)

    backbone_means = {
        key: float(np.nanmean(values)) for key, values in dataset_backbone_values.items() if values
    }
    out = []
    for (dataset, subject), values in sorted(grouped.items()):
        bb = by_backbone[(dataset, subject)]
        below = sum(acc < backbone_means[(dataset, backbone)] for backbone, acc in bb.items())
        out.append(
            {
                "dataset": dataset,
                "subject": subject,
                "zeroshot_acc_mean": round(float(np.nanmean(values)), 8),
                "zeroshot_acc_min": round(float(np.nanmin(values)), 8),
                "zeroshot_acc_max": round(float(np.nanmax(values)), 8),
                "zeroshot_below_backbone_mean_count": below,
                "zeroshot_backbone_count": len(bb),
                "zeroshot_all_backbones_below_mean": int(below == len(bb) and len(bb) > 0),
            }
        )
    return out


def merge_rows(*row_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for rows in row_lists:
        for row in rows:
            key = (row["dataset"], int(row["subject"]))
            merged.setdefault(key, {"dataset": row["dataset"], "subject": int(row["subject"])})
            merged[key].update(row)
    return [merged[key] for key in sorted(merged)]


def rank_within_dataset(rows: list[dict[str, Any]], metric: str, reverse: bool) -> dict[tuple[str, int], int]:
    ranks = {}
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if metric in row and row[metric] != "":
            by_dataset[row["dataset"]].append(row)
    for dataset, ds_rows in by_dataset.items():
        valid = [row for row in ds_rows if np.isfinite(safe_float(row.get(metric)))]
        valid.sort(key=lambda row: safe_float(row.get(metric)), reverse=reverse)
        for idx, row in enumerate(valid, start=1):
            ranks[(dataset, int(row["subject"]))] = idx
    return ranks


def add_interpretive_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    low_acc_rank = rank_within_dataset(rows, "zeroshot_acc_mean", reverse=False)
    high_shift_rank = rank_within_dataset(rows, "riemann_dist_target_to_source", reverse=True)
    low_class_distance_rank = rank_within_dataset(rows, "riemann_target_class_distance", reverse=False)
    low_geom_acc_rank = rank_within_dataset(rows, "tangent_lda_source_to_target_acc", reverse=False)
    low_within_geom_rank = rank_within_dataset(rows, "tangent_lda_within_subject_cv_acc", reverse=False)
    weak_mu_rank = rank_within_dataset(rows, "max_abs_channel_mu_d", reverse=False)
    weak_beta_rank = rank_within_dataset(rows, "max_abs_channel_beta_d", reverse=False)
    artifact_rank = rank_within_dataset(rows, "artifact_trial_ratio", reverse=True)
    for row in rows:
        key = (row["dataset"], int(row["subject"]))
        row["rank_low_zeroshot_acc"] = low_acc_rank.get(key, "")
        row["rank_high_riemann_shift"] = high_shift_rank.get(key, "")
        row["rank_low_riemann_class_distance"] = low_class_distance_rank.get(key, "")
        row["rank_low_tangent_transfer"] = low_geom_acc_rank.get(key, "")
        row["rank_low_tangent_within_subject"] = low_within_geom_rank.get(key, "")
        row["rank_weak_mu_separability"] = weak_mu_rank.get(key, "")
        row["rank_weak_beta_separability"] = weak_beta_rank.get(key, "")
        row["rank_high_artifact_ratio"] = artifact_rank.get(key, "")
        reasons = []
        if row.get("metadata_flag") == 1 or str(row.get("metadata_flag")) == "1":
            reasons.append("metadata_or_label_count")
        if high_shift_rank.get(key, 99) <= 3:
            reasons.append("large_source_target_geometry_shift")
        if low_class_distance_rank.get(key, 99) <= 3:
            reasons.append("low_intrinsic_class_geometry_distance")
        if low_geom_acc_rank.get(key, 99) <= 3:
            reasons.append("poor_riemannian_zero_shot_transfer")
        if low_within_geom_rank.get(key, 99) <= 3:
            reasons.append("poor_within_subject_covariance_separability")
        if weak_mu_rank.get(key, 99) <= 3 and weak_beta_rank.get(key, 99) <= 3:
            reasons.append("weak_mu_beta_class_separability")
        if artifact_rank.get(key, 99) <= 3 and safe_float(row.get("artifact_trial_ratio")) > 0:
            reasons.append("artifact_outliers")
        if safe_float(row.get("riemann_swap_risk_margin")) > 0:
            reasons.append("class_geometry_swap_risk")
        row["diagnostic_hypotheses"] = ";".join(reasons)
    return rows


def spearman_table(rows: list[dict[str, Any]], metrics: list[str]) -> list[dict[str, Any]]:
    out = []
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for dataset, ds_rows in by_dataset.items():
        acc = np.asarray([safe_float(row.get("zeroshot_acc_mean")) for row in ds_rows], dtype=float)
        for metric in metrics:
            vals = np.asarray([safe_float(row.get(metric)) for row in ds_rows], dtype=float)
            mask = np.isfinite(acc) & np.isfinite(vals)
            if np.sum(mask) < 4:
                rho = p = float("nan")
            else:
                rho, p = stats.spearmanr(acc[mask], vals[mask])
            out.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "spearman_rho_vs_zeroshot_acc": round(float(rho), 8),
                    "p_value": round(float(p), 8),
                    "n": int(np.sum(mask)),
                }
            )
    return out


def render_report(path: Path, rows: list[dict[str, Any]], corr_rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# MI Zero-Shot Data Diagnostic Report",
        "",
        "This report is model-free. It audits the exact dataset slices used by the current zero-shot LOSO setup.",
        "",
        "## Difficult Subjects",
        "",
    ]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for dataset, ds_rows in sorted(by_dataset.items()):
        lines.append(f"### {dataset}")
        lines.append("")
        ds_rows = sorted(ds_rows, key=lambda row: safe_float(row.get("zeroshot_acc_mean")))
        lines.append("| subject | acc_mean | geometry_shift | tangent_transfer | mu_d_max | beta_d_max | artifacts | hypotheses |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for row in ds_rows[:6]:
            lines.append(
                "| s{subject} | {acc:.2f} | {shift:.3f} | {tacc:.3f} | {mud:.3f} | {betad:.3f} | {art:.3f} | {hyp} |".format(
                    subject=int(row["subject"]),
                    acc=safe_float(row.get("zeroshot_acc_mean")),
                    shift=safe_float(row.get("riemann_dist_target_to_source")),
                    tacc=safe_float(row.get("tangent_lda_source_to_target_acc")),
                    mud=safe_float(row.get("max_abs_channel_mu_d")),
                    betad=safe_float(row.get("max_abs_channel_beta_d")),
                    art=safe_float(row.get("artifact_trial_ratio")),
                    hyp=row.get("diagnostic_hypotheses", ""),
                )
            )
        lines.append("")

    lines.extend(["## Accuracy Correlations", ""])
    lines.append("| dataset | metric | rho | p | n |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for row in corr_rows:
        lines.append(
            f"| {row['dataset']} | {row['metric']} | {row['spearman_rho_vs_zeroshot_acc']} | {row['p_value']} | {row['n']} |"
        )
    lines.append("")
    lines.append("## Reading Guide")
    lines.append("")
    lines.append("- High `riemann_dist_target_to_source` means the subject is geometrically far from the LOSO source domain.")
    lines.append("- Low `tangent_lda_source_to_target_acc` means a non-deep Riemannian classifier also fails in zero-shot transfer.")
    lines.append("- Low `max_abs_channel_mu_d` and `max_abs_channel_beta_d` suggest weak class-discriminative MI rhythms.")
    lines.append("- Positive `riemann_swap_risk_margin` means class geometry is closer to the opposite source class than to the matching source class.")
    lines.append("- Metadata flags should be inspected first because they can indicate slice, label, or trial-count issues.")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model-free diagnostics for MI zero-shot LOSO data.")
    parser.add_argument("--data-root", default=".", help="Repository/data root containing data/<dataset>.")
    parser.add_argument("--results-dir", default="results", help="Directory containing tables/ and receiving diagnostics/.")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--skip-geometry", action="store_true", help="Skip slower SPD/Riemannian diagnostics.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "diagnostics"
    ensure_dir(out_dir)

    metadata_all: list[dict[str, Any]] = []
    signal_all: list[dict[str, Any]] = []
    geometry_all: list[dict[str, Any]] = []

    for dataset in parse_csv_list(args.datasets):
        print(f"[load] {dataset}", flush=True)
        dataset_dir = data_root / "data" / dataset
        if dataset == "BNCI2014001-4":
            dataset_dir = data_root / "data" / "BNCI2014001"
        x_path = dataset_dir / "X.npy"
        y_path = dataset_dir / "labels.npy"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing data files for {dataset}: {x_path}, {y_path}")

        X_full = np.load(x_path, mmap_mode="r")
        labels_full = np.load(y_path, allow_pickle=True)
        meta = load_meta(dataset_dir / "meta.csv")
        selected_indices, subject_ids = experimental_indices(dataset, labels_full)
        labels_selected_raw = labels_full[selected_indices]
        labels_encoded, label_map = encode_labels(labels_selected_raw)

        print(f"[metadata] {dataset}", flush=True)
        metadata_all.extend(
            metadata_audit(
                dataset,
                labels_selected_raw,
                labels_encoded,
                selected_indices,
                subject_ids,
                meta,
                label_map,
            )
        )

        print(f"[signal] {dataset}", flush=True)
        X_selected = np.asarray(X_full[selected_indices], dtype=np.float64)
        signal_all.extend(signal_quality_rows(dataset, X_selected, labels_encoded, subject_ids))

        if not args.skip_geometry:
            print(f"[geometry] {dataset}", flush=True)
            geometry_all.extend(geometry_rows(dataset, X_selected, labels_encoded, subject_ids))

        del X_selected

    write_csv(out_dir / "layer1_metadata_audit.csv", metadata_all)
    write_csv(out_dir / "layer2_signal_quality.csv", signal_all)
    if geometry_all:
        write_csv(out_dir / "layer3_riemannian_geometry.csv", geometry_all)

    acc_all = accuracy_rows(results_dir)
    merged = merge_rows(metadata_all, signal_all, geometry_all, acc_all)
    merged = add_interpretive_scores(merged)
    write_csv(out_dir / "mi_diagnostic_subject_summary.csv", merged)

    corr_metrics = [
        "riemann_dist_target_to_source",
        "riemann_target_class_distance",
        "tangent_lda_source_to_target_acc",
        "tangent_lda_within_subject_cv_acc",
        "max_abs_channel_mu_d",
        "max_abs_channel_beta_d",
        "artifact_trial_ratio",
        "bad_channel_count",
        "delta_to_mu_beta_ratio",
        "line50_to_8_30_ratio",
    ]
    corr_rows = spearman_table(merged, corr_metrics)
    write_csv(out_dir / "metric_accuracy_correlations.csv", corr_rows)
    render_report(out_dir / "mi_zero_shot_diagnostic_report.md", merged, corr_rows)
    print(f"[done] wrote diagnostics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
