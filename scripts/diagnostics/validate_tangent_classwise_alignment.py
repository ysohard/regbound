#!/usr/bin/env python3
"""Validate tangent-space class-wise alignment for suspected MI swap risk.

This script builds on scripts/diagnostics/diagnose_mi_data.py and focuses on the follow-up
checks for subjects with positive Riemannian swap-risk margins:

1. 2 x 2 target-vs-source class-prototype distance matrix
2. bootstrap stability of the swap-risk margin
3. prototype/trial PCA coordinates and plots in a shared tangent space
4. source LDA target accuracy before/after oracle and pseudo class-wise recentering
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.diagnose_mi_data import (  # noqa: E402
    DATASET_SPECS,
    bandpass,
    covariances,
    encode_labels,
    ensure_dir,
    experimental_indices,
    riemannian_distance,
    riemannian_mean,
    tangent_features,
    write_csv,
)


DEFAULT_SUBJECTS = "BNCI2015001:10,1;BNCI2014002:13,7,8;BNCI2014001:4"


@dataclass
class DatasetGeometry:
    dataset: str
    subject_covs: dict[int, np.ndarray]
    subject_labels: dict[int, np.ndarray]
    subject_means: dict[int, np.ndarray]
    subject_class_means: dict[tuple[int, int], np.ndarray]
    classes: list[int]


def parse_subject_spec(value: str) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        dataset, raw_subjects = chunk.split(":", 1)
        out[dataset.strip()] = [int(item.strip()) for item in raw_subjects.split(",") if item.strip()]
    return out


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def ensure_dataset_files(dataset: str, data_root: Path, prepare_data: bool) -> None:
    dataset_dir = data_root / "data" / dataset
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "labels.npy"
    if x_path.exists() and y_path.exists():
        return

    if not prepare_data:
        raise FileNotFoundError(
            f"Missing prepared data for {dataset}: {x_path}, {y_path}. "
            "Prepare data on the server, or rerun with --prepare-data only in the intended data environment."
        )

    ensure_dir(dataset_dir)
    from utils.utils import dataset_to_file

    run_cwd = Path.cwd()
    try:
        os.chdir(data_root)
        print(f"[prepare] {dataset}: creating X.npy and labels.npy via MOABB", flush=True)
        dataset_to_file(dataset, True)
    finally:
        os.chdir(run_cwd)


def write_csv_appendable(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    write_csv(path, rows, fieldnames=fieldnames)


def load_dataset_geometry(dataset: str, data_root: Path, prepare_data: bool) -> DatasetGeometry:
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    ensure_dataset_files(dataset, data_root, prepare_data=prepare_data)
    dataset_dir = data_root / "data" / dataset
    labels_full = np.load(dataset_dir / "labels.npy", allow_pickle=True)
    X_full = np.load(dataset_dir / "X.npy", mmap_mode="r")
    selected_indices, subject_ids = experimental_indices(dataset, labels_full)
    labels_selected_raw = labels_full[selected_indices]
    labels_encoded, _ = encode_labels(labels_selected_raw)
    X_selected = np.asarray(X_full[selected_indices], dtype=np.float64)

    spec = DATASET_SPECS[dataset]
    subject_covs: dict[int, np.ndarray] = {}
    subject_labels: dict[int, np.ndarray] = {}
    subject_means: dict[int, np.ndarray] = {}
    subject_class_means: dict[tuple[int, int], np.ndarray] = {}

    for subject in range(spec.subjects):
        pos = np.where(subject_ids == subject)[0]
        filtered = bandpass(X_selected[pos], spec.sfreq)
        covs = covariances(filtered)
        labels = labels_encoded[pos]
        subject_covs[subject] = covs
        subject_labels[subject] = labels
        subject_means[subject] = riemannian_mean(covs)
        for klass in sorted(np.unique(labels).tolist()):
            subject_class_means[(subject, klass)] = riemannian_mean(covs[labels == klass])

    classes = sorted(np.unique(labels_encoded).tolist())
    return DatasetGeometry(
        dataset=dataset,
        subject_covs=subject_covs,
        subject_labels=subject_labels,
        subject_means=subject_means,
        subject_class_means=subject_class_means,
        classes=classes,
    )


def source_subjects_for(dataset: str, target: int) -> list[int]:
    return [subject for subject in range(DATASET_SPECS[dataset].subjects) if subject != target]


def source_prototypes(geometry: DatasetGeometry, target: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    source_subjects = source_subjects_for(geometry.dataset, target)
    source_mean = riemannian_mean(np.asarray([geometry.subject_means[subject] for subject in source_subjects]))
    source_class_means = {
        klass: riemannian_mean(
            np.asarray([geometry.subject_class_means[(subject, klass)] for subject in source_subjects])
        )
        for klass in geometry.classes
    }
    return source_mean, source_class_means


def target_prototypes(geometry: DatasetGeometry, target: int) -> dict[int, np.ndarray]:
    return {klass: geometry.subject_class_means[(target, klass)] for klass in geometry.classes}


def distance_metrics(
    source_class_means: dict[int, np.ndarray],
    target_class_means: dict[int, np.ndarray],
    classes: list[int],
) -> dict[str, float | int]:
    c0, c1 = classes
    d_t0_s0 = riemannian_distance(target_class_means[c0], source_class_means[c0])
    d_t0_s1 = riemannian_distance(target_class_means[c0], source_class_means[c1])
    d_t1_s0 = riemannian_distance(target_class_means[c1], source_class_means[c0])
    d_t1_s1 = riemannian_distance(target_class_means[c1], source_class_means[c1])
    correct_sum = d_t0_s0 + d_t1_s1
    swapped_sum = d_t0_s1 + d_t1_s0
    return {
        "d_T0_S0": d_t0_s0,
        "d_T0_S1": d_t0_s1,
        "d_T1_S0": d_t1_s0,
        "d_T1_S1": d_t1_s1,
        "correct_sum": correct_sum,
        "swapped_sum": swapped_sum,
        "margin": correct_sum - swapped_sum,
        "strict_cross_swap": int(d_t0_s1 < d_t0_s0 and d_t1_s0 < d_t1_s1),
        "one_sided_cross_swap": int(d_t0_s1 < d_t0_s0 or d_t1_s0 < d_t1_s1),
    }


def bootstrap_metrics(
    geometry: DatasetGeometry,
    target: int,
    source_class_means: dict[int, np.ndarray],
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    if n_boot <= 0:
        return {
            "bootstrap_margin_mean": float("nan"),
            "bootstrap_margin_ci_low": float("nan"),
            "bootstrap_margin_ci_high": float("nan"),
            "bootstrap_margin_positive_ratio": float("nan"),
            "bootstrap_strict_cross_swap_ratio": float("nan"),
        }

    rng = np.random.default_rng(seed)
    labels = geometry.subject_labels[target]
    covs = geometry.subject_covs[target]
    margins = []
    strict_flags = []
    for _ in range(n_boot):
        sampled_target_means = {}
        for klass in geometry.classes:
            idx = np.where(labels == klass)[0]
            sampled_idx = rng.choice(idx, size=len(idx), replace=True)
            sampled_target_means[klass] = riemannian_mean(covs[sampled_idx], max_iter=10)
        metrics = distance_metrics(source_class_means, sampled_target_means, geometry.classes)
        margins.append(float(metrics["margin"]))
        strict_flags.append(int(metrics["strict_cross_swap"]))

    margins_arr = np.asarray(margins, dtype=float)
    return {
        "bootstrap_margin_mean": float(np.mean(margins_arr)),
        "bootstrap_margin_ci_low": float(np.percentile(margins_arr, 2.5)),
        "bootstrap_margin_ci_high": float(np.percentile(margins_arr, 97.5)),
        "bootstrap_margin_positive_ratio": float(np.mean(margins_arr > 0)),
        "bootstrap_strict_cross_swap_ratio": float(np.mean(strict_flags)),
    }


def classwise_recenter(
    features: np.ndarray,
    assignment: np.ndarray,
    source_means: dict[int, np.ndarray],
    target_means: dict[int, np.ndarray],
    swapped: bool,
    classes: list[int],
) -> np.ndarray:
    c0, c1 = classes
    opposite = {c0: c1, c1: c0}
    aligned = features.copy()
    for klass in classes:
        idx = assignment == klass
        if not np.any(idx):
            continue
        source_key = opposite[klass] if swapped else klass
        aligned[idx] = features[idx] - target_means[klass] + source_means[source_key]
    return aligned


def pseudo_target_means(
    target_features: np.ndarray,
    pseudo_labels: np.ndarray,
    confidence: np.ndarray,
    classes: list[int],
    threshold: float,
    min_per_class: int,
) -> tuple[dict[int, np.ndarray] | None, int, int]:
    selected = confidence >= threshold
    means: dict[int, np.ndarray] = {}
    selected_total = 0
    selected_min = 10**9
    for klass in classes:
        idx = np.where(selected & (pseudo_labels == klass))[0]
        if len(idx) < min_per_class:
            ranked = np.where(pseudo_labels == klass)[0]
            ranked = ranked[np.argsort(confidence[ranked])[::-1]]
            idx = ranked[:min_per_class]
        if len(idx) == 0:
            return None, selected_total, 0
        selected_total += len(idx)
        selected_min = min(selected_min, len(idx))
        means[klass] = np.mean(target_features[idx], axis=0)
    return means, selected_total, selected_min


def balanced_topk_target_means(
    target_features: np.ndarray,
    pseudo_labels: np.ndarray,
    score: np.ndarray,
    classes: list[int],
    k: int,
) -> tuple[dict[int, np.ndarray] | None, int, int]:
    means: dict[int, np.ndarray] = {}
    selected_total = 0
    selected_min = 10**9
    for klass in classes:
        idx = np.where(pseudo_labels == klass)[0]
        if len(idx) == 0:
            return None, selected_total, 0
        ranked = idx[np.argsort(score[idx])[::-1]]
        chosen = ranked[: min(k, len(ranked))]
        selected_total += len(chosen)
        selected_min = min(selected_min, len(chosen))
        means[klass] = np.mean(target_features[chosen], axis=0)
    return means, selected_total, selected_min


def nearest_source_assignments(
    target_features: np.ndarray,
    source_means: dict[int, np.ndarray],
    classes: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    dist = np.column_stack([np.linalg.norm(target_features - source_means[klass], axis=1) for klass in classes])
    order = np.argsort(dist, axis=1)
    labels = np.asarray([classes[idx] for idx in order[:, 0]], dtype=int)
    if len(classes) == 2:
        confidence = dist[np.arange(len(dist)), order[:, 1]] - dist[np.arange(len(dist)), order[:, 0]]
    else:
        confidence = -dist[np.arange(len(dist)), order[:, 0]]
    return labels, confidence


def minmax_score(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros_like(values, dtype=float)
    low = float(np.min(values[finite]))
    high = float(np.max(values[finite]))
    if high <= low:
        out = np.zeros_like(values, dtype=float)
        out[finite] = 0.5
        return out
    out = (values - low) / (high - low)
    out[~finite] = 0.0
    return out


def binary_entropy_score(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-8, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(probs.shape[1])
    return 1.0 - entropy


def opposite_labels(labels: np.ndarray, classes: list[int]) -> np.ndarray:
    c0, c1 = classes
    opposite = {c0: c1, c1: c0}
    return np.asarray([opposite[int(label)] for label in labels], dtype=int)


def cluster_source_permutation(
    centers: np.ndarray,
    source_means: dict[int, np.ndarray],
    classes: list[int],
) -> tuple[dict[int, int], float, str]:
    if len(classes) != 2 or len(centers) != 2:
        raise ValueError("cluster permutation diagnostics currently expect exactly two classes/clusters")

    c0, c1 = classes
    identity_cost = np.linalg.norm(centers[0] - source_means[c0]) + np.linalg.norm(centers[1] - source_means[c1])
    swapped_cost = np.linalg.norm(centers[0] - source_means[c1]) + np.linalg.norm(centers[1] - source_means[c0])
    if identity_cost <= swapped_cost:
        return {0: c0, 1: c1}, float(swapped_cost - identity_cost), "source_best_identity"
    return {0: c1, 1: c0}, float(identity_cost - swapped_cost), "source_best_swapped"


def kmeans_target_assignments(
    target_features: np.ndarray,
    source_means: dict[int, np.ndarray],
    classes: list[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
    model = KMeans(n_clusters=len(classes), n_init=25, random_state=seed)
    cluster_ids = model.fit_predict(target_features)
    centers = model.cluster_centers_
    mapping, permutation_margin, permutation = cluster_source_permutation(centers, source_means, classes)
    labels = np.asarray([mapping[int(cluster_id)] for cluster_id in cluster_ids], dtype=int)

    center_dist = np.column_stack([np.linalg.norm(target_features - center, axis=1) for center in centers])
    order = np.argsort(center_dist, axis=1)
    cluster_margin = center_dist[np.arange(len(center_dist)), order[:, 1]] - center_dist[np.arange(len(center_dist)), order[:, 0]]
    return labels, cluster_margin, cluster_ids, centers, permutation_margin, permutation


def source_distance_margin_for_labels(
    target_features: np.ndarray,
    labels: np.ndarray,
    source_means: dict[int, np.ndarray],
    classes: list[int],
) -> np.ndarray:
    dist = np.column_stack([np.linalg.norm(target_features - source_means[klass], axis=1) for klass in classes])
    class_to_col = {klass: i for i, klass in enumerate(classes)}
    own = np.asarray([dist[i, class_to_col[int(label)]] for i, label in enumerate(labels)])
    other = np.asarray([np.min(np.delete(dist[i], class_to_col[int(label)])) for i, label in enumerate(labels)])
    return other - own


def separation_score_for_labels(
    target_features: np.ndarray,
    labels: np.ndarray,
    centers_by_class: dict[int, np.ndarray],
    classes: list[int],
) -> np.ndarray:
    c0, c1 = classes
    axis = centers_by_class[c1] - centers_by_class[c0]
    norm = float(np.linalg.norm(axis))
    if norm == 0:
        return np.zeros(len(target_features), dtype=float)
    axis = axis / norm
    midpoint = 0.5 * (centers_by_class[c0] + centers_by_class[c1])
    signed = (target_features - midpoint) @ axis
    return np.where(labels == c1, signed, -signed)


def constrained_topk_target_means(
    target_features: np.ndarray,
    pseudo_labels: np.ndarray,
    score: np.ndarray,
    candidate_mask: np.ndarray,
    classes: list[int],
    k: int,
    min_per_class: int,
) -> tuple[dict[int, np.ndarray] | None, int, int, int, int]:
    means: dict[int, np.ndarray] = {}
    selected_total = 0
    selected_min = 10**9
    fallback_total = 0
    candidate_total = int(np.sum(candidate_mask))
    for klass in classes:
        idx = np.where(candidate_mask & (pseudo_labels == klass))[0]
        if len(idx) < min_per_class:
            fallback_total += max(0, min_per_class - len(idx))
            idx = np.where(pseudo_labels == klass)[0]
        if len(idx) == 0:
            return None, selected_total, 0, candidate_total, fallback_total
        ranked = idx[np.argsort(score[idx])[::-1]]
        chosen = ranked[: min(k, len(ranked))]
        selected_total += len(chosen)
        selected_min = min(selected_min, len(chosen))
        means[klass] = np.mean(target_features[chosen], axis=0)
    return means, selected_total, selected_min, candidate_total, fallback_total


def score_prototype_estimation(
    strategy: str,
    param: str,
    target_features: np.ndarray,
    target_y: np.ndarray,
    pseudo_labels: np.ndarray,
    confidence: np.ndarray,
    source_means: dict[int, np.ndarray],
    pseudo_means: dict[int, np.ndarray] | None,
    selected_total: int,
    selected_min: int,
    lda: LinearDiscriminantAnalysis,
    classes: list[int],
    baseline_acc: float,
    oracle_identity_acc: float,
    oracle_swapped_acc: float,
    candidate_total: int,
    fallback_total: int,
    permutation: str,
    permutation_margin: float,
) -> dict[str, Any]:
    row = score_pseudo_alignment(
        strategy,
        param,
        target_features,
        target_y,
        pseudo_labels,
        confidence,
        source_means,
        pseudo_means,
        selected_total,
        selected_min,
        lda,
        classes,
        baseline_acc,
        oracle_identity_acc,
        oracle_swapped_acc,
    )
    row.update(
        {
            "candidate_total": candidate_total,
            "fallback_total": fallback_total,
            "assignment_permutation": permutation,
            "permutation_margin": permutation_margin,
        }
    )
    return row


def prototype_estimation_sweep_rows(
    target_features: np.ndarray,
    target_y: np.ndarray,
    lda: LinearDiscriminantAnalysis,
    source_means: dict[int, np.ndarray],
    classes: list[int],
    baseline_acc: float,
    oracle_identity_acc: float,
    oracle_swapped_acc: float,
    topks: list[int],
    min_pseudo_per_class: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    probs = lda.predict_proba(target_features)
    lda_labels = lda.classes_[np.argmax(probs, axis=1)]
    lda_confidence = np.max(probs, axis=1)
    lda_entropy_confidence = binary_entropy_score(probs)
    nearest_labels, nearest_confidence = nearest_source_assignments(target_features, source_means, classes)
    cluster_labels, cluster_margin, cluster_ids, centers, permutation_margin, permutation = kmeans_target_assignments(
        target_features, source_means, classes, seed=seed
    )
    swapped_cluster_labels = opposite_labels(cluster_labels, classes)

    centers_by_class = {
        klass: centers[cluster_id]
        for cluster_id, klass in cluster_source_permutation(centers, source_means, classes)[0].items()
    }
    separation_margin = separation_score_for_labels(target_features, cluster_labels, centers_by_class, classes)
    source_margin_cluster = source_distance_margin_for_labels(target_features, cluster_labels, source_means, classes)
    source_margin_lda = source_distance_margin_for_labels(target_features, lda_labels, source_means, classes)

    cluster_score = 0.55 * minmax_score(cluster_margin) + 0.30 * minmax_score(separation_margin) + 0.15 * minmax_score(source_margin_cluster)
    joint_score = (
        0.35 * minmax_score(lda_confidence)
        + 0.25 * minmax_score(lda_entropy_confidence)
        + 0.20 * minmax_score(cluster_margin)
        + 0.20 * minmax_score(source_margin_lda)
    )
    strict_consensus = (lda_labels == cluster_labels) & (lda_labels == nearest_labels)
    lda_cluster_consensus = lda_labels == cluster_labels
    separation_positive = separation_margin > 0

    strategy_specs = [
        (
            "target_kmeans_topk",
            cluster_labels,
            cluster_score,
            np.ones(len(target_features), dtype=bool),
            permutation,
            permutation_margin,
        ),
        (
            "target_kmeans_swapped_topk",
            swapped_cluster_labels,
            cluster_score,
            np.ones(len(target_features), dtype=bool),
            "opposite_of_source_best",
            permutation_margin,
        ),
        (
            "lda_cluster_consensus_topk",
            lda_labels,
            joint_score,
            lda_cluster_consensus,
            permutation,
            permutation_margin,
        ),
        (
            "strict_consensus_topk",
            lda_labels,
            joint_score,
            strict_consensus,
            permutation,
            permutation_margin,
        ),
        (
            "cluster_separation_topk",
            cluster_labels,
            0.70 * minmax_score(separation_margin) + 0.30 * minmax_score(cluster_margin),
            separation_positive,
            permutation,
            permutation_margin,
        ),
    ]

    for topk in topks:
        for strategy, labels, score, candidate_mask, assignment_permutation, margin in strategy_specs:
            means, selected_total, selected_min, candidate_total, fallback_total = constrained_topk_target_means(
                target_features,
                labels,
                score,
                candidate_mask,
                classes,
                k=topk,
                min_per_class=min_pseudo_per_class,
            )
            rows.append(
                score_prototype_estimation(
                    strategy,
                    f"k={topk}",
                    target_features,
                    target_y,
                    labels,
                    score,
                    source_means,
                    means,
                    selected_total,
                    selected_min,
                    lda,
                    classes,
                    baseline_acc,
                    oracle_identity_acc,
                    oracle_swapped_acc,
                    candidate_total,
                    fallback_total,
                    assignment_permutation,
                    margin,
                )
            )

    _ = cluster_ids
    return rows


def score_pseudo_alignment(
    strategy: str,
    param: str,
    target_features: np.ndarray,
    target_y: np.ndarray,
    pseudo_labels: np.ndarray,
    confidence: np.ndarray,
    source_means: dict[int, np.ndarray],
    pseudo_means: dict[int, np.ndarray] | None,
    selected_total: int,
    selected_min: int,
    lda: LinearDiscriminantAnalysis,
    classes: list[int],
    baseline_acc: float,
    oracle_identity_acc: float,
    oracle_swapped_acc: float,
    iterations: int = 0,
) -> dict[str, Any]:
    if pseudo_means is None:
        identity_acc = swapped_acc = float("nan")
    else:
        identity_features = classwise_recenter(
            target_features, pseudo_labels, source_means, pseudo_means, swapped=False, classes=classes
        )
        swapped_features = classwise_recenter(
            target_features, pseudo_labels, source_means, pseudo_means, swapped=True, classes=classes
        )
        identity_acc = float(lda.score(identity_features, target_y))
        swapped_acc = float(lda.score(swapped_features, target_y))

    return {
        "strategy": strategy,
        "param": param,
        "iterations": iterations,
        "baseline_acc": baseline_acc,
        "oracle_identity_align_acc": oracle_identity_acc,
        "oracle_swapped_align_acc": oracle_swapped_acc,
        "identity_align_acc": identity_acc,
        "swapped_align_acc": swapped_acc,
        "identity_gain": identity_acc - baseline_acc if np.isfinite(identity_acc) else float("nan"),
        "swapped_gain": swapped_acc - baseline_acc if np.isfinite(swapped_acc) else float("nan"),
        "oracle_identity_gap": oracle_identity_acc - identity_acc if np.isfinite(identity_acc) else float("nan"),
        "pseudo_label_acc": float(np.mean(pseudo_labels == target_y)),
        "mean_confidence": float(np.mean(confidence)),
        "selected_total": selected_total,
        "selected_min_per_class": selected_min,
        "pred_class0_count": int(np.sum(pseudo_labels == classes[0])),
        "pred_class1_count": int(np.sum(pseudo_labels == classes[1])),
    }


def iterative_recenter_labels(
    target_features: np.ndarray,
    initial_labels: np.ndarray,
    initial_confidence: np.ndarray,
    source_means: dict[int, np.ndarray],
    lda: LinearDiscriminantAnalysis,
    classes: list[int],
    topk: int,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray] | None, int, int]:
    labels = initial_labels.copy()
    confidence = initial_confidence.copy()
    means: dict[int, np.ndarray] | None = None
    selected_total = 0
    selected_min = 0
    for _ in range(iterations):
        means, selected_total, selected_min = balanced_topk_target_means(
            target_features, labels, confidence, classes, k=topk
        )
        if means is None:
            return labels, confidence, None, selected_total, selected_min
        aligned = classwise_recenter(target_features, labels, source_means, means, swapped=False, classes=classes)
        probs = lda.predict_proba(aligned)
        labels = lda.classes_[np.argmax(probs, axis=1)]
        confidence = np.max(probs, axis=1)

    means, selected_total, selected_min = balanced_topk_target_means(target_features, labels, confidence, classes, k=topk)
    return labels, confidence, means, selected_total, selected_min


def pseudo_strategy_sweep_rows(
    target_features: np.ndarray,
    target_y: np.ndarray,
    lda: LinearDiscriminantAnalysis,
    source_means: dict[int, np.ndarray],
    classes: list[int],
    baseline_acc: float,
    oracle_identity_acc: float,
    oracle_swapped_acc: float,
    thresholds: list[float],
    topks: list[int],
    min_pseudo_per_class: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    probs = lda.predict_proba(target_features)
    lda_labels = lda.classes_[np.argmax(probs, axis=1)]
    lda_confidence = np.max(probs, axis=1)

    for threshold in thresholds:
        means, selected_total, selected_min = pseudo_target_means(
            target_features, lda_labels, lda_confidence, classes, threshold=threshold, min_per_class=min_pseudo_per_class
        )
        rows.append(
            score_pseudo_alignment(
                "lda_threshold",
                f"threshold={threshold:g}",
                target_features,
                target_y,
                lda_labels,
                lda_confidence,
                source_means,
                means,
                selected_total,
                selected_min,
                lda,
                classes,
                baseline_acc,
                oracle_identity_acc,
                oracle_swapped_acc,
            )
        )

    for topk in topks:
        means, selected_total, selected_min = balanced_topk_target_means(
            target_features, lda_labels, lda_confidence, classes, k=topk
        )
        rows.append(
            score_pseudo_alignment(
                "lda_balanced_topk",
                f"k={topk}",
                target_features,
                target_y,
                lda_labels,
                lda_confidence,
                source_means,
                means,
                selected_total,
                selected_min,
                lda,
                classes,
                baseline_acc,
                oracle_identity_acc,
                oracle_swapped_acc,
            )
        )

    nearest_labels, nearest_confidence = nearest_source_assignments(target_features, source_means, classes)
    for topk in topks:
        means, selected_total, selected_min = balanced_topk_target_means(
            target_features, nearest_labels, nearest_confidence, classes, k=topk
        )
        rows.append(
            score_pseudo_alignment(
                "nearest_source_topk",
                f"k={topk}",
                target_features,
                target_y,
                nearest_labels,
                nearest_confidence,
                source_means,
                means,
                selected_total,
                selected_min,
                lda,
                classes,
                baseline_acc,
                oracle_identity_acc,
                oracle_swapped_acc,
            )
        )

    for topk in topks:
        for iterations in [1, 2, 3]:
            labels, confidence, means, selected_total, selected_min = iterative_recenter_labels(
                target_features,
                lda_labels,
                lda_confidence,
                source_means,
                lda,
                classes,
                topk=topk,
                iterations=iterations,
            )
            rows.append(
                score_pseudo_alignment(
                    "iterative_lda_topk",
                    f"k={topk}",
                    target_features,
                    target_y,
                    labels,
                    confidence,
                    source_means,
                    means,
                    selected_total,
                    selected_min,
                    lda,
                    classes,
                    baseline_acc,
                    oracle_identity_acc,
                    oracle_swapped_acc,
                    iterations=iterations,
                )
            )

    return rows


def alignment_rows_and_pca(
    geometry: DatasetGeometry,
    target: int,
    source_mean: np.ndarray,
    source_class_means_spd: dict[int, np.ndarray],
    out_dir: Path,
    pseudo_threshold: float,
    min_pseudo_per_class: int,
    pseudo_thresholds: list[float],
    pseudo_topks: list[int],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    source_subjects = source_subjects_for(geometry.dataset, target)
    source_covs = np.concatenate([geometry.subject_covs[subject] for subject in source_subjects], axis=0)
    source_y = np.concatenate([geometry.subject_labels[subject] for subject in source_subjects], axis=0)
    target_covs = geometry.subject_covs[target]
    target_y = geometry.subject_labels[target]

    source_features = tangent_features(source_covs, source_mean)
    target_features = tangent_features(target_covs, source_mean)
    source_means = {klass: np.mean(source_features[source_y == klass], axis=0) for klass in geometry.classes}
    target_means = {klass: np.mean(target_features[target_y == klass], axis=0) for klass in geometry.classes}

    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(source_features, source_y)
    baseline_acc = float(lda.score(target_features, target_y))

    oracle_identity = classwise_recenter(
        target_features, target_y, source_means, target_means, swapped=False, classes=geometry.classes
    )
    oracle_swapped = classwise_recenter(
        target_features, target_y, source_means, target_means, swapped=True, classes=geometry.classes
    )
    oracle_identity_acc = float(lda.score(oracle_identity, target_y))
    oracle_swapped_acc = float(lda.score(oracle_swapped, target_y))

    probs = lda.predict_proba(target_features)
    pseudo_labels = lda.classes_[np.argmax(probs, axis=1)]
    confidence = np.max(probs, axis=1)
    pseudo_means, pseudo_selected_total, pseudo_selected_min = pseudo_target_means(
        target_features,
        pseudo_labels,
        confidence,
        geometry.classes,
        threshold=pseudo_threshold,
        min_per_class=min_pseudo_per_class,
    )

    if pseudo_means is None:
        pseudo_identity_acc = float("nan")
        pseudo_swapped_acc = float("nan")
    else:
        pseudo_identity = classwise_recenter(
            target_features, pseudo_labels, source_means, pseudo_means, swapped=False, classes=geometry.classes
        )
        pseudo_swapped = classwise_recenter(
            target_features, pseudo_labels, source_means, pseudo_means, swapped=True, classes=geometry.classes
        )
        pseudo_identity_acc = float(lda.score(pseudo_identity, target_y))
        pseudo_swapped_acc = float(lda.score(pseudo_swapped, target_y))

    row = {
        "dataset": geometry.dataset,
        "subject": target,
        "baseline_acc": baseline_acc,
        "oracle_identity_align_acc": oracle_identity_acc,
        "oracle_swapped_align_acc": oracle_swapped_acc,
        "pseudo_identity_align_acc": pseudo_identity_acc,
        "pseudo_swapped_align_acc": pseudo_swapped_acc,
        "pseudo_threshold": pseudo_threshold,
        "pseudo_selected_total": pseudo_selected_total,
        "pseudo_selected_min_per_class": pseudo_selected_min,
        "pseudo_label_acc": float(np.mean(pseudo_labels == target_y)),
        "pseudo_mean_confidence": float(np.mean(confidence)),
    }

    sweep_rows = pseudo_strategy_sweep_rows(
        target_features,
        target_y,
        lda,
        source_means,
        geometry.classes,
        baseline_acc,
        oracle_identity_acc,
        oracle_swapped_acc,
        thresholds=pseudo_thresholds,
        topks=pseudo_topks,
        min_pseudo_per_class=min_pseudo_per_class,
    )
    for sweep_row in sweep_rows:
        sweep_row["dataset"] = geometry.dataset
        sweep_row["subject"] = target

    prototype_sweep_rows = prototype_estimation_sweep_rows(
        target_features,
        target_y,
        lda,
        source_means,
        geometry.classes,
        baseline_acc,
        oracle_identity_acc,
        oracle_swapped_acc,
        topks=pseudo_topks,
        min_pseudo_per_class=min_pseudo_per_class,
        seed=seed,
    )
    for sweep_row in prototype_sweep_rows:
        sweep_row["dataset"] = geometry.dataset
        sweep_row["subject"] = target

    pca_rows = prototype_pca_rows(
        geometry,
        target,
        source_features,
        source_y,
        target_features,
        target_y,
        source_means,
        target_means,
        source_class_means_spd,
        out_dir,
    )
    return row, pca_rows, sweep_rows, prototype_sweep_rows


def prototype_pca_rows(
    geometry: DatasetGeometry,
    target: int,
    source_features: np.ndarray,
    source_y: np.ndarray,
    target_features: np.ndarray,
    target_y: np.ndarray,
    source_means: dict[int, np.ndarray],
    target_means: dict[int, np.ndarray],
    source_class_means_spd: dict[int, np.ndarray],
    out_dir: Path,
) -> list[dict[str, Any]]:
    prototype_features = []
    prototype_labels = []
    for domain, means in [("source", source_means), ("target", target_means)]:
        for klass in geometry.classes:
            prototype_features.append(means[klass])
            prototype_labels.append((domain, klass, f"{domain.upper()[0]}{klass}"))

    combined = np.vstack([source_features, target_features, np.asarray(prototype_features)])
    coords = PCA(n_components=2, random_state=7).fit_transform(combined)
    source_coords = coords[: len(source_features)]
    target_coords = coords[len(source_features) : len(source_features) + len(target_features)]
    proto_coords = coords[-len(prototype_features) :]

    rows: list[dict[str, Any]] = []
    for i, (pc1, pc2) in enumerate(source_coords):
        rows.append(
            {
                "dataset": geometry.dataset,
                "subject": target,
                "point_type": "trial",
                "domain": "source",
                "class": int(source_y[i]),
                "label": "",
                "trial_index": i,
                "pc1": float(pc1),
                "pc2": float(pc2),
            }
        )
    for i, (pc1, pc2) in enumerate(target_coords):
        rows.append(
            {
                "dataset": geometry.dataset,
                "subject": target,
                "point_type": "trial",
                "domain": "target",
                "class": int(target_y[i]),
                "label": "",
                "trial_index": i,
                "pc1": float(pc1),
                "pc2": float(pc2),
            }
        )
    for (domain, klass, label), (pc1, pc2) in zip(prototype_labels, proto_coords):
        rows.append(
            {
                "dataset": geometry.dataset,
                "subject": target,
                "point_type": "prototype",
                "domain": domain,
                "class": int(klass),
                "label": label,
                "trial_index": "",
                "pc1": float(pc1),
                "pc2": float(pc2),
            }
        )

    plot_prototypes(geometry.dataset, target, source_coords, source_y, target_coords, target_y, proto_coords, prototype_labels, out_dir)
    _ = source_class_means_spd
    return rows


def plot_prototypes(
    dataset: str,
    subject: int,
    source_coords: np.ndarray,
    source_y: np.ndarray,
    target_coords: np.ndarray,
    target_y: np.ndarray,
    proto_coords: np.ndarray,
    prototype_labels: list[tuple[str, int, str]],
    out_dir: Path,
) -> None:
    colors = {0: "#2563eb", 1: "#dc2626"}
    markers = {"source": "o", "target": "^"}
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=140)
    for klass in sorted(np.unique(source_y).tolist()):
        ax.scatter(
            source_coords[source_y == klass, 0],
            source_coords[source_y == klass, 1],
            s=9,
            alpha=0.13,
            c=colors.get(int(klass), "#6b7280"),
            marker=markers["source"],
            linewidths=0,
            label=f"source class {klass}",
        )
    for klass in sorted(np.unique(target_y).tolist()):
        ax.scatter(
            target_coords[target_y == klass, 0],
            target_coords[target_y == klass, 1],
            s=22,
            alpha=0.58,
            c=colors.get(int(klass), "#6b7280"),
            marker=markers["target"],
            edgecolors="white",
            linewidths=0.35,
            label=f"target class {klass}",
        )
    for (domain, klass, label), (pc1, pc2) in zip(prototype_labels, proto_coords):
        marker = "X" if domain == "source" else "P"
        ax.scatter(
            [pc1],
            [pc2],
            s=150,
            c=colors.get(int(klass), "#111827"),
            marker=marker,
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )
        ax.annotate(label, (pc1, pc2), textcoords="offset points", xytext=(6, 6), fontsize=9, weight="bold")
    ax.axhline(0, color="#e5e7eb", linewidth=0.8)
    ax.axvline(0, color="#e5e7eb", linewidth=0.8)
    ax.set_title(f"{dataset}-s{subject}: tangent PCA prototypes")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"prototype_plot_{dataset}_s{subject}.png")
    plt.close(fig)


def round_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rounded = []
    for row in rows:
        new_row = {}
        for key, value in row.items():
            if isinstance(value, float):
                new_row[key] = round(value, 8) if np.isfinite(value) else ""
            else:
                new_row[key] = value
        rounded.append(new_row)
    return rounded


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate tangent class-wise alignment for MI swap-risk subjects.")
    parser.add_argument("--data-root", default=str(REPO_ROOT), help="Repository/data root containing data/<dataset>.")
    parser.add_argument("--results-dir", default="results", help="Directory receiving diagnostics/classwise_alignment/.")
    parser.add_argument("--subjects", default=DEFAULT_SUBJECTS, help="Dataset subject spec, e.g. BNCI2015001:10,1;BNCI2014002:13")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pseudo-threshold", type=float, default=0.6)
    parser.add_argument("--min-pseudo-per-class", type=int, default=10)
    parser.add_argument("--pseudo-thresholds", default="0.55,0.6,0.65,0.7,0.75,0.8")
    parser.add_argument("--pseudo-topks", default="5,10,20,30,40")
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Create missing data/<dataset>/X.npy via MOABB. Use this on the server only.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "classwise_alignment"
    ensure_dir(out_dir)

    subject_spec = parse_subject_spec(args.subjects)
    distance_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    pca_rows: list[dict[str, Any]] = []
    pseudo_sweep_rows: list[dict[str, Any]] = []
    prototype_sweep_rows: list[dict[str, Any]] = []
    pseudo_thresholds = parse_float_csv(args.pseudo_thresholds)
    pseudo_topks = parse_int_csv(args.pseudo_topks)

    for dataset, targets in subject_spec.items():
        print(f"[load] {dataset}", flush=True)
        geometry = load_dataset_geometry(dataset, data_root, prepare_data=args.prepare_data)
        if len(geometry.classes) != 2:
            raise ValueError(f"{dataset} must have exactly two classes, got {geometry.classes}")
        for target in targets:
            print(f"[subject] {dataset}-s{target}", flush=True)
            source_mean, source_class_means = source_prototypes(geometry, target)
            target_class_means = target_prototypes(geometry, target)
            dist = distance_metrics(source_class_means, target_class_means, geometry.classes)
            boot = bootstrap_metrics(geometry, target, source_class_means, args.n_bootstrap, seed=args.seed + target)
            distance_rows.append({"dataset": dataset, "subject": target, **dist, **boot})

            align_row, subject_pca_rows, subject_sweep_rows, subject_prototype_sweep_rows = alignment_rows_and_pca(
                geometry,
                target,
                source_mean,
                source_class_means,
                out_dir,
                pseudo_threshold=args.pseudo_threshold,
                min_pseudo_per_class=args.min_pseudo_per_class,
                pseudo_thresholds=pseudo_thresholds,
                pseudo_topks=pseudo_topks,
                seed=args.seed + target,
            )
            alignment_rows.append({**align_row, **dist, **boot})
            pca_rows.extend(subject_pca_rows)
            for sweep_row in subject_sweep_rows:
                pseudo_sweep_rows.append({**sweep_row, **dist, **boot})
            for sweep_row in subject_prototype_sweep_rows:
                prototype_sweep_rows.append({**sweep_row, **dist, **boot})

    write_csv_appendable(out_dir / "swap_distance_matrix.csv", round_rows(distance_rows))
    write_csv_appendable(out_dir / "classwise_alignment_results.csv", round_rows(alignment_rows))
    write_csv_appendable(out_dir / "pseudo_strategy_sweep.csv", round_rows(pseudo_sweep_rows))
    write_csv_appendable(out_dir / "prototype_estimation_sweep.csv", round_rows(prototype_sweep_rows))
    write_csv_appendable(out_dir / "prototype_pca_coordinates.csv", round_rows(pca_rows))
    print(f"[done] wrote class-wise alignment diagnostics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
