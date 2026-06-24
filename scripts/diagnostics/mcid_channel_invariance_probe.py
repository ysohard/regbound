#!/usr/bin/env python3
"""M0 Probe-1: cheap falsification of MCID hypothesis H1 in tangent space.

See docs/METHOD_DESIGN.md (H1) and docs/PROJECT_GOAL.md.

H1 claims: cross-subject EEG difference is dominated by a subject-specific
*measurement channel* acting on the spatial covariance by congruence
    C_x = A_u  C_s  A_u^T ,
while the label-bearing *mechanism* is conserved. If so, a decoder made
invariant to the channel group {A_u} -- estimated from SOURCE subjects only --
should transfer better to unseen subjects, and especially should NOT flip on
posterior-swap subjects.

This probe tests that claim with a linear tangent-space oracle, because
`tangent_lda_source_to_target_acc` correlates rho=0.95 with the deep zero-shot
accuracy (results/diagnostics/mi_zero_shot_diagnostic_report.md). If the
channel-invariant linear oracle cannot lift the swap subset WITHOUT hurting the
mean, the deep MCID will not either -> stop before any GPU run.

Strict zero-shot: the channel group and the reference geometry are estimated
from source subjects only. The target subject's covariances are projected into
the source tangent frame; no target statistic is ever fitted.

Channel augmentation (the H1 operationalization, train-time only):
    canon_i = M_s^{-1/2} C_i M_s^{-1/2}      # mechanism of source trial i in a
                                              # canonical (whitened) frame
    C_aug   = M_t^{+1/2} canon_i M_t^{+1/2}  # same mechanism re-measured through
                                              # another SOURCE subject's channel
i.e. congruence by A = M_t^{1/2} M_s^{-1/2}, with M_t, M_s source subject means.
Training an LDA on the union over channels t forces a channel-invariant
discriminant. Baseline = LDA on the original source tangent features.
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
    riemannian_distance,
    riemannian_mean,
    spd_invsqrt,
    spd_sqrt,
    tangent_features,
    write_csv,
)


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


class SubjectGeometry:
    """Per-subject covariances and the SPD quantities reused across targets."""

    def __init__(self, covs: np.ndarray, labels: np.ndarray) -> None:
        self.covs = covs
        self.labels = labels
        self.mean = riemannian_mean(covs)
        self.sqrt_mean = spd_sqrt(self.mean)
        self.invsqrt_mean = spd_invsqrt(self.mean)
        # mechanism in the canonical (own-mean-whitened) frame; channel removed
        self.canon = np.einsum("ij,njk,kl->nil", self.invsqrt_mean, covs, self.invsqrt_mean)
        self.class_means = {
            int(k): riemannian_mean(covs[labels == k]) for k in np.unique(labels)
        }


def load_subject_geometry(dataset: str, data_root: Path) -> dict[int, SubjectGeometry]:
    spec = DATASET_SPECS[dataset]
    dataset_dir = data_root / "data" / dataset
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "labels.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing prepared data for {dataset}: {x_path}, {y_path}. Prepare it on the server."
        )
    labels_full = np.load(y_path, allow_pickle=True)
    X_full = np.load(x_path, mmap_mode="r")
    selected_indices, subject_ids = experimental_indices(dataset, labels_full)
    labels_encoded, _ = encode_labels(labels_full[selected_indices])
    X_selected = np.asarray(X_full[selected_indices], dtype=np.float64)

    geometry: dict[int, SubjectGeometry] = {}
    for subject in range(spec.subjects):
        pos = np.where(subject_ids == subject)[0]
        covs = covariances(bandpass(X_selected[pos], spec.sfreq))
        geometry[subject] = SubjectGeometry(covs, labels_encoded[pos])
        print(f"[geom] {dataset}-s{subject}: {len(pos)} trials", flush=True)
    return geometry


def swap_margin(geometry: dict[int, SubjectGeometry], target: int, sources: list[int], classes: list[int]) -> float:
    """Positive margin == posterior swap risk (target class closer to opposite source class)."""
    if len(classes) != 2:
        return float("nan")
    c0, c1 = classes
    src_cm = {k: riemannian_mean(np.asarray([geometry[s].class_means[k] for s in sources])) for k in classes}
    tgt_cm = {k: geometry[target].class_means[k] for k in classes}
    correct = riemannian_distance(tgt_cm[c0], src_cm[c0]) + riemannian_distance(tgt_cm[c1], src_cm[c1])
    swapped = riemannian_distance(tgt_cm[c0], src_cm[c1]) + riemannian_distance(tgt_cm[c1], src_cm[c0])
    return float(correct - swapped)


def channel_augmented_features(
    geometry: dict[int, SubjectGeometry],
    mechanism_sources: list[int],
    channel_sources: list[int],
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-measure every source mechanism through each source channel, then project to `reference`."""
    aug_covs: list[np.ndarray] = []
    aug_labels: list[np.ndarray] = []
    for s in mechanism_sources:
        canon = geometry[s].canon
        labels = geometry[s].labels
        for t in channel_sources:
            sqrt_t = geometry[t].sqrt_mean
            aug_covs.append(np.einsum("ij,njk,kl->nil", sqrt_t, canon, sqrt_t))
            aug_labels.append(labels)
    feats = tangent_features(np.concatenate(aug_covs, axis=0), reference)
    return feats, np.concatenate(aug_labels, axis=0)


def evaluate_target(
    geometry: dict[int, SubjectGeometry],
    target: int,
    classes: list[int],
    max_channels: int,
    seed: int,
) -> dict[str, Any]:
    sources = [s for s in geometry if s != target]
    reference = riemannian_mean(np.asarray([geometry[s].mean for s in sources]))

    source_covs = np.concatenate([geometry[s].covs for s in sources], axis=0)
    source_y = np.concatenate([geometry[s].labels for s in sources], axis=0)
    target_feat = tangent_features(geometry[target].covs, reference)
    target_y = geometry[target].labels

    # baseline: plain source tangent LDA -> target
    base_feat = tangent_features(source_covs, reference)
    lda_base = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(base_feat, source_y)
    baseline_acc = float(lda_base.score(target_feat, target_y))

    # channel-invariant: train LDA on the channel orbit of the source mechanisms
    rng = np.random.default_rng(seed + target)
    channels = sources if len(sources) <= max_channels else rng.choice(sources, max_channels, replace=False).tolist()
    aug_feat, aug_y = channel_augmented_features(geometry, sources, channels, reference)
    lda_aug = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(aug_feat, aug_y)
    channel_acc = float(lda_aug.score(target_feat, target_y))

    margin = swap_margin(geometry, target, sources, classes)
    return {
        "subject": target,
        "baseline_acc": round(baseline_acc, 6),
        "channel_inv_acc": round(channel_acc, 6),
        "gain": round(channel_acc - baseline_acc, 6),
        "swap_margin": round(margin, 6) if np.isfinite(margin) else "",
        "is_swap": int(margin > 0) if np.isfinite(margin) else "",
        "n_target": int(len(target_y)),
        "n_channels": len(channels),
    }


def summarize(dataset: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = np.asarray([r["baseline_acc"] for r in rows], dtype=float)
    chan = np.asarray([r["channel_inv_acc"] for r in rows], dtype=float)
    swap = np.asarray([r["is_swap"] == 1 for r in rows], dtype=bool)
    out = {
        "dataset": dataset,
        "n_subjects": len(rows),
        "baseline_mean": round(float(np.mean(base)), 6),
        "channel_inv_mean": round(float(np.mean(chan)), 6),
        "mean_gain": round(float(np.mean(chan - base)), 6),
        "baseline_worst": round(float(np.min(base)), 6),
        "channel_inv_worst": round(float(np.min(chan)), 6),
        "n_swap": int(np.sum(swap)),
        "swap_baseline_mean": round(float(np.mean(base[swap])), 6) if np.any(swap) else "",
        "swap_channel_inv_mean": round(float(np.mean(chan[swap])), 6) if np.any(swap) else "",
        "swap_gain": round(float(np.mean(chan[swap] - base[swap])), 6) if np.any(swap) else "",
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MCID M0 Probe-1: channel-invariance falsification in tangent space.")
    parser.add_argument("--data-root", default=str(REPO_ROOT), help="Root containing data/<dataset>/X.npy.")
    parser.add_argument("--results-dir", default="results", help="Directory receiving diagnostics/mcid_probe/.")
    parser.add_argument("--datasets", default="BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001")
    parser.add_argument("--subjects", default=None, help="Optional comma-separated subject ids for a smoke run.")
    parser.add_argument("--max-channels", type=int, default=6, help="Channels sampled per source mechanism (cost knob).")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.results_dir) / "diagnostics" / "mcid_probe"
    ensure_dir(out_dir)

    subject_filter = parse_int_csv(args.subjects) if args.subjects else None
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for dataset in parse_csv_list(args.datasets):
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        print(f"[load] {dataset}", flush=True)
        geometry = load_subject_geometry(dataset, data_root)
        classes = sorted({int(k) for s in geometry.values() for k in np.unique(s.labels)})
        targets = subject_filter if subject_filter is not None else sorted(geometry)
        rows: list[dict[str, Any]] = []
        for target in targets:
            row = evaluate_target(geometry, target, classes, args.max_channels, args.seed)
            row["dataset"] = dataset
            rows.append(row)
            print(
                f"[probe] {dataset}-s{target}: baseline={row['baseline_acc']:.3f} "
                f"channel_inv={row['channel_inv_acc']:.3f} gain={row['gain']:+.3f} "
                f"swap={row['is_swap']}",
                flush=True,
            )
        all_rows.extend(rows)
        summary = summarize(dataset, rows)
        summary_rows.append(summary)
        print(f"[summary] {summary}", flush=True)

    write_csv(out_dir / "channel_invariance_results.csv", all_rows)
    write_csv(out_dir / "channel_invariance_summary.csv", summary_rows)
    print(f"[done] wrote channel-invariance probe to {out_dir}", flush=True)
    print(
        "[go/no-go] H1 supported if swap_gain > 0 AND mean_gain >= 0 (Pareto). "
        "Otherwise stop before GPU; revisit docs/METHOD_DESIGN.md §10.",
        flush=True,
    )


if __name__ == "__main__":
    main()
