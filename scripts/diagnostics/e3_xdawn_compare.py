#!/usr/bin/env python3
"""E3 three-frame comparison for the P300 frame dissociation (Figure 3 + Figure 1 inputs).

Merges the recovery-vs-k curves of the P300 measurement frames and emits a machine-readable
table + a figure. Four frames per dataset:

  plaincov+MDM   results/diagnostics/regbound_xdawn/<ds>/spatialcov/   (matched MDM control)
  spatial RA     results/diagnostics/regbound/<ds>/                    (ERPcov + tangent-LDA, LABEL-FREE k)
  xDAWN+RA       results/diagnostics/regbound_xdawn/<ds>/xdawn/        (XdawnCov + MDM,   LABELED k)
  temporal       results/diagnostics/regbound_temporal/<ds>/          (raw-ERP nearest-centroid, LABELED k)

Reframed conclusion (see docs/regbound_handoff.md): the literal 'xDAWN headroom intermediate'
criterion is the wrong yardstick (cross-classifier, not apples-to-apples). The robust findings are
(1) the matched-MDM frame contrast plaincov->xDAWN (same classifier, only the frame changes), and
(2) the labeled-vs-unlabeled asymmetry: P300 frames carrying the time-locked ERP (xDAWN/temporal)
require LABELS and a single labeled shot HURTS (k=1 recovery < 0, stable over 7 seeds), whereas the
oscillatory spatial frame (MI/SSVEP, E1) recovers from UNLABELED single trials (k=1 floor > 0).

Writes: results/diagnostics/e3_xdawn_compare.csv
        results/figures/regbound_e3_xdawn.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG = REPO_ROOT / "results/diagnostics"
DATASETS = ["BNCI2014_009", "BNCI2015_003"]

# frame -> (kcurve csv path template, acc col, recovery col, summary csv, floor col, headroom col)
FRAMES = {
    "plaincov+MDM": dict(
        kcurve="regbound_xdawn/{ds}/spatialcov/kcurve_summary.csv", acc="mean_acc",
        rec="mean_recovery_frac", summ="regbound_xdawn/{ds}/spatialcov/registration_summary.csv",
        floor="baseline_mean", head="oracle_gain_pct_headroom", color="#888888", labeled=True),
    "spatial RA (LDA)": dict(
        kcurve="regbound/{ds}/registration_kcurve_summary.csv", acc="mean_acc",
        rec="recovery_frac", summ="regbound/{ds}/registration_summary.csv",
        floor="baseline_mean", head=None, color="#1f77b4", labeled=False),
    "xDAWN+RA (MDM)": dict(
        kcurve="regbound_xdawn/{ds}/xdawn/kcurve_summary.csv", acc="mean_acc",
        rec="mean_recovery_frac", summ="regbound_xdawn/{ds}/xdawn/registration_summary.csv",
        floor="baseline_mean", head="oracle_gain_pct_headroom", color="#d62728", labeled=True),
    "temporal (NC)": dict(
        kcurve="regbound_temporal/{ds}/kcurve_summary.csv", acc="mean_acc",
        rec="mean_recovery_frac", summ="regbound_temporal/{ds}/registration_summary.csv",
        floor="baseline_mean", head="oracle_gain_pct_headroom", color="#2ca02c", labeled=True),
}


def _read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _kval(k: str) -> float:
    return 1e9 if k == "all" else float(k)


def _headroom(summ_rows: list[dict], cfg: dict) -> float:
    r = summ_rows[0]
    if cfg["head"] is not None:
        return float(r[cfg["head"]])
    # battery summary lacks pct_headroom: compute gain/(1-floor)
    floor = float(r["baseline_mean"])
    oracle = float(r["oracle_reg_mean"])
    return (oracle - floor) / max(1e-6, 1.0 - floor)


def main() -> None:
    merged: list[dict] = []
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(6.2 * len(DATASETS), 9.0))

    for col, ds in enumerate(DATASETS):
        ax_acc, ax_rec = axes[0][col], axes[1][col]
        for frame, cfg in FRAMES.items():
            kpath = DIAG / cfg["kcurve"].format(ds=ds)
            spath = DIAG / cfg["summ"].format(ds=ds)
            if not kpath.exists() or not spath.exists():
                print(f"[warn] missing {frame} for {ds}: {kpath.exists()=} {spath.exists()=}")
                continue
            rows = _read_csv(kpath)
            summ = _read_csv(spath)
            floor = float(summ[0][cfg["floor"]])
            head = _headroom(summ, cfg)

            ks = [r["k"] for r in rows]
            order = sorted(range(len(ks)), key=lambda i: _kval(ks[i]))
            ks = [ks[i] for i in order]
            accs = [float(rows[i][cfg["acc"]]) for i in order]
            recs = [float(rows[i][cfg["rec"]]) if rows[i][cfg["rec"]] not in ("", None) else np.nan
                    for i in order]
            x = list(range(len(ks)))
            lab = f"{frame} [{'lab' if cfg['labeled'] else 'unlab'} k]  H={head*100:.0f}%"

            ax_acc.plot(x, accs, "-o", color=cfg["color"], label=lab, ms=4)
            ax_acc.axhline(floor, ls=":", color=cfg["color"], lw=1, alpha=0.6)
            ax_rec.plot(x, recs, "-o", color=cfg["color"], label=frame, ms=4)

            for k, a, rc in zip(ks, accs, recs):
                merged.append(dict(dataset=ds, frame=frame,
                                   labeled_k=cfg["labeled"], k=k,
                                   mean_acc=round(a, 4),
                                   recovery_frac=("" if np.isnan(rc) else round(rc, 4)),
                                   oracle_headroom=round(head, 4), floor=round(floor, 4)))
            ax_acc.set_xticks(x); ax_acc.set_xticklabels(ks)
            ax_rec.set_xticks(x); ax_rec.set_xticklabels(ks)

        ax_acc.set_title(f"{ds}: balanced acc vs k (template/reference trials)")
        ax_acc.set_xlabel("k"); ax_acc.set_ylabel("balanced accuracy")
        ax_acc.legend(fontsize=7, loc="lower right"); ax_acc.grid(alpha=0.3)
        ax_rec.axhline(0, color="k", lw=0.8); ax_rec.axhline(1, color="k", ls="--", lw=0.8, alpha=0.5)
        ax_rec.set_ylim(-3.2, 1.4)  # clip: tiny-gap frames blow up the recovery denominator
        ax_rec.set_title(f"{ds}: recovery toward oracle (k=1 < 0 = labeled single-shot hurts)")
        ax_rec.set_xlabel("k"); ax_rec.set_ylabel("recovery frac (clipped [-3.2,1.4])")
        ax_rec.legend(fontsize=7, loc="lower right"); ax_rec.grid(alpha=0.3)

    fig.suptitle("E3 P300 frame dissociation: plain-cov < (spatial RA) < temporal/xDAWN recoverable headroom; "
                 "time-locked frames (xDAWN/temporal) need LABELS (k=1 recovery < 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_fig = REPO_ROOT / "results/figures/regbound_e3_xdawn.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=130)
    print(f"[done] figure -> {out_fig}")

    out_csv = DIAG / "e3_xdawn_compare.csv"
    if merged:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
            w.writeheader(); w.writerows(merged)
    print(f"[done] table  -> {out_csv}  ({len(merged)} rows)")

    # console headroom summary
    print("\n=== oracle headroom by frame (gain/(1-floor)) ===")
    for ds in DATASETS:
        print(f"  {ds}:")
        for frame in FRAMES:
            hs = [r["oracle_headroom"] for r in merged if r["dataset"] == ds and r["frame"] == frame]
            k1 = [r["recovery_frac"] for r in merged
                  if r["dataset"] == ds and r["frame"] == frame and r["k"] == "1"]
            if hs:
                print(f"    {frame:18s} headroom={hs[0]*100:6.1f}%   k1_recovery={k1[0] if k1 else 'n/a'}")


if __name__ == "__main__":
    main()
