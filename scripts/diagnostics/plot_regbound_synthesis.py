#!/usr/bin/env python3
"""Synthesis figures for the registration-bound paper.

Generates three publication-ready figure panels from the synthesis CSVs:

  Fig A  Oracle gain bar chart grouped by paradigm (S1 master table)
  Fig B  Cross-paradigm k-curve: recovery fraction vs k (unlabeled spatial alignment; battery=RA,
         4 original MI=EA via legacy mcid_probe, EA≈RA<0.7pp)
         + temporal P300 k-curve for comparison (sign-flip dissociation)
  Fig C  A/B Spearman(dist, acc) bar chart per dataset

Outputs: results/figures/regbound_synthesis.pdf  (3-panel)
         results/figures/regbound_synthesis_[A|B|C].pdf  (individual panels)

Run after regbound_synthesis.py has written synthesis_S1.csv and synthesis_AB.csv.
New datasets (MAMEM3, PhysionetMI, Cho2017) are included automatically once their
kcurve results appear in results/diagnostics/regbound/<dataset>/.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "results" / "figures"
RB_DIR = REPO_ROOT / "results" / "diagnostics" / "regbound"
MCID_DIR = REPO_ROOT / "results" / "diagnostics" / "mcid_probe"
TEMP_DIR = REPO_ROOT / "results" / "diagnostics" / "regbound_temporal"

PAR_COLORS = {"MI": "#2166ac", "SSVEP": "#1a9641", "P300": "#d7191c"}
PAR_MARKERS = {"MI": "o", "SSVEP": "s", "P300": "^"}

MI_DATASETS = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "BNCI2015001",
               "PhysionetMI", "Cho2017"]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return list(csv.DictReader(open(path)))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------ data loading
def load_s1():
    return read_csv(RB_DIR / "synthesis_S1.csv")


def load_ab():
    return read_csv(RB_DIR / "synthesis_AB.csv")


def load_meaningful_datasets(s1_rows) -> set[str]:
    """Return datasets where oracle gain is meaningful (oracle_gain > 0.015)."""
    return {r["dataset"] for r in s1_rows if fnum(r.get("oracle_gain", 0)) > 0.015}


def load_spatial_kcurves(meaningful: set[str] | None = None) -> dict[str, list[tuple[float, float]]]:
    """Returns {dataset: [(k, recovery_frac_nonswap), ...]} for reg-meaningful spatial kcurves."""
    curves: dict[str, list[tuple[float, float]]] = {}

    # MI datasets: pooled kcurve summary (uses recovery_frac_nonswap column)
    mi_rows = read_csv(MCID_DIR / "registration_kcurve_summary.csv")
    for r in mi_rows:
        ds = r.get("dataset", "")
        if meaningful and ds not in meaningful:
            continue
        k_val = r.get("k", "")
        if k_val == "all" or not k_val:
            continue
        rec = fnum(r.get("recovery_frac_nonswap", r.get("recovery_frac", "")))
        if np.isfinite(rec):
            curves.setdefault(ds, []).append((float(k_val), rec))

    # P300/SSVEP/new MI datasets: per-dataset kcurve summary
    for ds_dir in sorted(RB_DIR.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        if meaningful and ds not in meaningful:
            continue
        rows = read_csv(ds_dir / "registration_kcurve_summary.csv")
        for r in rows:
            k_val = r.get("k", "")
            if k_val == "all" or not k_val:
                continue
            rec = fnum(r.get("recovery_frac_nonswap", r.get("recovery_frac", "")))
            if np.isfinite(rec):
                curves.setdefault(ds, []).append((float(k_val), rec))

    # Sort each curve by k
    for ds in curves:
        curves[ds].sort(key=lambda x: x[0])
    return curves


def load_temporal_kcurves() -> dict[str, list[tuple[float, float]]]:
    """P300 temporal kcurves from regbound_temporal/<ds>/kcurve_summary.csv."""
    curves: dict[str, list[tuple[float, float]]] = {}
    if not TEMP_DIR.exists():
        return curves
    for ds_dir in sorted(TEMP_DIR.iterdir()):
        if not ds_dir.is_dir():
            continue
        rows = read_csv(ds_dir / "kcurve_summary.csv")
        ds = ds_dir.name
        for r in rows:
            k_val = r.get("k", "")
            if k_val == "all" or not k_val:
                continue
            rec = fnum(r.get("mean_recovery_frac", ""))
            if np.isfinite(rec):
                curves.setdefault(ds, []).append((float(k_val), rec))
    for ds in curves:
        curves[ds].sort(key=lambda x: x[0])
    return curves


# ------------------------------------------------------------------ Fig A: oracle gain
def fig_A(s1_rows, ax):
    """Bar chart: oracle gain (% headroom) grouped by paradigm, ordered within group."""
    par_order = ["MI", "SSVEP", "P300"]
    short_names = {
        "BNCI2014001": "B001", "BNCI2014002": "B002",
        "BNCI2014004": "B004", "BNCI2015001": "B501",
        "PhysionetMI": "PhysNet", "Cho2017": "Cho17",
        "Nakanishi2015": "Nak15", "Kalunga2016": "Kal16", "MAMEM3": "MAM3",
        "BNCI2014_009": "B009", "BNCI2015_003": "B503",
    }

    grouped: dict[str, list] = {p: [] for p in par_order}
    for r in s1_rows:
        par = r.get("paradigm", "")
        if par in grouped:
            val = fnum(r.get("oracle_gain_pct_headroom", ""))
            grouped[par].append((r["dataset"], val))

    xs, ys, colors, labels = [], [], [], []
    x = 0
    sep_positions = []
    for par in par_order:
        items = sorted(grouped[par], key=lambda v: -v[1])
        if items and x > 0:
            sep_positions.append(x - 0.5)
        for ds, val in items:
            xs.append(x)
            ys.append(val * 100 if np.isfinite(val) else 0)
            colors.append(PAR_COLORS[par])
            labels.append(short_names.get(ds, ds))
            x += 1

    bars = ax.bar(xs, ys, color=colors, width=0.6, edgecolor="white", linewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.axhline(0, color="k", linewidth=0.6)
    for xp in sep_positions:
        ax.axvline(xp, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_ylabel("Oracle alignment gain (% headroom)", fontsize=8)
    ax.set_title("(A) Spatial registration gain by paradigm (RA; 4 MI=EA≈RA)", fontsize=9, loc="left")
    handles = [mpatches.Patch(color=PAR_COLORS[p], label=p) for p in par_order if grouped[p]]
    ax.legend(handles=handles, fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------ Fig B: k-curve
def fig_B(spatial_curves, temporal_curves, s1_rows, ax):
    """k-curve: recovery fraction vs k, split by paradigm."""
    par_map = {r["dataset"]: r.get("paradigm", "") for r in s1_rows}
    # Add new MI datasets (may not be in synthesis yet if just completed)
    for ds in MI_DATASETS:
        if ds not in par_map:
            par_map[ds] = "MI"

    plotted = {}
    k_all = set()

    # Spatial curves: MI + SSVEP (solid lines), P300 spatial (dashed)
    for ds, pts in spatial_curves.items():
        if not pts:
            continue
        par = par_map.get(ds, "")
        if par not in PAR_COLORS:
            continue
        ks = np.array([p[0] for p in pts])
        rec = np.array([p[1] for p in pts])
        k_all.update(ks)
        ls = "--" if par == "P300" else "-"
        alpha = 0.55 if par == "P300" else 0.85
        lw = 1.2 if par == "MI" else 1.0
        label = None
        key = f"spatial_{par}"
        if key not in plotted:
            label = f"{par} spatial"
            plotted[key] = True
        ax.plot(ks, rec, color=PAR_COLORS[par], linestyle=ls, linewidth=lw,
                marker=PAR_MARKERS[par], markersize=3, alpha=alpha, label=label)

    # Temporal P300 curves: dotted red
    for ds, pts in temporal_curves.items():
        if not pts:
            continue
        ks = np.array([p[0] for p in pts])
        rec = np.array([p[1] for p in pts])
        k_all.update(ks)
        label = None
        if "temporal_P300" not in plotted:
            label = "P300 temporal (labeled)"
            plotted["temporal_P300"] = True
        ax.plot(ks, rec, color=PAR_COLORS["P300"], linestyle=":", linewidth=1.5,
                marker="^", markersize=3, alpha=0.9, label=label)

    ax.axhline(0, color="k", linewidth=0.6, linestyle="-")
    ax.axhline(1, color="k", linewidth=0.4, linestyle=":", alpha=0.4)
    ax.set_ylim(-3.0, 1.3)  # clip: k=1 temporal goes to ~-2.25; spatial outliers excluded by meaningful filter
    ax.set_xscale("log")
    ax.set_xlabel("k (unlabeled target trials / labeled for temporal)", fontsize=8)
    ax.set_ylabel("Recovery fraction of oracle gap", fontsize=8)
    ax.set_title("(B) k-curve: spatial vs temporal registration", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------ Fig C: A/B Spearman
def fig_C(ab_rows, ax):
    """Horizontal bar: Spearman(dist, acc) per dataset, colored by paradigm."""
    short_names = {
        "BNCI2014001": "B001", "BNCI2014002": "B002",
        "BNCI2014004": "B004", "BNCI2015001": "B501",
        "PhysionetMI": "PhysNet", "Cho2017": "Cho17",
        "Nakanishi2015": "Nak15", "Kalunga2016": "Kal16", "MAMEM3": "MAM3",
        "BNCI2014_009": "B009", "BNCI2015_003": "B503",
    }
    names, vals, colors = [], [], []
    for r in ab_rows:
        v = fnum(r.get("spearman_dist_acc", ""))
        if np.isfinite(v):
            names.append(short_names.get(r["dataset"], r["dataset"]))
            vals.append(v)
            colors.append(PAR_COLORS.get(r.get("paradigm", ""), "gray"))
    if not names:
        return
    ys = np.arange(len(names))
    ax.barh(ys, vals, color=colors, height=0.6, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="k", linewidth=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Spearman(covariate dist, accuracy)", fontsize=8)
    ax.set_title("(C) A/B: distance–accuracy correlation (Mode A signal)", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------ main
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    s1_rows = load_s1()
    ab_rows = load_ab()
    meaningful = load_meaningful_datasets(s1_rows)
    spatial_curves = load_spatial_kcurves(meaningful)
    temporal_curves = load_temporal_kcurves()

    if not s1_rows:
        print("[warn] synthesis_S1.csv not found — run regbound_synthesis.py first")

    # --- 3-panel figure ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.18, top=0.92, wspace=0.32)

    fig_A(s1_rows, axes[0])
    fig_B(spatial_curves, temporal_curves, s1_rows, axes[1])
    fig_C(ab_rows, axes[2])

    out_combined = FIG_DIR / "regbound_synthesis.pdf"
    fig.savefig(out_combined, dpi=150, bbox_inches="tight")
    fig.savefig(str(out_combined).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"[done] 3-panel figure → {out_combined}")

    # --- individual panels ---
    for tag, fn in [("A", fig_A), ("B", fig_B), ("C", fig_C)]:
        fig_i, ax_i = plt.subplots(figsize=(5.5, 4.5))
        fig_i.subplots_adjust(left=0.14, right=0.96, bottom=0.22, top=0.92)
        if tag == "A":
            fn(s1_rows, ax_i)
        elif tag == "B":
            fn(spatial_curves, temporal_curves, s1_rows, ax_i)
        else:
            fn(ab_rows, ax_i)
        out_i = FIG_DIR / f"regbound_synthesis_{tag}.pdf"
        fig_i.savefig(out_i, dpi=150, bbox_inches="tight")
        fig_i.savefig(str(out_i).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        print(f"[done] panel {tag} → {out_i}")
        plt.close(fig_i)

    plt.close(fig)
    print(f"\n[summary] {len(s1_rows)} datasets in S1; "
          f"{len(spatial_curves)} spatial kcurves; "
          f"{len(temporal_curves)} temporal kcurves")


if __name__ == "__main__":
    main()
