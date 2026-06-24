#!/usr/bin/env python3
"""E2: assemble the EA-vs-RA registration k-curve comparison across all paradigms.

EA = Euclidean Alignment (arithmetic-mean reference). RA = genuine log-Euclidean reference.
  * 4 original MI: EA from mcid_probe_ea/, RA from mcid_probe_lera/ (the buggy shared riemannian_mean
    is bypassed; lera = pyriemann mean_logeuclid). See docs/regbound_E2_EA_and_riemannian_bug.md.
  * Cho2017/PhysionetMI/SSVEP: EA from regbound_ea/<ds>/, RA from regbound/<ds>/ (battery default RA
    already log-euclid, genuine).

Prints a unified table and writes results/diagnostics/e2_ea_vs_ra.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path("results/diagnostics")

# (dataset, paradigm, ch, ea_summary, ra_summary, ea_fit, ra_fit)
MI4 = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "BNCI2015001"]
CH = {"BNCI2014001": 22, "BNCI2014002": 15, "BNCI2014004": 3, "BNCI2015001": 13,
      "Cho2017": 64, "PhysionetMI": 64, "Nakanishi2015": 8, "Kalunga2016": 8, "MAMEM3": 14}
PAR = {**{d: "MI" for d in MI4}, "Cho2017": "MI", "PhysionetMI": "MI",
       "Nakanishi2015": "SSVEP", "Kalunga2016": "SSVEP", "MAMEM3": "SSVEP"}
ORDER = MI4 + ["Cho2017", "PhysionetMI", "Nakanishi2015", "Kalunga2016", "MAMEM3"]


def read_rows(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p))) if p.exists() else []


def summ_sources(kind: str) -> list[dict]:
    """kind in {ea, ra}. Pool all kcurve-summary rows (each carries a 'dataset' column)."""
    rows: list[dict] = []
    if kind == "ea":
        rows += read_rows(ROOT / "mcid_probe_ea" / "registration_kcurve_summary.csv")
        for d in CH:
            rows += read_rows(ROOT / "regbound_ea" / d / "registration_kcurve_summary.csv")
    else:
        rows += read_rows(ROOT / "mcid_probe_lera" / "registration_kcurve_summary.csv")
        for d in CH:
            rows += read_rows(ROOT / "regbound" / d / "registration_kcurve_summary.csv")
    return rows


def fit_sources(kind: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if kind == "ea":
        paths = [ROOT / "mcid_probe_ea" / "regbound_kcurve_fit.csv"] + \
                [ROOT / "regbound_ea" / d / "regbound_kcurve_fit.csv" for d in CH]
    else:
        paths = [ROOT / "mcid_probe_lera" / "regbound_kcurve_fit.csv"] + \
                [ROOT / "regbound" / d / "regbound_kcurve_fit.csv" for d in CH]
    for p in paths:
        for r in read_rows(p):
            out[r["dataset"]] = r
    return out


def gain(rows: list[dict], ds: str, k: str) -> str:
    for r in rows:
        if r.get("dataset") == ds and str(r.get("k")) == k:
            return r.get("mean_gain", "")
    return ""


def main() -> None:
    ea_s, ra_s = summ_sources("ea"), summ_sources("ra")
    ea_f, ra_f = fit_sources("ea"), fit_sources("ra")
    hdr = ["dataset", "par", "ch",
           "EA_k1", "RA_k1", "EA_oracle", "RA_oracle",
           "EA_p", "RA_p", "EA_r2", "RA_r2", "EA_k1floor", "RA_k1floor"]
    print(" | ".join(f"{h:>11}" for h in hdr))
    out_rows = []
    for ds in ORDER:
        ef, rf = ea_f.get(ds, {}), ra_f.get(ds, {})
        row = {
            "dataset": ds, "par": PAR[ds], "ch": CH[ds],
            "EA_k1": gain(ea_s, ds, "1"), "RA_k1": gain(ra_s, ds, "1"),
            "EA_oracle": gain(ea_s, ds, "all"), "RA_oracle": gain(ra_s, ds, "all"),
            "EA_p": ef.get("rate_exponent_p", ""), "RA_p": rf.get("rate_exponent_p", ""),
            "EA_r2": ef.get("loglog_r2", ""), "RA_r2": rf.get("loglog_r2", ""),
            "EA_k1floor": ef.get("k1_floor", ""), "RA_k1floor": rf.get("k1_floor", ""),
        }
        out_rows.append(row)
        print(" | ".join(f"{str(row[h]):>11}" for h in hdr))
    out = ROOT / "e2_ea_vs_ra.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
