"""Missing share of the 5 km NDVI tables under different spatial-coverage thresholds (no data is changed).

A grid-period counts as missing when NDVI is NaN or ndvi_coverage < t. t = 0 keeps every value with at least one
valid pixel (the current tables). ndvi_coverage = valid QA pixels / all Lombardia pixels of the cell (see 08).

Main table: outputs/final_dataset_raw_5km_dekad_2019_2025_era5.csv (1096 cells x 252 dekads, T1 data).
Secondary: outputs/final_dataset_raw_5km_2019_2025.csv (monthly, ndvi_coverage = mean of the 3 dekads).
Output: outputs/coverage_thresholds/*.csv, summarised in docs/COVERAGE_THRESHOLDS.md.

Run from code/ in PowerShell:
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/10_coverage_thresholds.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEKAD = ROOT / "outputs" / "final_dataset_raw_5km_dekad_2019_2025_era5.csv"
MONTH = ROOT / "outputs" / "final_dataset_raw_5km_2019_2025.csv"
OUT = ROOT / "outputs" / "coverage_thresholds"
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
EPS = 1e-6          # ndvi_coverage is stored with 6 decimals
N_CELLS, N_DEKADS, N_MONTHS = 1096, 252, 84


def missing(d: pd.DataFrame, t: float) -> pd.Series:
    return d["NDVI"].isna() | (d["ndvi_coverage"] < t - EPS)


def longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def load(path: Path, n_periods: int) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"], format="mixed")
    d = d.sort_values(["grid_id", "date"]).reset_index(drop=True)
    assert d["grid_id"].nunique() == N_CELLS and d["date"].nunique() == n_periods, path.name
    assert len(d) == N_CELLS * n_periods and not d.duplicated(["grid_id", "date"]).any(), path.name
    assert (d["NDVI"].isna() == (d["ndvi_coverage"] == 0)).all(), f"{path.name}: NaN NDVI must match coverage 0"
    return d


def summary(d: pd.DataFrame, n_periods: int) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        m = missing(d, t)
        per_period = m.groupby(d["date"]).mean()
        per_cell = m.groupby(d["grid_id"]).mean()
        runs = m.groupby(d["grid_id"]).agg(lambda s: longest_run(s.to_numpy()))
        rows.append({
            "threshold": t,
            "missing_share": m.mean(),
            "missing_values": int(m.sum()),
            "empty_periods": int((per_period == 1).sum()),
            "periods_over_50pct_missing": int((per_period > 0.5).sum()),
            "max_period_missing_share": per_period.max(),
            "cells_without_gap": int((per_cell == 0).sum()),
            "cells_over_10pct_missing": int((per_cell > 0.10).sum()),
            "cells_over_25pct_missing": int((per_cell > 0.25).sum()),
            "longest_gap_median": float(runs.median()),
            "longest_gap_p95": float(runs.quantile(0.95)),
            "longest_gap_max": int(runs.max()),
            "cells_gap_ge_3": int((runs >= 3).sum()),
            "cells_gap_ge_9": int((runs >= 9).sum()),
        })
    out = pd.DataFrame(rows)
    assert (out["missing_share"].diff().dropna() >= 0).all()   # stricter threshold never removes a gap
    return out


def breakdown(d: pd.DataFrame, key: pd.Series, name: str) -> pd.DataFrame:
    table = pd.DataFrame({f"t{t:.1f}": missing(d, t).groupby(key).mean() for t in THRESHOLDS})
    table.insert(0, "n_values", key.value_counts().reindex(table.index))
    table.index.name = name
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(DEKAD, N_DEKADS)

    pixels = d.groupby("grid_id")["n_pixels"].transform("first")
    size_band = pd.cut(pixels, [0, 50, 150, 300, np.inf], right=False,
                       labels=["<50 px (edge)", "50-149 px", "150-299 px", ">=300 px (full)"])
    elev_band = pd.cut(d["elevation"], [-np.inf, 500, 1000, 1500, 2000, np.inf], right=False,
                       labels=["<500 m", "500-999 m", "1000-1499 m", "1500-1999 m", ">=2000 m"])
    year = d["date"].dt.year
    split = pd.Series(np.select([year <= 2023, year == 2024], ["train 2019-23", "val 2024"], "test 2025"),
                      index=d.index)

    tables = {
        "dekad_summary": summary(d, N_DEKADS),
        "dekad_by_month": breakdown(d, d["date"].dt.month, "month"),
        "dekad_by_year": breakdown(d, year, "year"),
        "dekad_by_split": breakdown(d, split, "split"),
        "dekad_by_elevation": breakdown(d, elev_band, "elevation"),
        "dekad_by_cell_size": breakdown(d, size_band, "cell_pixels"),
    }
    m = load(MONTH, N_MONTHS)
    tables["month_summary"] = summary(m, N_MONTHS)
    tables["month_by_month"] = breakdown(m, m["date"].dt.month, "month")

    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", float_format="%.6f", index=not name.endswith("summary"))
    s = tables["dekad_summary"]
    print(s[["threshold", "missing_share", "empty_periods", "cells_over_10pct_missing", "longest_gap_max"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {len(tables)} tables to {OUT}")


if __name__ == "__main__":
    main()
