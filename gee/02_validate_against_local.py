"""Compare the Earth Engine exports with the local 5 km monthly dataset (pandas only).

  python gee/02_validate_against_local.py --gee-dir "C:/Users/you/Downloads/gee_ndvi_lombardia" --name lombardia_5km_month

Exact equality is NOT expected: GEE weights partially covered pixels by their area, rasterstats (local) uses pixel
centres; ERA5-Land is bilinear-interpolated differently; the DEM may be another product. Judge by the summary below.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def stats(name, local, gee, tol):
    d = (gee - local).dropna()
    both = pd.concat([local, gee], axis=1).dropna()
    corr = both.corr().iloc[0, 1] if len(both) > 2 else np.nan
    print(f"{name:14s} n={len(d):6d}  MAE={d.abs().mean():.4g}  RMSE={np.sqrt((d ** 2).mean()):.4g}  "
          f"max|diff|={d.abs().max():.4g}  corr={corr:.5f}  share>|{tol}|={(d.abs() > tol).mean():.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gee-dir", type=Path, required=True, help="folder with the CSVs downloaded from Drive")
    ap.add_argument("--name", default="lombardia_5km_month")
    ap.add_argument("--local", type=Path, default=ROOT / "outputs" / "final_dataset_raw_5km_2019_2025.csv")
    a = ap.parse_args()

    local = pd.read_csv(a.local, parse_dates=["date"])
    read = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(a.gee_dir.glob(pat))], ignore_index=True)
    nd, cl = read(f"{a.name}_ndvi_*.csv"), read(f"{a.name}_climate_*.csv")
    st = pd.read_csv(a.gee_dir / f"{a.name}_static.csv")
    for t in (nd, cl):
        t["date"] = pd.to_datetime(t["date"])
    g = nd.merge(cl, on=["grid_id", "date"], how="outer").merge(st, on="grid_id", how="left", suffixes=("", "_st"))
    m = local.merge(g, on=["grid_id", "date"], how="left", suffixes=("_local", "_gee"))
    print(f"local rows {len(local)}; GEE rows with NDVI {m['ndvi_mean'].notna().sum()}; "
          f"cells local={local.grid_id.nunique()} gee={g.grid_id.nunique()}")

    both_nan = (m.NDVI.isna() & m.ndvi_mean.isna()).sum()
    only_local = (m.NDVI.notna() & m.ndvi_mean.isna()).sum()
    only_gee = (m.NDVI.isna() & m.ndvi_mean.notna()).sum()
    print(f"missing NDVI: both={both_nan}  only local has value={only_local}  only GEE has value={only_gee}")
    stats("NDVI", m.NDVI, m.ndvi_mean, 0.01)
    stats("temp (degC)", m.temperature_local, m.temperature_gee, 0.5)
    stats("precip (mm)", m.precipitation_local, m.precipitation_gee, 5)
    stats("elevation (m)", m.elevation_local, m.elevation_gee, 20)
    stats("coverage", m.ndvi_coverage, m.temporal_coverage, 0.05)

    worst = (m.ndvi_mean - m.NDVI).abs().groupby(m.grid_id).mean().sort_values(ascending=False).head(10)
    print("\ncells with the largest mean |NDVI diff| (usually small edge cells):")
    print(worst.round(4).to_string())


if __name__ == "__main__":
    main()
