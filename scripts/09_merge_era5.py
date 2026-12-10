"""Add ERA5-Land temperature and precipitation (exported by notebooks/ERA5_dekad_export.ipynb) to the 5 km dekad table.

Inputs (download from Drive folder GEE_ERA5 into outputs/era5/):
  era5_5km_dekad_2019_2025.csv   grid_id, date, end, n_days, temperature_bil/_nn, precipitation_bil/_nn
  era5_5km_month_2019_2025.csv   same columns, monthly windows (only used to check against the monthly table)
  era5_snow_5km_dekad_2019_2025.csv  optional (added 12-09): grid_id, date, end, n_days, snow_cover_bil/_nn (%),
                                 swe_bil/_nn (mm). If present, `snow_cover`, `swe` and `snow_fill` are added.

Per value the bilinear point value is used; where it is missing (point next to masked ERA5-Land cells), the
nearest-cell value is used and `climate_fill` = 1.

Checks: 252 dekads x 1096 cells, day counts per dekad, the 3 dekads of each month add up to the monthly window
(temperature as a day-weighted mean, precipitation as a sum), and the GEE monthly values are compared with the
temperature/precipitation of final_dataset_raw_5km_2019_2025.csv. They must agree, except for precipitation from
2022-09 to 2024-02: there the monthly table is about half of the GEE value. This is exactly the period of the
ECMWF known issue in the ERA5-Land *monthly averaged* product (all accumulated variables are wrong):
https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370
The GEE export is built from daily aggregates. Do not use the monthly table's precipitation for those 18 months.

Output: outputs/final_dataset_raw_5km_dekad_2019_2025_era5.csv
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/09_merge_era5.py [--era5-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load(path: Path, variables=("temperature", "precipitation")) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"])
    d["end"] = pd.to_datetime(d["end"])
    d["grid_id"] = d["grid_id"].astype(int)
    if d.duplicated(["grid_id", "date"]).any():
        raise ValueError(f"duplicate grid_id/date in {path.name}")
    for v in variables:
        bil, nn = d[f"{v}_bil"], d[f"{v}_nn"]
        d[v] = bil.fillna(nn)
        if d[v].isna().any():
            raise ValueError(f"{path.name}: {d[v].isna().sum()} {v} values missing even with nearest cell")
    d["fill"] = d[[f"{v}_bil" for v in variables]].isna().any(axis=1).astype(int)
    if "temperature" in variables:
        d = d.rename(columns={"fill": "climate_fill"})
    return d


def load_snow(path: Path, ndvi: pd.DataFrame) -> pd.DataFrame | None:
    """Optional ERA5-Land snow (Colab notebook, section 积雪变量): snow_cover (%), swe (mm)."""
    if not path.exists():
        print(f"no {path.name}: snow columns not added")
        return None
    s = load(path, ("snow_cover", "swe")).rename(columns={"fill": "snow_fill"})
    assert s.grid_id.nunique() == 1096 and s.date.nunique() == 252 and len(s) == 1096 * 252, s.shape
    assert set(s.date) == set(ndvi.date), "snow dekad dates differ from the NDVI table"
    assert (s.n_days == (s.end - s.date).dt.days).all(), "ERA5 snow days missing in some dekad"
    assert s.snow_cover.between(-1e-6, 100 + 1e-6).all() and (s.swe >= -1e-6).all(), "snow values out of range"
    print(f"ERA5 snow rows: {len(s):,}; nearest-cell fill in {s.snow_fill.mean():.2%} of rows")
    return s[["grid_id", "date", "snow_cover", "swe", "snow_fill"]]


def compare(name, a, b):
    e = (a - b).dropna()
    corr = pd.concat([a, b], axis=1).dropna().corr().iloc[0, 1]
    print(f"  {name:14s} n={len(e):6d} bias={e.mean():+.3f} MAE={e.abs().mean():.3f} "
          f"max|diff|={e.abs().max():.3f} corr={corr:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5-dir", type=Path, default=OUT / "era5")
    a = ap.parse_args()

    ndvi = pd.read_csv(OUT / "final_dataset_raw_5km_dekad_2019_2025.csv", parse_dates=["date"])
    monthly = pd.read_csv(OUT / "final_dataset_raw_5km_2019_2025.csv")
    monthly["date"] = pd.to_datetime(monthly["date"])
    dk = load(a.era5_dir / "era5_5km_dekad_2019_2025.csv")
    mo = load(a.era5_dir / "era5_5km_month_2019_2025.csv")

    # 1. completeness and dekad calendar
    assert dk.grid_id.nunique() == 1096 and dk.date.nunique() == 252 and len(dk) == 1096 * 252, dk.shape
    assert mo.grid_id.nunique() == 1096 and mo.date.nunique() == 84 and len(mo) == 1096 * 84, mo.shape
    assert set(dk.grid_id) == set(ndvi.grid_id)
    assert set(dk.date) == set(ndvi.date), "dekad dates differ from the NDVI table"
    assert (dk.n_days == (dk.end - dk.date).dt.days).all(), "ERA5 days missing in some dekad"
    assert (mo.n_days == (mo.end - mo.date).dt.days).all(), "ERA5 days missing in some month"
    print(f"ERA5 rows: dekad {len(dk):,}, month {len(mo):,}; nearest-cell fill used in "
          f"{dk.climate_fill.mean():.2%} of dekad rows ({dk.loc[dk.climate_fill == 1, 'grid_id'].nunique()} cells)")

    # 2. dekads add up to months (same source, so this must hold to rounding)
    dk["month"] = dk.date.dt.to_period("M").dt.to_timestamp()
    agg = dk.assign(tw=dk.temperature * dk.n_days).groupby(["grid_id", "month"]).agg(
        tw=("tw", "sum"), n=("n_days", "sum"), p=("precipitation", "sum"))
    agg["t"] = agg.tw / agg.n
    m = mo.set_index(["grid_id", "date"])
    agg.index = agg.index.set_names(["grid_id", "date"])
    m = m.join(agg[["t", "p"]])
    dt, dp = (m.t - m.temperature).abs().max(), (m.p - m.precipitation).abs().max()
    print(f"dekads -> month: max|dT|={dt:.2e} degC, max|dP|={dp:.2e} mm")
    assert dt < 1e-3 and dp < 1e-2, "dekad and monthly ERA5 windows do not agree"
    dk = dk.drop(columns="month")

    # 3. GEE monthly vs the existing monthly table (see the known issue in the module docstring)
    j = monthly.merge(mo[["grid_id", "date", "temperature", "precipitation"]], on=["grid_id", "date"],
                      suffixes=("_local", "_gee"))
    print("GEE monthly vs final_dataset_raw_5km_2019_2025.csv:")
    compare("temperature", j.temperature_gee, j.temperature_local)
    bad = j.date.between("2022-09-01", "2024-02-01")
    compare("precip, ok", j.precipitation_gee[~bad], j.precipitation_local[~bad])
    compare("precip, 22-09..24-02", j.precipitation_gee[bad], j.precipitation_local[bad])
    assert (j.temperature_gee - j.temperature_local).abs().mean() < 0.1, "temperature differs from the monthly table"
    assert (j.precipitation_gee - j.precipitation_local)[~bad].abs().mean() < 1,         "precipitation differs from the monthly table outside the known ERA5-Land issue period"

    # 4. merge
    out = ndvi.merge(dk[["grid_id", "date", "n_days", "temperature", "precipitation", "climate_fill"]],
                     on=["grid_id", "date"], how="left", validate="one_to_one")
    assert out[["temperature", "precipitation"]].notna().all().all()
    cols = ["grid_id", "date", "dekad", "n_days", "NDVI", "ndvi_coverage", "n_pixels", "n_valid_pixels",
            "temperature", "precipitation", "climate_fill"]
    snow = load_snow(a.era5_dir / "era5_snow_5km_dekad_2019_2025.csv", ndvi)
    if snow is not None:
        out = out.merge(snow, on=["grid_id", "date"], how="left", validate="one_to_one")
        assert out[["snow_cover", "swe"]].notna().all().all()
        cols += ["snow_cover", "swe", "snow_fill"]
    cols += ["latitude", "longitude", "elevation"]
    out = out[cols].sort_values(["grid_id", "date"])
    target = OUT / "final_dataset_raw_5km_dekad_2019_2025_era5.csv"
    out.to_csv(target, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    print(f"written {target.name}: {len(out):,} rows")
    print(out[["temperature", "precipitation"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
