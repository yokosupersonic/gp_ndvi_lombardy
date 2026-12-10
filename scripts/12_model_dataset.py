"""Model-ready 5 km dekad table: coverage threshold, snow attribution, winter-background / causal gap filling.

Implements the recommendation of docs/COVERAGE_BIAS.md (details and reasoning in docs/MODEL_DATASET.md):

1. Observed = NDVI present and ndvi_coverage >= COV_T (0.5). Only observed values may be training / evaluation
   targets (`is_observed`). The raw `NDVI` column is kept unchanged.
2. Pixel diagnostics per cell and dekad, from the raw QFLAG band and the QA NOBS band:
     n_water_pixels     static: pixels with QFLAG bit 6 in >= WATER_FREQ of the Dec-Feb dekads 2019-2024.
                        These are the lakes (reflectance < 0 in winter, ~420 km2); excluded from the snow counts.
     n_snow_pixels      zero-based bit 1 (snow in the compositing window; rejected by the QA step), land only
     n_oor_pixels       zero-based bit 6 (TOC reflectance out of range -> DN=255; PUM V3 Table 6/7), land only.
                        Almost all of them also have bit 0 (no clear observation, prior only). Until 2024 about
                        6k pixels per Jan-Feb dekad (mostly lakes); in Jan-Feb 2025 about 53k, 63% of them in cells
                        >= 1500 m (6-11% before): where earlier years had a prior-based NDVI, 2025 has DN=255.
     n_snowlike_pixels  (bit 1 OR bit 6) on land;  snow_fraction = n_snowlike_pixels / land pixels.
     n_prior_pixels     QA-valid pixels with NOBS = 0 (NDVI from the BRDF prior only); prior_share = / valid pixels.
3. Each non-observed value gets a reason: `snow` when snow-like pixels are at least SNOW_SHARE of the invalid
   pixels, otherwise `other` (cloud / no observation, extreme-value warning, prior, missing QFLAG).
4. Model input `ndvi_input` (no NaN):
     observed            -> NDVI
     snow                -> winter background of the cell (Beck et al. 2006 idea: vegetation under snow is dormant):
                            median of observed Nov-Mar NDVI in the TRAIN years (2019-2023) only;
                            cells with < MIN_BG_OBS such values use the median background of their elevation band
     other               -> last ndvi_input value of the cell (carry forward; causal, no future information)
     other, no past value-> train-year climatology of that dekad-of-year, else the winter background
   Linear interpolation is deliberately NOT used: it would copy NDVI_{t+1} (a forecast target) into the input at t.
   `fill_method` records which rule was used, `dekads_since_obs` how long ago the last observed value was.
5. `cell_type` and `split` (train / val / test) are added; no cell is dropped here. cell_type, first match wins:
   water (>= half of the pixels are lake), edge (< 50 pixels), masked (Jun-Sep median coverage < 0.8), normal.
   edge / masked follow 11_coverage_bias.py; "water" is new.

Every ERA5 column already in the input table (including snow columns if 09 merged them) is passed through.

Inputs:  outputs/final_dataset_raw_5km_dekad_2019_2025_era5.csv, outputs/grid_lombardia_5km.gpkg,
         outputs/qa_filtered/YYYY/*_qa.tif (valid_mask), raw_10daily/YYYY/*_raw.tif (QFLAG)
Outputs: outputs/model_dataset/model_dataset_5km_dekad_2019_2025.csv  (1096 x 252 rows)
         outputs/model_dataset/cells.csv     per-cell type, winter background and its source
         outputs/model_dataset/summary.csv   counts per split / reason / fill method

Run from code/ in PowerShell:
  $env:PROJ_DATA='E:/conda_envs/lombardy_ndvi/Lib/site-packages/rasterio/proj_data'; $env:PROJ_LIB=$env:PROJ_DATA
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/12_model_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ndvi_common import BAND_DESCRIPTIONS  # noqa: E402

TABLE = ROOT / "outputs" / "final_dataset_raw_5km_dekad_2019_2025_era5.csv"
GRID = ROOT / "outputs" / "grid_lombardia_5km.gpkg"
QA_DIR = ROOT / "outputs" / "qa_filtered"
RAW_DIR = ROOT / "raw_10daily"
OUT = ROOT / "outputs" / "model_dataset"

COV_T = 0.5                     # coverage threshold (docs/COVERAGE_BIAS.md)
SNOW_SHARE = 0.5                # snow pixels / invalid pixels needed to call a gap "snow"
BG_MONTHS = (11, 12, 1, 2, 3)   # months used for the winter background
TRAIN_LAST = 2023               # train 2019-23, val 2024, test 2025
MIN_BG_OBS = 5
ELEV_BAND_M = 250
MIN_PIXELS, SUMMER_COV = 50, 0.8   # cell_type rules, as in 11_coverage_bias.py
N_CELLS, N_DEKADS = 1096, 252
EPS = 1e-6
SNOW_BIT = 2                    # zero-based bit 1: snow in the compositing window
OOR_BIT = 64                    # zero-based bit 6: TOC reflectance out of range (DN=255)
WATER_FREQ = 0.7                # pixel is "water" if bit 6 in >= 70% of Dec-Feb dekads 2019-2024 (lakes)
WATER_CELL = 0.5                # cell_type "water" if at least half of its pixels are water


def read_pair(d: str, ref):
    qa_p = QA_DIR / d[:4] / f"NDVI_V3_Lombardia_{d}_qa.tif"
    raw_p = RAW_DIR / d[:4] / f"NDVI_V3_Lombardia_{d}_raw.tif"
    with rasterio.open(qa_p) as q:
        assert (q.crs, q.transform, q.shape) == ref, qa_p
        assert q.descriptions[1] == "valid_mask" and q.descriptions[3] == "NOBS", qa_p
        valid = q.read(2, masked=True).filled(np.nan)
        nobs = q.read(4, masked=True).filled(np.nan)
    with rasterio.open(raw_p) as r:
        assert (r.crs, r.transform, r.shape) == ref, raw_p
        assert tuple(r.descriptions) == BAND_DESCRIPTIONS, raw_p
        qflag = r.read(4).astype("int64")
        present = r.read_masks(4) != 0
    inside = np.isfinite(valid)
    q_ok = inside & present & (qflag >= 0) & (qflag < 255)
    return inside, valid == 1, nobs, q_ok & ((qflag & SNOW_BIT) != 0), q_ok & ((qflag & OOR_BIT) != 0)


def pixel_counts(dates: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Per cell and dekad: Lombardia / valid pixels (to cross-check 08), snow, out-of-range and prior-only pixels.

    Lake pixels are bit 6 (reflectance < 0) in almost every winter dekad; they are found first and excluded from
    the snow counts, otherwise every winter gap of a lake-shore cell would look like snow.
    """
    grid = gpd.read_file(GRID)
    with rasterio.open(QA_DIR / dates[0][:4] / f"NDVI_V3_Lombardia_{dates[0]}_qa.tif") as src:
        ref = (src.crs, src.transform, src.shape)
    label = features.rasterize(zip(grid.to_crs(ref[0]).geometry, grid.grid_id), out_shape=ref[2],
                               transform=ref[1], fill=0, all_touched=False, dtype="int32")
    n_ids = int(grid.grid_id.max()) + 1

    winter = [d for d in dates if int(d[:4]) <= 2024 and int(d[5:7]) in (12, 1, 2)]
    freq = np.zeros(ref[2])
    for d in winter:
        freq += read_pair(d, ref)[4]
    water = freq / len(winter) >= WATER_FREQ

    parts = []
    for i, d in enumerate(dates, 1):
        inside, valid, nobs, snow, oor = read_pair(d, ref)
        assert not ((snow | oor) & valid).any(), f"snow / out-of-range pixel kept by QA: {d}"
        land = ~water
        lab = np.where(inside, label, 0).ravel()
        count = lambda m: np.bincount(lab[m.ravel()], minlength=n_ids)[1:]
        parts.append(pd.DataFrame({
            "grid_id": np.arange(1, n_ids),
            "date": d,
            "chk_pixels": np.bincount(lab, minlength=n_ids)[1:],
            "chk_valid": count(valid),
            "n_snow_pixels": count(snow & land),
            "n_oor_pixels": count(oor & land),
            "n_snowlike_pixels": count((snow | oor) & land),
            "n_prior_pixels": count(valid & (nobs == 0)),
        }))
        if i % 36 == 0:
            print(f"  pixel counts {i}/{len(dates)}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    # water is a subset of the Lombardia pixels (bit 6 is only counted inside)
    n_water = pd.Series(np.bincount(label[water], minlength=n_ids)[1:], index=np.arange(1, n_ids),
                        name="n_water_pixels")
    return out[out.chk_pixels > 0], n_water


def cell_types(d: pd.DataFrame) -> pd.Series:
    first = d.groupby("grid_id")[["n_pixels", "water_share"]].first()
    summer = d[d["date"].dt.month.between(6, 9) & (d["date"].dt.year <= 2024)]
    summer_cov = summer.groupby("grid_id")["ndvi_coverage"].median()
    kind = pd.Series("normal", index=first.index, name="cell_type")
    kind[summer_cov < SUMMER_COV] = "masked"
    kind[first["n_pixels"] < MIN_PIXELS] = "edge"
    kind[first["water_share"] >= WATER_CELL] = "water"     # mostly lake: not a vegetation cell
    return kind


def winter_background(d: pd.DataFrame) -> pd.DataFrame:
    train = d[(d["date"].dt.year <= TRAIN_LAST) & d["is_observed"] & d["date"].dt.month.isin(BG_MONTHS)]
    g = train.groupby("grid_id")["NDVI"]
    cells = pd.DataFrame({"bg_n_obs": g.size(), "bg_own": g.median()}).reindex(sorted(d.grid_id.unique()))
    cells["bg_n_obs"] = cells["bg_n_obs"].fillna(0).astype(int)
    elev = d.groupby("grid_id")["elevation"].first()
    cells["elev_band"] = (elev // ELEV_BAND_M * ELEV_BAND_M).astype(int)
    enough = cells["bg_n_obs"] >= MIN_BG_OBS
    band_med = cells[enough].groupby("elev_band")["bg_own"].median()
    # bands without any qualifying cell borrow from the nearest band that has one
    def band_value(b):
        if b in band_med.index:
            return band_med[b]
        return band_med.iloc[np.argmin(np.abs(band_med.index.to_numpy() - b))]
    cells["winter_background"] = np.where(enough, cells["bg_own"], cells["elev_band"].map(band_value))
    cells["bg_source"] = np.where(enough, "own", "elevation_band")
    assert cells["winter_background"].notna().all()
    return cells


def fill(d: pd.DataFrame, bg: pd.Series) -> pd.DataFrame:
    d["ndvi_input"] = np.where(d["is_observed"], d["NDVI"], np.nan)
    d["fill_method"] = np.where(d["is_observed"], "observed", "")
    snow = d["gap_reason"].eq("snow")
    d.loc[snow, "ndvi_input"] = d.loc[snow, "grid_id"].map(bg)
    d.loc[snow, "fill_method"] = "winter_background"

    # carry forward the last input value (observed or background) within each cell
    carried = d.groupby("grid_id")["ndvi_input"].ffill()
    other = d["gap_reason"].eq("other")
    cf = other & carried.notna()
    d.loc[cf, "ndvi_input"] = carried[cf]
    d.loc[cf, "fill_method"] = "carry_forward"

    # leading gaps with no past value: train-year climatology of the dekad-of-year, else background
    lead = other & d["ndvi_input"].isna()
    if lead.any():
        doy = (d["date"].dt.month - 1) * 3 + d["dekad"]
        tr = d[(d["date"].dt.year <= TRAIN_LAST) & d["is_observed"]]
        clim = tr.groupby(["grid_id", doy[tr.index]])["NDVI"].mean()
        key = pd.MultiIndex.from_arrays([d.loc[lead, "grid_id"], doy[lead]])
        val = pd.Series(clim.reindex(key).to_numpy(), index=d.index[lead])
        has = val.notna()
        d.loc[val.index[has], "ndvi_input"] = val[has]
        d.loc[val.index[has], "fill_method"] = "climatology"
        rest = val.index[~has]
        d.loc[rest, "ndvi_input"] = d.loc[rest, "grid_id"].map(bg)
        d.loc[rest, "fill_method"] = "winter_background"

    # dekads since the last observed value (0 when observed; counted from the series start if none yet)
    pos = d.groupby("grid_id").cumcount()
    last_obs = pos.where(d["is_observed"]).groupby(d["grid_id"]).ffill()
    d["dekads_since_obs"] = (pos - last_obs.fillna(-1)).astype(int)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TABLE)
    d["date"] = pd.to_datetime(d["date"], format="mixed")
    d = d.sort_values(["grid_id", "date"]).reset_index(drop=True)
    assert len(d) == N_CELLS * N_DEKADS and d.grid_id.nunique() == N_CELLS
    assert (d["NDVI"].isna() == (d["n_valid_pixels"] == 0)).all()
    dates = sorted(d["date"].dt.strftime("%Y-%m-%d").unique())
    assert len(dates) == N_DEKADS

    # 1. snow / water / prior-only pixels from QFLAG and NOBS, cross-checked against the pixel counts of 08
    s, n_water = pixel_counts(dates)
    s["date"] = pd.to_datetime(s["date"])
    d = d.merge(s, on=["grid_id", "date"], how="left", validate="one_to_one")
    assert d["chk_pixels"].notna().all()
    assert (d["chk_pixels"] == d["n_pixels"]).all() and (d["chk_valid"] == d["n_valid_pixels"]).all(), \
        "pixel counts differ from 08_dekad_5km.py"
    d = d.drop(columns=["chk_pixels", "chk_valid"])
    for c in ("n_snow_pixels", "n_oor_pixels", "n_snowlike_pixels", "n_prior_pixels"):
        d[c] = d[c].astype(int)
    d["n_water_pixels"] = d["grid_id"].map(n_water).astype(int)
    assert (d["n_water_pixels"] <= d["n_pixels"]).all()
    invalid = d["n_pixels"] - d["n_valid_pixels"]
    land = d["n_pixels"] - d["n_water_pixels"]
    assert (d["n_snowlike_pixels"] <= invalid).all() and (d["n_snowlike_pixels"] <= land).all()
    assert (d["n_snowlike_pixels"] >= d[["n_snow_pixels", "n_oor_pixels"]].max(axis=1)).all()
    assert (d["n_prior_pixels"] <= d["n_valid_pixels"]).all()
    d["water_share"] = d["n_water_pixels"] / d["n_pixels"]
    d["snow_fraction"] = np.where(land > 0, d["n_snowlike_pixels"] / land.clip(lower=1), 0.0)
    d["prior_share"] = np.where(d["n_valid_pixels"] > 0, d["n_prior_pixels"] / d["n_valid_pixels"].clip(lower=1),
                                np.nan)

    # 2. observed / gap reason
    d["is_observed"] = d["NDVI"].notna() & (d["ndvi_coverage"] >= COV_T - EPS)
    snow_gap = d["n_snowlike_pixels"] >= SNOW_SHARE * invalid
    d["gap_reason"] = np.select([d["is_observed"], snow_gap], ["observed", "snow"], "other")

    # 3. cell type, winter background, filling
    kind = cell_types(d)
    d["cell_type"] = d["grid_id"].map(kind)
    cells = winter_background(d)
    cells.insert(0, "cell_type", kind)
    d = fill(d, cells["winter_background"])
    year = d["date"].dt.year
    d["split"] = np.select([year <= TRAIN_LAST, year == TRAIN_LAST + 1], ["train", "val"], "test")

    # 4. checks
    assert d["ndvi_input"].notna().all(), "unfilled input values"
    assert d["ndvi_input"].between(-0.08 - EPS, 0.92 + EPS).all()
    obs = d["is_observed"]
    assert (d.loc[obs, "ndvi_input"] == d.loc[obs, "NDVI"]).all() and (d.loc[obs, "dekads_since_obs"] == 0).all()
    assert (d.loc[~obs, "dekads_since_obs"] > 0).all()
    assert set(d["fill_method"]) <= {"observed", "winter_background", "carry_forward", "climatology"}
    assert ((d["fill_method"] == "observed") == obs).all()

    # 5. write
    front = ["grid_id", "date", "dekad", "split", "cell_type", "NDVI", "ndvi_coverage", "n_pixels",
             "n_valid_pixels", "n_water_pixels", "water_share", "n_snow_pixels", "n_oor_pixels", "n_snowlike_pixels",
             "snow_fraction", "n_prior_pixels", "prior_share", "is_observed", "gap_reason", "ndvi_input",
             "fill_method", "dekads_since_obs"]
    cols = front + [c for c in d.columns if c not in front]
    d["is_observed"] = d["is_observed"].astype(int)
    target = OUT / "model_dataset_5km_dekad_2019_2025.csv"
    d[cols].to_csv(target, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    cells.to_csv(OUT / "cells.csv", float_format="%.6f")

    summary = (d.groupby(["split", "cell_type", "fill_method"]).size().unstack(fill_value=0))
    summary.to_csv(OUT / "summary.csv")
    print(f"written {target.name}: {len(d):,} rows")
    print("cell types:", kind.value_counts().to_dict())
    print("winter background source:", cells["bg_source"].value_counts().to_dict())
    print("\nshare of rows by fill method (all cells):")
    print(d.groupby("split")["fill_method"].value_counts(normalize=True).unstack().round(4).to_string())


if __name__ == "__main__":
    main()
