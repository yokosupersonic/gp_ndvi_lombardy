"""Aggregate the 252 QA-filtered dekads (2019-2025) to the 5 km grid -> one row per grid cell and dekad.

Same grid and zonal rule as outputs/final_dataset_raw_5km_2019_2025.csv (verified to reproduce its monthly
NDVI and ndvi_coverage to < 1e-6):
  - 5 km cells in EPSG:32632, origin = top-left of the Lombardia boundary, clipped to the boundary,
    grid_id numbered column by column (1..1103);
  - the cells are rasterized onto the native 300 m raster (EPSG:4326) with pixel-centre rule;
  - 7 small edge cells contain no pixel centre and are dropped (1096 cells remain).

Per grid cell and dekad:
  NDVI            mean of QA-filtered NDVI over the valid pixels; NaN if no valid pixel
  ndvi_coverage   valid pixels / all Lombardia pixels in the cell (spatial coverage, 0..1).
                  Mean of the 3 dekads of a month = the monthly table's ndvi_coverage (checked below).
  n_pixels, n_valid_pixels
Static columns (latitude, longitude, elevation) are copied from the monthly table.
No climate columns: ERA5 for 10-day windows is not available locally.

Run from code/ in PowerShell:
  $env:PROJ_DATA='E:/conda_envs/lombardy_ndvi/Lib/site-packages/rasterio/proj_data'; $env:PROJ_LIB=$env:PROJ_DATA
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/08_dekad_5km.py
"""
from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
QA_DIR = ROOT / "outputs" / "qa_filtered"
MONTHLY_TABLE = ROOT / "outputs" / "final_dataset_raw_5km_2019_2025.csv"
BOUNDARY = ROOT / "boundary" / "Lombardia_ISTAT_2026_UTM32N.gpkg"
OUT_TABLE = ROOT / "outputs" / "final_dataset_raw_5km_dekad_2019_2025.csv"
OUT_GRID = ROOT / "outputs" / "grid_lombardia_5km.gpkg"
CELL = 5000.0
YEARS = range(2019, 2026)


def make_grid() -> gpd.GeoDataFrame:
    boundary = gpd.read_file(BOUNDARY).to_crs(32632)
    geom = boundary.geometry.union_all() if hasattr(boundary.geometry, "union_all") else boundary.unary_union
    minx, miny, maxx, maxy = geom.bounds
    n_cols, n_rows = math.ceil((maxx - minx) / CELL), math.ceil((maxy - miny) / CELL)
    rows = []
    for col in range(n_cols):                      # column-major: same grid_id order as the monthly table
        for row in range(n_rows):
            left, top = minx + col * CELL, maxy - row * CELL
            clipped = box(left, top - CELL, left + CELL, top).intersection(geom)
            if not clipped.is_empty and clipped.area > 0:
                rows.append({"row_index": row, "col_index": col, "study_m2": clipped.area, "geometry": clipped})
    grid = gpd.GeoDataFrame(rows, crs=32632)
    grid.insert(0, "grid_id", np.arange(1, len(grid) + 1, dtype="int32"))
    return grid


def dekad_paths() -> list[tuple[str, Path]]:
    out = []
    for y in YEARS:
        for m in range(1, 13):
            for day in (1, 11, 21):
                d = f"{y}-{m:02d}-{day:02d}"
                out.append((d, QA_DIR / str(y) / f"NDVI_V3_Lombardia_{d}_qa.tif"))
    missing = [p.name for _, p in out if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} QA dekads missing, e.g. {missing[:3]}")
    return out


def main():
    grid = make_grid()
    monthly = pd.read_csv(MONTHLY_TABLE)
    monthly["date"] = pd.to_datetime(monthly["date"])
    static = monthly.groupby("grid_id")[["latitude", "longitude", "elevation"]].first()

    # 1. the grid must be the one behind the monthly table
    cent = gpd.GeoSeries(grid.geometry.centroid, crs=32632).to_crs(4326)
    g = pd.DataFrame({"lat": cent.y.values, "lon": cent.x.values}, index=grid.grid_id)
    j = static.join(g, how="left")
    assert len(grid) == 1103, len(grid)
    assert (j.latitude - j.lat).abs().max() < 1e-6 and (j.longitude - j.lon).abs().max() < 1e-6, \
        "regenerated grid does not match the monthly table"

    paths = dekad_paths()
    with rasterio.open(paths[0][1]) as src:
        ref = (src.crs, src.transform, src.shape)
    g_native = grid.to_crs(ref[0])
    label = features.rasterize(zip(g_native.geometry, g_native.grid_id), out_shape=ref[2], transform=ref[1],
                               fill=0, all_touched=False, dtype="int32")
    n_ids = int(grid.grid_id.max()) + 1

    inside_ref = None
    parts = []
    for i, (d, p) in enumerate(paths, 1):
        with rasterio.open(p) as src:
            if (src.crs, src.transform, src.shape) != ref:
                raise ValueError(f"grid mismatch: {p}")
            if src.descriptions[:2] != ("filtered_NDVI", "valid_mask"):
                raise ValueError(f"unexpected bands {src.descriptions}: {p}")
            data = src.read([1, 2], masked=True).filled(np.nan).astype("float64")
        ndvi, valid = data
        inside = np.isfinite(valid)                          # Lombardia pixels
        if inside_ref is None:
            inside_ref = inside
        if not np.array_equal(inside, inside_ref):
            raise ValueError(f"boundary mask differs: {p}")
        if not np.array_equal(np.isfinite(ndvi), valid == 1):
            raise ValueError(f"NDVI and valid_mask disagree: {p}")
        lab = np.where(inside, label, 0).ravel()
        ok = np.isfinite(ndvi).ravel()
        n_pix = np.bincount(lab, minlength=n_ids)
        n_val = np.bincount(lab[ok], minlength=n_ids)
        s = np.bincount(lab[ok], weights=ndvi.ravel()[ok], minlength=n_ids)
        ids = np.arange(1, n_ids)
        with np.errstate(invalid="ignore", divide="ignore"):
            parts.append(pd.DataFrame({
                "grid_id": ids, "date": d, "dekad": (int(d[-2:]) - 1) // 10 + 1,
                "NDVI": np.where(n_val[1:] > 0, s[1:] / n_val[1:], np.nan),
                "ndvi_coverage": n_val[1:] / n_pix[1:],
                "n_pixels": n_pix[1:], "n_valid_pixels": n_val[1:]}))
        if i % 36 == 0:
            print(f"{i}/252 dekads", flush=True)

    out = pd.concat(parts, ignore_index=True)
    out = out[out.n_pixels > 0]                              # drops the 7 empty edge cells
    out = out.join(static, on="grid_id")
    out = out.sort_values(["grid_id", "date"]).reset_index(drop=True)

    # 2. checks
    assert out.grid_id.nunique() == 1096 and len(out) == 1096 * 252
    assert set(out.grid_id) == set(static.index)
    assert not out.duplicated(["grid_id", "date"]).any()
    assert ((out.NDVI.isna()) == (out.n_valid_pixels == 0)).all()
    assert out.NDVI.dropna().between(-0.08, 0.92 + 1e-6).all()
    out["month"] = pd.to_datetime(out.date).dt.to_period("M").dt.to_timestamp()
    mcov = out.groupby(["grid_id", "month"]).ndvi_coverage.mean()
    cmp = monthly.set_index(["grid_id", "date"]).ndvi_coverage
    diff = (mcov - cmp.reindex(mcov.index.set_names(["grid_id", "date"]))).abs().max()
    assert diff < 1e-6, f"coverage does not add up to the monthly table: {diff}"
    # cells with no valid dekad in a month must be NaN in the monthly table too
    nan_m = out.groupby(["grid_id", "month"]).n_valid_pixels.sum().eq(0)
    nan_m.index = nan_m.index.set_names(["grid_id", "date"])
    assert (nan_m == monthly.set_index(["grid_id", "date"]).NDVI.isna().reindex(nan_m.index)).all()
    out = out.drop(columns="month")

    out.to_csv(OUT_TABLE, index=False, float_format="%.6f")
    grid.to_file(OUT_GRID, driver="GPKG")
    print(f"written {OUT_TABLE.name}: {len(out):,} rows, {out.grid_id.nunique()} cells x 252 dekads; "
          f"NDVI missing {out.NDVI.isna().mean():.2%}; monthly coverage check max|diff| {diff:.1e}")
    print(f"written {OUT_GRID.name}: {len(grid)} cells (7 have no pixel and are not in the table)")


if __name__ == "__main__":
    main()
