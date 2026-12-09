"""Prepare the local files that must be uploaded to Earth Engine (run in the lombardy_ndvi conda env).

1. One GeoTIFF per year with all raw DN bands of the 36 dekads (144 int16 bands) -> GEE image assets.
2. native_grid.json: CRS + affine transform of the 300 m grid (used so that GEE reduces on the native pixels).
3. grid GeoJSON (cells clipped to Lombardia, with grid_id/latitude/longitude) -> GEE table asset.

Examples (from the project root, i.e. the folder that contains raw_10daily/):
  python gee/01_prepare_gee_assets.py --grid-gpkg "path/to/grid_lombardia_5km_with_coords.gpkg" --grid-name grid_5km
  python gee/01_prepare_gee_assets.py --cell-size 1000 --grid-name grid_1km --skip-stacks
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndvi_windows import NODATA, VARS, dekad_starts, stack_band_names  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Origin of the existing 5 km grid (EPSG:32632): top-left corner of row 0 / col 0 (from grid_lombadia_5km.gpkg)
ORIGIN_X, ORIGIN_Y_TOP = 460624.4803, 5165370.65


def stack_year(year: int, raw_dir: Path, out_dir: Path) -> dict:
    dekads = dekad_starts(date(year, 1, 1), date(year + 1, 1, 1))
    paths = [raw_dir / str(year) / f"NDVI_V3_Lombardia_{d.isoformat()}_raw.tif" for d in dekads]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{year}: missing {len(missing)} dekads, e.g. {missing[:3]}")
    out_path = out_dir / f"ndvi_raw_{year}.tif"
    with rasterio.open(paths[0]) as first:
        profile = first.profile.copy()
        grid = (first.crs, first.transform, first.shape)
        meta = {"crs": first.crs.to_string(), "crs_transform": list(first.transform)[:6],
                "width": first.width, "height": first.height}
    names = stack_band_names(year)
    profile.update(count=len(names), dtype="int16", nodata=NODATA, compress="deflate", predictor=2,
                   tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    with rasterio.open(out_path, "w", **profile) as dst:
        i = 0
        for p in paths:
            with rasterio.open(p) as src:
                if (src.crs, src.transform, src.shape) != grid or src.count != 4:
                    raise ValueError(f"grid/band mismatch: {p}")
                data = src.read()                      # 4 x H x W int16: NDVI, UNC, NOBS, QFLAG
                if data.dtype != np.int16:
                    raise ValueError(f"expected int16 DN: {p}")
                for b in range(4):
                    i += 1
                    dst.write(data[b], i)
                    dst.set_band_description(i, names[i - 1])
    assert i == len(names) == 36 * len(VARS)
    print(f"{out_path.name}: {i} bands, {out_path.stat().st_size / 1e6:.1f} MB", flush=True)
    return meta


def make_grid_from_boundary(boundary_path: Path, cell: float):
    import geopandas as gpd
    from shapely.geometry import box

    boundary = gpd.read_file(boundary_path).to_crs(32632)
    geom = boundary.geometry.union_all() if hasattr(boundary.geometry, "union_all") else boundary.unary_union
    minx, miny, maxx, maxy = geom.bounds
    if ORIGIN_X > minx or ORIGIN_Y_TOP < maxy:
        raise ValueError("origin does not cover the boundary")
    n_cols = math.ceil((maxx - ORIGIN_X) / cell)
    n_rows = math.ceil((ORIGIN_Y_TOP - miny) / cell)
    rows = []
    for col in range(n_cols):                           # col-major order, same as grid_id of the 5 km grid
        for row in range(n_rows):
            left, top = ORIGIN_X + col * cell, ORIGIN_Y_TOP - row * cell
            clipped = box(left, top - cell, left + cell, top).intersection(geom)
            if not clipped.is_empty and clipped.area > 0:
                rows.append({"row_index": row, "col_index": col, "cell_m2": cell * cell,
                             "study_m2": clipped.area, "geometry": clipped})
    grid = gpd.GeoDataFrame(rows, crs=32632)
    grid.insert(0, "grid_id", np.arange(1, len(grid) + 1, dtype="int32"))
    return grid


def write_grid(grid, out_path: Path):
    import geopandas as gpd

    grid = grid.copy()
    if grid.crs is None or grid.crs.to_epsg() != 32632:
        grid = grid.to_crs(32632)
    c = gpd.GeoSeries(grid.geometry.centroid, crs=32632).to_crs(4326)
    grid["longitude"], grid["latitude"] = c.x.values, c.y.values
    keep = [x for x in ("grid_id", "row_index", "col_index", "cell_m2", "study_m2", "latitude", "longitude") if x in grid]
    out = grid[keep + ["geometry"]].to_crs(4326)
    out_path.unlink(missing_ok=True)
    out.to_file(out_path, driver="GeoJSON")
    print(f"{out_path.name}: {len(out)} cells, columns {keep}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "raw_10daily")
    ap.add_argument("--out", type=Path, default=ROOT / "gee_upload")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2019, 2026)))
    ap.add_argument("--skip-stacks", action="store_true")
    ap.add_argument("--grid-gpkg", type=Path, help="existing grid (e.g. grid_lombardia_5km_with_coords.gpkg)")
    ap.add_argument("--cell-size", type=float, help="regenerate a grid from the Lombardia boundary (metres)")
    ap.add_argument("--boundary", type=Path, default=ROOT / "boundary" / "Lombardia_ISTAT_2026_UTM32N.gpkg")
    ap.add_argument("--grid-name", default="grid")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    if not a.skip_stacks:
        meta = None
        for y in a.years:
            meta = stack_year(y, a.raw, a.out)
        (a.out / "native_grid.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("native_grid.json written:", meta)

    if a.grid_gpkg or a.cell_size:
        if a.grid_gpkg:
            import geopandas as gpd
            grid = gpd.read_file(a.grid_gpkg)
        else:
            grid = make_grid_from_boundary(a.boundary, a.cell_size)
            if a.cell_size == 5000:
                print(f"5 km grid regenerated: {len(grid)} cells (the existing grid has 1103 -> should match)")
        write_grid(grid, a.out / f"{a.grid_name}.geojson")


if __name__ == "__main__":
    main()
