"""Config-driven Earth Engine pipeline: grid x time-window NDVI (+ ERA5-Land climate, DEM) tables.

Reproduces the local 5 km monthly dataset (QA -> monthly mean -> 5 km cells -> ERA5-Land -> DEM) and lets you change
the temporal window (dekad / month / k dekads), the grid (any grid asset) and the NDVI source (see SOURCES).

  python gee/ndvi_gee_pipeline.py --config gee/config_5km_month.json --years 2019 --bbox 8.9 45.0 9.4 45.4 --dry-run
  python gee/ndvi_gee_pipeline.py --config gee/config_5km_month.json                 # all years, 3 export types

Exports go to your Google Drive as CSV (one file per year for ndvi/climate, one static file for DEM/coordinates).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

try:
    import ee
except ImportError:      # --dry-run still works without the earthengine-api package
    ee = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndvi_windows import (DN_MAX_VALID, NDVI_OFFSET, NDVI_SCALE, QFLAG_REJECT_MASK, band, build_windows,  # noqa: E402
                          stack_band_names)

# --------------------------------------------------------------------------------------------------------------------
# NDVI sources. Each builder returns, for ONE time window, an ee.Image with bands:
#   ndvi               window mean over valid observations (masked where there is none)
#   temporal_coverage  valid observations / expected observations (0 where none; unmasked)
#   spatial_coverage   1 where the pixel has at least one valid observation, else 0 (unmasked)
# and `reduce_kwargs` tells reduceRegions on which pixel grid to work. To add a source (S2, VIIRS, S3 OLCI ...):
# write a builder with the same output bands and register it here; nothing else in the pipeline changes.
# --------------------------------------------------------------------------------------------------------------------
SOURCES = {}


def source(name):
    def deco(fn):
        SOURCES[name] = fn
        return fn
    return deco


def _coverage_image(ndvi_col: ee.ImageCollection, expected: float, min_valid: int = 1) -> ee.Image:
    n = ndvi_col.count().unmask(0)                      # valid observations per pixel
    ndvi = ndvi_col.mean().rename("ndvi").updateMask(n.gte(min_valid))
    tcov = n.divide(expected).min(1).rename("temporal_coverage")
    scov = n.gte(min_valid).rename("spatial_coverage")
    return ndvi.addBands(tcov).addBands(scov)


def _clms_dekad(stack: ee.Image, d: date) -> ee.Image:
    """QA-filtered NDVI of one dekad; identical rule to scripts/05_qa_filter_ndvi.py."""
    dn, q = stack.select(band("NDVI", d)), stack.select(band("QFLAG", d))
    ok = (dn.gte(0).And(dn.lte(DN_MAX_VALID)).And(q.gte(0)).And(q.lt(255))
          .And(q.bitwiseAnd(QFLAG_REJECT_MASK).eq(0)))
    return dn.multiply(NDVI_SCALE).add(NDVI_OFFSET).updateMask(ok).rename("ndvi")


@source("clms_ndvi_v3_asset")
def clms_window(src: dict, window, ctx: dict):
    stacks = ctx.setdefault("clms_stacks", {})
    for y in {d.year for d in window.dekads}:
        if y not in stacks:          # rename by position: robust to however the upload named the bands
            stacks[y] = ee.Image(src["asset_pattern"].format(year=y)).rename(stack_band_names(y))
    col = ee.ImageCollection.fromImages([_clms_dekad(stacks[d.year], d) for d in window.dekads])
    img = _coverage_image(col, expected=len(window.dekads), min_valid=src.get("min_valid_dekads", 1))
    native = json.loads(Path(src["native_grid_json"]).read_text(encoding="utf-8"))
    return img, {"crs": native["crs"], "crsTransform": native["crs_transform"]}


@source("modis_mod13q1")
def modis_window(src: dict, window, ctx: dict):
    """EXAMPLE adapter (not validated): MOD13Q1 250 m, 16-day composites; keep good+marginal pixels (SummaryQA <= 1)."""
    col = (ee.ImageCollection(src.get("collection", "MODIS/061/MOD13Q1"))
           .filterDate(window.start.isoformat(), window.end.isoformat()))
    col = col.map(lambda im: im.select("NDVI").multiply(0.0001)
                  .updateMask(im.select("SummaryQA").lte(src.get("max_summary_qa", 1))).rename("ndvi"))
    expected = max(1.0, (window.end - window.start).days / 16.0)
    return _coverage_image(col, expected), {"scale": 250}


# --------------------------------------------------------------------------------------------------------------------
def grid_fc(cfg: dict, bbox=None) -> ee.FeatureCollection:
    fc = ee.FeatureCollection(cfg["grid_asset"])
    if bbox:
        fc = fc.filterBounds(ee.Geometry.Rectangle(bbox))
    return fc


def ndvi_table(cfg, windows, grid) -> ee.FeatureCollection:
    src = cfg["ndvi_source"]
    ctx, parts = {}, []
    for w in windows:
        img, kw = SOURCES[src["type"]](src, w, ctx)
        fc = img.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), **kw)     # mean weighted by pixel coverage
        fc = fc.select(["grid_id", "ndvi", "temporal_coverage", "spatial_coverage"],
                       ["grid_id", "ndvi_mean", "temporal_coverage", "spatial_coverage"], False)
        parts.append(fc.map(lambda f, lab=w.label.isoformat(): f.set("date", lab)))
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p)
    return out


def climate_table(cfg, windows, grid) -> ee.FeatureCollection:
    e = cfg["era5"]
    era = ee.ImageCollection(e["collection"])
    pts = grid.map(lambda f: ee.Feature(ee.Geometry.Point([f.get("longitude"), f.get("latitude")]),
                                        {"grid_id": f.get("grid_id")}))
    parts = []
    for w in windows:
        c = era.filterDate(w.start.isoformat(), w.end.isoformat())
        img = (c.select(e["temp_band"]).mean().subtract(273.15).rename("temperature")
               .addBands(c.select(e["precip_band"]).sum().multiply(1000).rename("precipitation")))  # m -> mm
        if e.get("sample", "centroid_bilinear") == "centroid_bilinear":     # local notebook: linear interp at centroid
            fc = img.resample("bilinear").reduceRegions(pts, ee.Reducer.first(), scale=e.get("scale", 1000))
        else:                                                               # "zonal_mean" over the cell polygon
            fc = img.reduceRegions(grid, ee.Reducer.mean(), scale=e.get("native_scale", 11132))
        fc = fc.select(["grid_id", "temperature", "precipitation"], None, False)
        parts.append(fc.map(lambda f, lab=w.label.isoformat(): f.set("date", lab)))
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p)
    return out


def static_table(cfg, grid) -> ee.FeatureCollection:
    d = cfg["dem"]
    dem = (ee.ImageCollection(d["id"]).select(d["band"]).mosaic() if d.get("type", "collection") == "collection"
           else ee.Image(d["id"]).select(d["band"]))
    fc = dem.rename("elevation").reduceRegions(grid, ee.Reducer.mean(), scale=d.get("scale", 30))
    return fc.select(["grid_id", "latitude", "longitude", "elevation"], None, False)


def export(fc, name, folder, selectors, dry):
    print(f"  export {name}  columns={selectors}")
    if not dry:
        ee.batch.Export.table.toDrive(collection=fc, description=name, folder=folder,
                                      fileNamePrefix=name, fileFormat="CSV", selectors=selectors).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--years", type=int, nargs="+", help="subset of years (testing)")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"), help="small test area (lon/lat)")
    ap.add_argument("--only", default="ndvi,climate,static", help="comma list of: ndvi,climate,static")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, build nothing on the server")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    only = set(a.only.split(","))

    w = cfg["window"]
    windows = build_windows(date.fromisoformat(cfg["start"]), date.fromisoformat(cfg["end"]), w["kind"], w.get("k"))
    if a.years:
        windows = [x for x in windows if x.label.year in a.years]
    years = sorted({x.label.year for x in windows})
    print(f"{len(windows)} windows ({w['kind']}) in {years}; grid={cfg['grid_asset']}; bbox={a.bbox}")
    if not windows:
        sys.exit("no complete windows in the requested period")

    if not a.dry_run:
        if ee is None:
            sys.exit("pip install earthengine-api  (then: earthengine authenticate)")
        ee.Initialize(project=cfg["gee_project"])
    grid = None if a.dry_run else grid_fc(cfg, a.bbox)
    tag = f"{cfg['name']}{'_test' if a.bbox else ''}"

    for y in years:
        wy = [x for x in windows if x.label.year == y]
        if "ndvi" in only:
            export(None if a.dry_run else ndvi_table(cfg, wy, grid), f"{tag}_ndvi_{y}", cfg["drive_folder"],
                   ["grid_id", "date", "ndvi_mean", "temporal_coverage", "spatial_coverage"], a.dry_run)
        if "climate" in only and cfg.get("era5"):
            export(None if a.dry_run else climate_table(cfg, wy, grid), f"{tag}_climate_{y}", cfg["drive_folder"],
                   ["grid_id", "date", "temperature", "precipitation"], a.dry_run)
    if "static" in only and cfg.get("dem"):
        export(None if a.dry_run else static_table(cfg, grid), f"{tag}_static", cfg["drive_folder"],
               ["grid_id", "latitude", "longitude", "elevation"], a.dry_run)
    print("dry run only, nothing submitted" if a.dry_run else "tasks submitted: follow them in the Code Editor Tasks tab")


if __name__ == "__main__":
    main()
