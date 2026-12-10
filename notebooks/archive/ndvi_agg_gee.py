"""
Parameterized NDVI aggregation in Google Earth Engine (Python API).

Idea: one CONFIG dict controls source / time window / reducer / spatial unit.
Output: long CSV  (cell_id, date, mean, count)  -> pivot to [cells x time] for the LSTM.

NOT TESTED against a live GEE account. On first run, check:
  - cells.size() and the area of one cell (coveringGrid scale argument)
  - band names / QA bands of each source in the GEE catalog
"""
import ee

ee.Initialize(project="YOUR_GCP_PROJECT")

# ------------------------------------------------------------------ 1. CONFIG
CFG = {
    "source": "S2",                          # S2 | MODIS | VIIRS  (see SOURCES)
    "roi": [9.10, 45.25, 9.30, 45.40],       # SMALL test area: lon_min, lat_min, lon_max, lat_max
    "start": "2023-01-01",
    "end": "2024-01-01",
    # temporal aggregation: {"unit": "day", "step": 10} | {"unit": "day", "step": 7} | {"unit": "month", "step": 1}
    "window": {"unit": "day", "step": 10},
    "reducer": "mean",                       # mean | max (MVC) | median
    # spatial aggregation:
    #   grid     -> square cells of size_m in crs
    #   polygons -> your own FeatureCollection asset (fields, admin units, ...)
    "spatial": {"kind": "grid", "crs": "EPSG:32632", "size_m": 1000},
    # "spatial": {"kind": "polygons", "asset": "users/xxx/my_polygons", "id_field": "ID"},
    "out": "ndvi_s2_10d_1km",
}

# ------------------------------------------------------------------ 2. SOURCE REGISTRY
# Each source = collection id + native scale (m) + prep(img) -> single band "ndvi", masked by QA.
def _prep_s2(img):
    scl = img.select("SCL")
    ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    ndvi = img.updateMask(ok).normalizedDifference(["B8", "B4"]).rename("ndvi")
    return ndvi.copyProperties(img, ["system:time_start"])


def _prep_modis(img):
    ndvi = img.select("NDVI").multiply(0.0001).updateMask(img.select("SummaryQA").lte(1))
    return ndvi.rename("ndvi").copyProperties(img, ["system:time_start"])


def _prep_viirs(img):
    # verify QA band name / values in the catalog before trusting this
    ndvi = img.select("NDVI").multiply(0.0001).updateMask(img.select("pixel_reliability").lte(1))
    return ndvi.rename("ndvi").copyProperties(img, ["system:time_start"])


SOURCES = {
    "S2":    {"id": "COPERNICUS/S2_SR_HARMONIZED", "scale": 10,  "prep": _prep_s2},
    "MODIS": {"id": "MODIS/061/MOD13Q1",           "scale": 250, "prep": _prep_modis},
    "VIIRS": {"id": "NOAA/VIIRS/001/VNP13A1",      "scale": 500, "prep": _prep_viirs},
    # S3/OLCI: add the same way (a CGLS NDVI 300 m asset you uploaded, or COPERNICUS/S3/OLCI bands Oa17/Oa08)
}

REDUCERS = {"mean": ee.Reducer.mean, "max": ee.Reducer.max, "median": ee.Reducer.median}


# ------------------------------------------------------------------ 3. TEMPORAL AGGREGATION
def window_starts(cfg):
    w, s, e = cfg["window"], ee.Date(cfg["start"]), ee.Date(cfg["end"])
    n = e.difference(s, w["unit"]).divide(w["step"]).floor()
    return ee.List.sequence(0, n.subtract(1)).map(
        lambda i: s.advance(ee.Number(i).multiply(w["step"]), w["unit"]))


def composites(col, cfg, proj):
    w, red = cfg["window"], REDUCERS[cfg["reducer"]]()
    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("ndvi").toFloat()

    def per_window(d):
        d = ee.Date(d)
        sub = col.filterDate(d, d.advance(w["step"], w["unit"]))
        comp = ee.Image(ee.Algorithms.If(sub.size().gt(0), sub.reduce(red).rename("ndvi"), empty))
        # reduce() drops the native projection -> restore it, otherwise sampling happens on a 1-degree default grid
        return comp.setDefaultProjection(proj).set("system:time_start", d.millis())

    return ee.ImageCollection.fromImages(window_starts(cfg).map(per_window))


# ------------------------------------------------------------------ 4. SPATIAL AGGREGATION
def make_cells(cfg):
    sp = cfg["spatial"]
    if sp["kind"] == "polygons":
        fc = ee.FeatureCollection(sp["asset"])
        return fc.map(lambda f: f.set("cell_id", f.get(sp["id_field"])))
    roi = ee.Geometry.Rectangle(cfg["roi"])
    grid = roi.coveringGrid(ee.Projection(sp["crs"]), sp["size_m"])
    return grid.map(lambda f: f.set("cell_id", f.get("system:index")))


def run(cfg):
    spec = SOURCES[cfg["source"]]
    roi = ee.Geometry.Rectangle(cfg["roi"])
    col = (ee.ImageCollection(spec["id"]).filterBounds(roi)
           .filterDate(cfg["start"], cfg["end"]).map(spec["prep"]))
    proj = col.first().projection()
    comps = composites(col, cfg, proj)
    cells = make_cells(cfg)
    rr = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)  # -> "mean", "count"

    def table_for(img):
        img = ee.Image(img)
        date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        return img.reduceRegions(cells, rr, scale=spec["scale"]).map(lambda f: f.set("date", date))

    flat = comps.map(table_for).flatten()   # n_cells x n_windows rows: keep the test area small
    task = ee.batch.Export.table.toDrive(
        collection=flat, description=cfg["out"], fileFormat="CSV",
        selectors=["cell_id", "date", "mean", "count"])
    task.start()
    return task


# ------------------------------------------------------------------ 5. AFTER THE CSV (plain Python, outside GEE)
def to_matrix(csv_path, min_count=1, fill=True):
    """CSV -> [cells x time] DataFrame; cells with < min_count valid pixels become NaN, then gap-filled."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    df.loc[df["count"] < min_count, "mean"] = float("nan")
    wide = df.pivot(index="cell_id", columns="date", values="mean").sort_index(axis=1)
    if fill:
        wide = wide.interpolate(axis=1, limit_direction="both")   # swap in Savitzky-Golay etc. here
    return wide


if __name__ == "__main__":
    print(run(CFG).status())
