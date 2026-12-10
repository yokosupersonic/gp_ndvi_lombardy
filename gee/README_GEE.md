# NDVI Lombardia in Google Earth Engine (v0, untested on a live GEE account)

Goal: reproduce the local pipeline (QA -> monthly mean -> 5 km cells -> ERA5-Land -> DEM) in GEE, then change the
temporal window and the grid by editing a config, and keep room for other NDVI sources.

The CLMS NDVI 300 m V3 product is **not in the GEE catalog**, so the raw DN dekads you already downloaded
(`raw_10daily/`) are uploaded as image assets and the QA rules of `docs/QA_FILTERING.md` are re-applied inside GEE.
ERA5-Land and the DEM come from the GEE catalog.

| file | role |
|---|---|
| `ndvi_windows.py` | dekad calendar, window builder (`dekad` / `month` / `k_dekads`), QA constants (no GEE import) |
| `01_prepare_gee_assets.py` | local: yearly 144-band stacks, `native_grid.json`, grid GeoJSON |
| `ndvi_gee_pipeline.py` | GEE: config-driven aggregation and export (CSV to Drive) |
| `config_*.json` | `5km_month` = reproduction; `5km_dekad`, `1km_dekad` = new resolutions |
| `02_validate_against_local.py` | compares the GEE CSVs with `outputs/final_dataset_raw_5km_2019_2025.csv` |
| `test_windows.py` | offline checks (`python gee/test_windows.py`) |

## Steps

1. **Local assets** (lombardy_ndvi env, from the project root; `gee_upload/` is ~230 MB, add it to `.gitignore`):
   ```
   python gee/01_prepare_gee_assets.py --grid-gpkg "<path>/grid_lombardia_5km_with_coords.gpkg" --grid-name grid_5km
   python gee/01_prepare_gee_assets.py --cell-size 1000 --grid-name grid_1km --skip-stacks     # optional, other grids
   ```
   If you do not have the gpkg, use `--cell-size 5000` instead: it regenerates the grid from the Lombardia boundary and
   prints the cell count (the existing grid has 1103 cells; a different count means the grid is not identical).
2. **Upload to GEE** (Code Editor > Assets > NEW). Replace `YOUR-CLOUD-PROJECT` everywhere.
   - `ndvi_raw_2019.tif` ... `ndvi_raw_2025.tif` as *Image*, asset ids `ndvi_raw_2019` ...; no-data value `-32768`;
     pyramiding policy **sample** (QFLAG is a bit field, it must never be averaged).
   - `grid_5km.geojson` as *Table*, asset id `grid_5km` (fields `grid_id`, `latitude`, `longitude` are used).
3. Edit `config_5km_month.json`: `gee_project`, `grid_asset`, `ndvi_source.asset_pattern`. First time only:
   `pip install earthengine-api`, `earthengine authenticate`.
4. **Small test first** (a test area, as suggested by Prof. Stroppiana), then everything:
   ```
   python gee/ndvi_gee_pipeline.py --config gee/config_5km_month.json --years 2019 --bbox 8.9 45.0 9.4 45.4 --dry-run
   python gee/ndvi_gee_pipeline.py --config gee/config_5km_month.json --years 2019 --bbox 8.9 45.0 9.4 45.4
   python gee/ndvi_gee_pipeline.py --config gee/config_5km_month.json
   ```
   Tasks appear in the Code Editor *Tasks* tab; CSVs land in the Drive folder `gee_ndvi_lombardia`.
5. **Validate**: `python gee/02_validate_against_local.py --gee-dir <downloaded folder> --name lombardia_5km_month`
6. **Change resolution**: `window.kind` = `dekad` (finest, 252 steps), `month`, or `k_dekads` with `"k": 2`; `grid_asset` =
   any grid made by step 1. Use a new `name` so outputs do not overwrite each other.

## What to expect from the validation (not bit-identical, by design)

- NDVI: GEE `reduceRegions` weights each pixel by the fraction of it inside the cell; the notebook's `zonal_stats`
  counts pixels whose centre is inside. Differences concentrate in small edge cells. Look at MAE/corr and the
  missing-value counts, not at exact equality.
- Coverage: `temporal_coverage` here is area-weighted over the whole cell (as in `docs/GRID_5KM_HANDOFF.md`); the notebook's
  `ndvi_coverage` is the mean over valid pixels. `spatial_coverage` is new.
- ERA5-Land: the notebook interpolated the monthly means linearly at each cell centroid; here the monthly values are rebuilt
  from daily aggregates (mean of daily means, sum of daily precipitation) and resampled bilinearly at the same centroid.
- DEM: the source of `dem_mean` is not documented in the code; default is Copernicus GLO-30. If elevation differs a lot,
  try `{"type": "image", "id": "USGS/SRTMGL1_003", "band": "elevation"}` in `dem`.

## Not verified yet (please check on the first run)

- ERA5-Land band names (`temperature_2m`, `total_precipitation_sum`) and DEM band names against the catalog pages.
- Whether the upload keeps the 144 bands in order (the pipeline renames them by position) and honours the no-data value.
- That `reduceRegions` weights partially covered pixels by area (my reading of the docs; the validation will show it).
- Export size/time for `dekad` windows and 1 km grids (about 1.1k x 36 rows per year at 5 km; ~25k x 36 at 1 km).

## Adding a source (S2, VIIRS, S3 OLCI L1, ...)

Write a builder in `ndvi_gee_pipeline.py` like `modis_window`: it receives the source config and one `Window`
(`start`, `end` exclusive, `dekads`) and returns an image with bands `ndvi`, `temporal_coverage`, `spatial_coverage`
plus the `reduceRegions` arguments (`scale` or `crs`/`crsTransform`); register it with `@source("name")` and set
`ndvi_source.type` in the config. `modis_window` is an unvalidated example.
