# Lombardia NDVI V3 QA filtering

Run in PowerShell from the project parent (`code`):

```powershell
$env:PROJ_DATA='E:/conda_envs/lombardy_ndvi/Lib/site-packages/rasterio/proj_data'
$env:PROJ_LIB=$env:PROJ_DATA
& E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/05_qa_filter_ndvi.py
```

The process-local PROJ variables prevent an installed PostgreSQL/PostGIS database
from overriding rasterio's matching projection database. Add `--self-check` to run
only the synthetic bit-pattern and special-value checks.

## Rules and output

Reads all four raw DN bands for all 252 dekads (2019–2025). Each output is
`outputs/qa_filtered/YYYY/NDVI_V3_Lombardia_YYYY-MM-DD_qa.tif`.
Original CRS, transform, dimensions and pixel alignment are preserved.
All four output bands are float32 with NaN NoData:

1. `filtered_NDVI`: DN in [0,250], a present QFLAG, and no zero-based bits
   1, 3, 5, 7 set (`QFLAG & 170 == 0`); physical value `DN * 0.004 - 0.08`.
   All other values, including 251–255 and source NoData, become NaN.
2. `valid_mask`: 1 for retained NDVI, 0 for rejected pixels inside Lombardia,
   NaN outside Lombardia.
3. `UNC`: `DN * 0.001`. Official encoded range 0–1000 is decoded; negative
   special states and source NoData become NaN. No uncertainty QA threshold.
4. `NOBS`: observation count, including zero. Official encoded range 0–32
   is preserved; special states (including 255) and source NoData become NaN.
   No minimum-observations QA threshold.

UNC and NOBS remain available even where NDVI fails QFLAG checks, provided
their own encoded values are valid. Their availability never changes the NDVI mask.
This implements the requested QAR screening (I1.10, 2026-02-27, page 63).
The PUM section 5.1 also discusses optional stricter screening of NOBS=0 or
uncertainty for large-uncertainty applications; that extra screening is deliberately
not applied here, as requested.
The boundary mask uses the existing Lombardia geometry, transformed onto the
source grid with `all_touched=False`, matching the download's clipping convention.
Every written raster is reopened and all four arrays, grid, band names and NoData
are verified before completion. A rerun replaces these generated QA outputs.

## Statistics

`outputs/qa_filtered/qa_metrics.csv` contains one row per dekad:

- `total_lombardia_pixels`: fixed boundary-mask count, including pixels missing
  from the source; this is the denominator of `valid_fraction`.
- `valid_ndvi_pixels`: DN-valid count **before** QFLAG filtering.
- `invalid_ndvi_pixels`: boundary pixels failing the DN check.
- `*_flag_pixels`: QFLAG occurrences across Lombardia, excluding missing QFLAG.
- `*_excluded_pixels`: occurrences among DN-valid pixels. Reasons overlap;
  **do not add these columns**. Extreme warning combines bits 3 and 5 by OR.
- `missing_qflag_excluded_pixels`: DN-valid pixels without usable QFLAG.
- `qa_excluded_pixels_union`: unique DN-valid pixels rejected by QA.
- `final_valid_pixels`: count after all filtering.
- `valid_fraction`: final valid count divided by total Lombardia pixels.

Thus `valid_ndvi_pixels = qa_excluded_pixels_union + final_valid_pixels`.
The companion `qa_summary.txt` reports coverage and the lowest/highest fractions.

## Official references

- [CDSE NDVI 300m 10-daily V3 band encoding](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms/bio-geophysical-parameters/vegetation/vegetation-indices/ndvi_global_300m_10daily_v3.html)
- [Product user manual V3](https://land.copernicus.eu/en/technical-library/product-user-manual-normalised-difference-vegetation-index-300m-version-3): Tables 5–7, pages 23–25, specify scales, special states and zero-based QFLAG bits.
- [Quality assessment report V3](https://land.copernicus.eu/en/technical-library/validation-report-normalised-difference-vegetation-index-300m-version-3)
