# Monthly NDVI

Run from `code` in PowerShell:

```powershell
$env:PROJ_DATA='E:/conda_envs/lombardy_ndvi/Lib/site-packages/rasterio/proj_data'
$env:PROJ_LIB=$env:PROJ_DATA
& E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/07_monthly_ndvi.py
```

Add `--self-check` for the synthetic check only. The full run reads 252 QA
rasters and writes 84 monthly rasters for 2019–2025, preserving the source grid:
`outputs/monthly_ndvi/YYYY/NDVI_V3_Lombardia_YYYY-MM_monthly.tif`.
Reruns replace these generated monthly outputs.

Each GeoTIFF has three float32 bands with NaN NoData:

1. `NDVI_monthly`: arithmetic mean of finite QA-filtered NDVI in the month's
   three dekads (1st, 11th, 21st). No day-length, UNC or NOBS weighting.
2. `n_valid`: number of valid dekads, from 0 to 3; this is not NOBS.
3. `coverage`: temporal coverage, `n_valid / 3`, not spatial coverage.

Inside Lombardia, zero valid dekads produce NDVI=NaN, n_valid=0 and coverage=0.
One valid dekad is retained as the monthly value. Outside Lombardia all three
bands are NaN. No coverage threshold is applied here; formal coverage screening
is deferred to the 5 km grid stage. UNC/NOBS remain unchanged in the QA files.

`monthly_metrics.csv` reports pixel counts for each n_valid value and average
temporal coverage over all Lombardia pixels per month. Each output is reopened
and checked against the computed arrays and source grid before completion.
