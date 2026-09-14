"""Aggregate QA-filtered dekads into monthly NDVI and temporal coverage."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "qa_filtered"
OUTPUT = ROOT / "outputs" / "monthly_ndvi"
DESCRIPTIONS = ("NDVI_monthly", "n_valid", "coverage")


def aggregate(ndvi, inside):
    valid = np.isfinite(ndvi)
    count = valid.sum(axis=0)
    result = np.full((3, *inside.shape), np.nan, dtype=np.float32)
    # Equal weight per dekad; no day-length, UNC or NOBS weighting.
    np.divide(np.where(valid, ndvi, 0).sum(axis=0, dtype=np.float64), count,
              out=result[0], where=inside & (count > 0))
    result[1, inside] = count[inside]
    result[2, inside] = count[inside] / 3
    return result


def self_check():
    ndvi = np.array([[np.nan, .2, .2, .2, .5],
                     [np.nan, np.nan, .6, .4, .5],
                     [np.nan, np.nan, np.nan, .9, .5]], dtype=np.float32)[:, None, :]
    result = aggregate(ndvi, np.array([[True, True, True, True, False]]))
    np.testing.assert_allclose(result[0, 0], [np.nan, .2, .4, .5, np.nan], atol=1e-7)
    np.testing.assert_equal(result[1, 0], [0, 1, 2, 3, np.nan])
    np.testing.assert_allclose(result[2, 0], [0, 1/3, 2/3, 1, np.nan])
    print("Monthly self-check passed (0/1/2/3 valid dekads and outside mask)", flush=True)


def main():
    self_check()
    if "--self-check" in sys.argv:
        return
    expected = [INPUT / str(year) / f"NDVI_V3_Lombardia_{year}-{month:02d}-{day:02d}_qa.tif"
                for year in range(2019, 2026) for month in range(1, 13) for day in (1, 11, 21)]
    if set(expected) != set(INPUT.glob("*/*.tif")):
        raise ValueError("Expected exactly 252 QA dekads for 2019-2025")
    rows = []
    reference = None
    inside = None
    for offset in range(0, len(expected), 3):
        paths = expected[offset:offset + 3]
        arrays = []
        for path in paths:
            with rasterio.open(path) as src:
                if src.descriptions != ("filtered_NDVI", "valid_mask", "UNC", "NOBS"):
                    raise ValueError(f"Unexpected QA bands: {path}")
                grid = (src.crs, src.transform, src.shape)
                data = src.read([1, 2], masked=True).filled(np.nan)
                domain = np.isfinite(data[1])
                if reference is None:
                    reference, inside = grid, domain
                if grid != reference or not np.array_equal(domain, inside):
                    raise ValueError(f"Grid or boundary mask differs: {path}")
                if not np.isin(data[1, inside], [0, 1]).all():
                    raise ValueError(f"Unexpected valid_mask values: {path}")
                if not np.array_equal(np.isfinite(data[0]), data[1] == 1):
                    raise ValueError(f"NDVI and QA mask disagree: {path}")
                arrays.append(data[0])
                profile = src.profile.copy()
        result = aggregate(np.stack(arrays), inside)
        month = paths[0].name.removeprefix("NDVI_V3_Lombardia_")[:7]
        target = OUTPUT / month[:4] / f"NDVI_V3_Lombardia_{month}_monthly.tif"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.tif")
        profile.update(count=3, dtype="float32", nodata=float("nan"), compress="deflate", predictor=3)
        with rasterio.open(temporary, "w", **profile) as dst:
            dst.write(result)
            dst.descriptions = DESCRIPTIONS
            dst.update_tags(month=month, sources=",".join(p.name for p in paths),
                            aggregation="NaN-aware arithmetic mean; equal dekad weights",
                            expected_dekads="3", coverage_threshold="none; retain n_valid=1",
                            ancillary_policy="UNC/NOBS unchanged in source QA files")
            dst.update_tags(1, units="1", no_valid_dekads="NaN")
            dst.update_tags(2, units="valid dekads", values="0,1,2,3 inside; NaN outside")
            dst.update_tags(3, units="fraction", formula="n_valid / 3")
        with rasterio.open(temporary) as check:
            np.testing.assert_array_equal(check.read(), result)
            assert (check.crs, check.transform, check.shape) == reference
            assert check.descriptions == DESCRIPTIONS and np.isnan(check.nodata)
        temporary.replace(target)
        counts = result[1, inside]
        rows.append({"month": month, "total_pixels": int(inside.sum()),
                     **{f"pixels_n_valid_{n}": int((counts == n).sum()) for n in range(4)},
                     "mean_temporal_coverage": float(result[2, inside].mean()),
                     "filepath": str(target)})
        print(f"{len(rows)}/84 {month}: coverage {rows[-1]['mean_temporal_coverage']:.2%}", flush=True)
    with (OUTPUT / "monthly_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Processed and read-back verified: 84/84 months", flush=True)


if __name__ == "__main__":
    main()
