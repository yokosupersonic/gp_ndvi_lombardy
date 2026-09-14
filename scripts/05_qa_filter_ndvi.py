"""QA-filter the 252 raw dekads; run with the lombardy_ndvi Python environment."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ndvi_common import BAND_DESCRIPTIONS, iter_dekads, load_lombardia_geometry, parse_date

OUTPUT = ROOT / "outputs" / "qa_filtered"
DESCRIPTIONS = ("filtered_NDVI", "valid_mask", "UNC", "NOBS")


def filter_bands(data, present, inside):
    dn, unc, nobs, qflag = data
    numeric = inside & present[0] & (dn >= 0) & (dn <= 250)
    q_present = inside & present[3] & (qflag >= 0) & (qflag < 255)
    snow = q_present & ((qflag & 2) != 0)
    extreme = q_present & ((qflag & 40) != 0)
    prior = q_present & ((qflag & 128) != 0)
    valid = numeric & q_present & ~(snow | extreme | prior)
    result = np.full(data.shape, np.nan, dtype=np.float32)
    result[0, valid] = dn[valid].astype(np.float32) * 0.004 - 0.08
    result[1, inside] = valid[inside].astype(np.float32)
    # Decode ancillary data independently: neither layer filters NDVI.
    unc_ok = inside & present[1] & (unc >= 0) & (unc <= 1000)
    nobs_ok = inside & present[2] & (nobs >= 0) & (nobs <= 32)
    result[2, unc_ok] = unc[unc_ok].astype(np.float32) * 0.001
    result[3, nobs_ok] = nobs[nobs_ok]
    count = lambda mask: int(np.count_nonzero(mask))
    stats = {
        "total_lombardia_pixels": count(inside),
        "valid_ndvi_pixels": count(numeric),
        "invalid_ndvi_pixels": count(inside & ~numeric),
        "snow_flag_pixels": count(snow),
        "extreme_warning_flag_pixels": count(extreme),
        "interpolated_prior_flag_pixels": count(prior),
        "snow_excluded_pixels": count(numeric & snow),
        "extreme_warning_excluded_pixels": count(numeric & extreme),
        "interpolated_prior_excluded_pixels": count(numeric & prior),
        "missing_qflag_excluded_pixels": count(numeric & ~q_present),
        "qa_excluded_pixels_union": count(numeric & ~valid),
        "final_valid_pixels": count(valid),
        "valid_fraction": count(valid) / count(inside),
    }
    return result, stats


def self_check():
    # All 256 bit patterns, DN endpoints/special codes, missing QA, and zero NOBS.
    q = np.arange(256, dtype=np.int16)
    data = np.stack([np.full(256, 125), np.full(256, 1000), np.zeros(256), q]).astype(np.int16)[:, None, :]
    inside = np.ones((1, 256), dtype=bool)
    present = np.ones_like(data, dtype=bool)
    out, stats = filter_bands(data, present, inside)
    expected = np.array([not any(int(v) & (1 << b) for b in (1, 3, 5, 7)) for v in q])
    np.testing.assert_array_equal(out[1, 0], expected)
    assert stats["final_valid_pixels"] == 16
    assert np.all(out[2] == 1) and np.all(out[3] == 0)
    data[0, 0, :8] = [0, 250, 251, 252, 253, 254, 255, -32768]
    data[3] = 0
    data[1, 0, :3] = [-1, -2, -32768]
    present[3, 0, 8] = False
    inside[0, 9] = False
    out, _ = filter_bands(data, present, inside)
    np.testing.assert_allclose(out[0, 0, :2], [-0.08, 0.92], atol=1e-7)
    assert np.isnan(out[0, 0, 2:10]).all()
    assert np.isnan(out[2, 0, :3]).all()
    assert np.isnan(out[:, 0, 9]).all()
    print("QA self-check passed", flush=True)


def main():
    self_check()
    if "--self-check" in sys.argv:
        return
    periods = iter_dekads(parse_date("2019-01-01"), parse_date("2025-12-31"))
    paths = [ROOT / "raw_10daily" / str(p.year) / p.filename for p in periods]
    if set(paths) != set((ROOT / "raw_10daily").glob("*/*.tif")):
        raise ValueError("Expected exactly the 252 dekads for 2019-2025")
    _, geometry, boundary = load_lombardia_geometry(ROOT)
    with rasterio.open(paths[0]) as src:
        reference = (src.crs, src.transform, src.shape)
        inside = geometry_mask(
            [transform_geom("EPSG:4326", src.crs, mapping(geometry))],
            out_shape=src.shape, transform=src.transform, invert=True, all_touched=False,
        )
    if not inside.any():
        raise ValueError("Empty Lombardia mask")
    rows = []
    for index, (period, path) in enumerate(zip(periods, paths), 1):
        with rasterio.open(path) as src:
            if src.count != 4 or src.descriptions != BAND_DESCRIPTIONS:
                raise ValueError(f"Unexpected bands: {path}")
            if (src.crs, src.transform, src.shape) != reference:
                raise ValueError(f"Grid differs: {path}")
            if src.scales != (1.0,) * 4 or src.offsets != (0.0,) * 4:
                raise ValueError(f"Expected unscaled raw DN: {path}")
            data = src.read()
            if not np.issubdtype(data.dtype, np.integer):
                raise ValueError(f"Expected integer DN: {path}")
            result, stats = filter_bands(data, src.read_masks() != 0, inside)
            profile = src.profile.copy()
        folder = OUTPUT / str(period.year)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / path.name.replace("_raw.tif", "_qa.tif")
        temporary = target.with_suffix(".tmp.tif")
        profile.update(dtype="float32", nodata=float("nan"), compress="deflate", predictor=3)
        with rasterio.open(temporary, "w", **profile) as dst:
            dst.write(result)
            dst.descriptions = DESCRIPTIONS
            dst.update_tags(source=path.name, date=period.start.isoformat(),
                            qa_reject_bits="1,3,5,7 (zero-based); bitmask=170",
                            boundary=boundary.name, all_touched="false",
                            ancillary_policy="Independent of final NDVI mask; physical values; no QA thresholds")
            dst.update_tags(1, units="1", conversion="raw DN * 0.004 - 0.08")
            dst.update_tags(2, values="1=valid, 0=invalid inside Lombardia, NaN=outside")
            dst.update_tags(3, units="1", conversion="raw DN * 0.001")
            dst.update_tags(4, units="observations")
        # Verify every written band and grid before marking this period complete.
        with rasterio.open(temporary) as check:
            np.testing.assert_array_equal(check.read(), result)
            assert (check.crs, check.transform, check.shape) == reference
            assert check.descriptions == DESCRIPTIONS and np.isnan(check.nodata)
        temporary.replace(target)
        rows.append({"date": period.start.isoformat(), **stats, "filepath": str(target)})
        if index == 1 or index % 12 == 0:
            print(f"{index}/252 {period.start}: valid fraction {stats['valid_fraction']:.2%}", flush=True)
    table = OUTPUT / "qa_metrics.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fractions = np.array([r["valid_fraction"] for r in rows])
    worst = min(rows, key=lambda r: r["valid_fraction"])
    best = max(rows, key=lambda r: r["valid_fraction"])
    summary = (
        f"Processed and read-back verified: {len(rows)}/252\n"
        f"Lombardia pixels per dekad: {int(inside.sum())}\n"
        f"Mean valid fraction: {fractions.mean():.6%}\n"
        f"Minimum: {worst['date']} ({worst['valid_fraction']:.6%})\n"
        f"Maximum: {best['date']} ({best['valid_fraction']:.6%})\n"
    )
    (OUTPUT / "qa_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
