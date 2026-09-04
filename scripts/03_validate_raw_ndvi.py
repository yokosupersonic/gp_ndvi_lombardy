from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ndvi_common import (  # noqa: E402
    BAND_DESCRIPTIONS,
    NODATA,
    detect_bit_depth_stretch,
    ensure_project_dirs,
    iter_dekads,
    masked_stats,
    parse_date,
    reference_from,
    validate_raster,
)


FIELDS = [
    "date",
    "filepath",
    "status",
    "error_message",
    "crs",
    "width",
    "height",
    "transform",
    "nodata",
    "band_descriptions",
    "file_size_mb",
    "ndvi_min",
    "ndvi_max",
    "unc_min",
    "unc_max",
    "nobs_min",
    "nobs_max",
    "qflag_min",
    "qflag_max",
    "all_nodata",
    "small_file",
    "bit_depth_stretch",
]


def inspect_file(path: Path, reference: dict | None) -> dict[str, str]:
    row = {
        "filepath": str(path),
        "status": "invalid",
        "error_message": "",
    }
    ok, error, _ = validate_raster(path, reference)
    row["status"] = "valid" if ok else "invalid"
    row["error_message"] = error
    if not path.exists():
        row["error_message"] = "missing file"
        return row
    row["file_size_mb"] = f"{path.stat().st_size / 1024 / 1024:.3f}"
    row["small_file"] = str(path.stat().st_size < 1024)
    try:
        with rasterio.open(path) as src:
            row.update(
                {
                    "crs": str(src.crs),
                    "width": str(src.width),
                    "height": str(src.height),
                    "transform": str(src.transform),
                    "nodata": str(src.nodata),
                    "band_descriptions": "|".join(desc or "" for desc in src.descriptions),
                }
            )
            data = src.read()
            stats = [masked_stats(data[idx]) for idx in range(min(4, src.count))]
            while len(stats) < 4:
                stats.append(("", ""))
            row.update(
                {
                    "ndvi_min": stats[0][0],
                    "ndvi_max": stats[0][1],
                    "unc_min": stats[1][0],
                    "unc_max": stats[1][1],
                    "nobs_min": stats[2][0],
                    "nobs_max": stats[2][1],
                    "qflag_min": stats[3][0],
                    "qflag_max": stats[3][1],
                    "all_nodata": str(bool(np.all(data == NODATA))),
                    "bit_depth_stretch": str(detect_bit_depth_stretch(path)),
                }
            )
            if src.count == 4 and tuple(src.descriptions) != BAND_DESCRIPTIONS:
                row["error_message"] = row["error_message"] or "wrong band descriptions"
    except Exception as exc:  # noqa: BLE001
        row["error_message"] = row["error_message"] or str(exc)
    return row


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def write_summary(path: Path, rows: list[dict[str, str]], expected: int) -> None:
    valid = [row for row in rows if row["status"] == "valid"]
    invalid = [row for row in rows if row["status"] != "valid" and row.get("filepath")]
    missing = [row for row in rows if row.get("error_message") == "missing file"]
    first = rows[0]["date"] if rows else ""
    last = rows[-1]["date"] if rows else ""
    crs = valid[0].get("crs", "") if valid else ""
    size = f"{valid[0].get('width')} x {valid[0].get('height')}" if valid else ""
    resolution = ""
    if valid:
        with rasterio.open(valid[0]["filepath"]) as src:
            resolution = f"{src.transform.a}, {src.transform.e}"
    lines = [
        f"Expected dekads: {expected}",
        f"Valid dekads: {len(valid)}",
        f"Missing: {len(missing)}",
        f"Invalid: {len(invalid)}",
        f"CRS: {crs}",
        f"Raster size: {size}",
        f"Pixel resolution: {resolution}",
        f"Temporal coverage: {first} to {last}",
        f"First date: {first}",
        f"Last date: {last}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()

    ensure_project_dirs(ROOT)
    periods = iter_dekads(parse_date(args.start), parse_date(args.end))
    reference = None
    for period in periods:
        path = ROOT / "raw_10daily" / str(period.year) / period.filename
        if path.exists():
            ok, _, _ = validate_raster(path)
            if ok:
                reference = reference_from(path)
                break

    rows = []
    for period in periods:
        path = ROOT / "raw_10daily" / str(period.year) / period.filename
        row = inspect_file(path, reference)
        row["date"] = period.start.isoformat()
        rows.append(row)

    output_dir = ROOT / "outputs"
    write_csv(output_dir / "raw_data_validation.csv", rows)
    write_summary(output_dir / "raw_data_validation_summary.txt", rows, len(periods))
    valid_count = sum(row["status"] == "valid" for row in rows)
    print(f"Expected dekads: {len(periods)}")
    print(f"Valid dekads: {valid_count}")
    print(f"Invalid/missing: {len(periods) - valid_count}")
    print(output_dir / "raw_data_validation_summary.txt")
    return 0 if valid_count == len(periods) else 1


if __name__ == "__main__":
    raise SystemExit(main())
