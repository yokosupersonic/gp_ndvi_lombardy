from __future__ import annotations

import calendar
import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask
from shapely import make_valid
from shapely.geometry import mapping
from shapely.ops import unary_union


COLLECTION_ID = "6303088f-3c19-4967-9038-119267c6d090"
SH_BASE_URL = "https://sh.dataspace.copernicus.eu"
SH_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
NODATA = -32768
BAND_DESCRIPTIONS = ("NDVI", "UNC", "NOBS", "QFLAG")
NATIVE_DEGREE_RESOLUTION = 1 / 336
MANIFEST_FIELDS = [
    "date",
    "year",
    "month",
    "dekad",
    "window_start",
    "window_end",
    "status",
    "filepath",
    "file_size_mb",
    "crs",
    "width",
    "height",
    "pixel_size_x",
    "pixel_size_y",
    "ndvi_min",
    "ndvi_max",
    "unc_min",
    "unc_max",
    "nobs_min",
    "nobs_max",
    "qflag_min",
    "qflag_max",
    "retry_count",
    "error_message",
]


@dataclass(frozen=True)
class Dekad:
    start: date
    end: date
    index: int

    @property
    def year(self) -> int:
        return self.start.year

    @property
    def month(self) -> int:
        return self.start.month

    @property
    def dekad(self) -> int:
        return 1 if self.start.day == 1 else 2 if self.start.day == 11 else 3

    @property
    def filename(self) -> str:
        return f"NDVI_V3_Lombardia_{self.start.isoformat()}_raw.tif"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def iter_dekads(start: date, end: date) -> list[Dekad]:
    periods: list[Dekad] = []
    year_month = (start.year, start.month)
    index = 1
    while year_month <= (end.year, end.month):
        year, month = year_month
        last_day = calendar.monthrange(year, month)[1]
        for day, dekad_end_day in ((1, 10), (11, 20), (21, last_day)):
            period_start = date(year, month, day)
            period_end = date(year, month, dekad_end_day)
            if start <= period_start <= end:
                periods.append(Dekad(period_start, min(period_end, end), index))
                index += 1
        year_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return periods


def ensure_project_dirs(root: Path) -> None:
    for name in ("outputs", "logs", "scripts", "src"):
        (root / name).mkdir(exist_ok=True)
    for year in range(2019, 2026):
        (root / "raw_10daily" / str(year)).mkdir(parents=True, exist_ok=True)


def find_boundary(root: Path) -> Path:
    preferred = root / "boundary" / "Lombardia_ISTAT_2026_UTM32N.gpkg"
    if preferred.exists():
        return preferred
    candidates = sorted((root / "boundary").glob("*Lombardia*.gpkg"))
    candidates.extend(sorted((root / "boundary").glob("*Lombardia*.shp")))
    if not candidates:
        raise FileNotFoundError("No Lombardia .gpkg or .shp found under boundary/")
    return candidates[0]


def load_lombardia_geometry(root: Path) -> tuple[Any, Any, Path]:
    path = find_boundary(root)
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"Boundary file has no features: {path}")
    if gdf.crs is None:
        raise ValueError(f"Boundary file has no CRS: {path}")
    fixed = gdf.geometry.apply(lambda geom: make_valid(geom) if not geom.is_valid else geom)
    geometry_native = unary_union(list(fixed))
    geometry_wgs84 = unary_union(list(gpd.GeoSeries([geometry_native], crs=gdf.crs).to_crs(4326)))
    return geometry_native, geometry_wgs84, path


def masked_stats(array: np.ndarray) -> tuple[str, str]:
    values = array[array != NODATA]
    if values.size == 0:
        return "", ""
    return str(int(values.min())), str(int(values.max()))


def raster_summary(path: Path) -> dict[str, str]:
    with rasterio.open(path) as src:
        data = src.read()
        ndvi_min, ndvi_max = masked_stats(data[0])
        unc_min, unc_max = masked_stats(data[1])
        nobs_min, nobs_max = masked_stats(data[2])
        qflag_min, qflag_max = masked_stats(data[3])
        return {
            "filepath": str(path),
            "file_size_mb": f"{path.stat().st_size / 1024 / 1024:.3f}",
            "crs": str(src.crs),
            "width": str(src.width),
            "height": str(src.height),
            "pixel_size_x": f"{src.transform.a:.12g}",
            "pixel_size_y": f"{src.transform.e:.12g}",
            "ndvi_min": ndvi_min,
            "ndvi_max": ndvi_max,
            "unc_min": unc_min,
            "unc_max": unc_max,
            "nobs_min": nobs_min,
            "nobs_max": nobs_max,
            "qflag_min": qflag_min,
            "qflag_max": qflag_max,
        }


def detect_bit_depth_stretch(path: Path) -> bool:
    with rasterio.open(path) as src:
        data = src.read([1, 3, 4])
    for band in data:
        values = band[band != NODATA]
        if values.size and int(values.max()) > 255:
            unique = np.unique(values[: min(values.size, 100000)])
            if np.all(unique % 255 == 0):
                return True
            return True
    return False


def validate_raster(path: Path, reference: dict[str, Any] | None = None) -> tuple[bool, str, dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return False, "missing or empty file", {}
    try:
        with rasterio.open(path) as src:
            data = src.read()
            meta = {
                "crs": src.crs,
                "width": src.width,
                "height": src.height,
                "transform": src.transform,
                "bounds": src.bounds,
                "descriptions": src.descriptions,
                "nodata": src.nodata,
            }
            if src.count != 4:
                return False, f"expected 4 bands, got {src.count}", meta
            if tuple(src.descriptions) != BAND_DESCRIPTIONS:
                return False, f"wrong band descriptions: {src.descriptions}", meta
            if src.nodata != NODATA:
                return False, f"wrong nodata: {src.nodata}", meta
            if data.dtype != np.int16:
                return False, f"wrong dtype: {data.dtype}", meta
            if np.all(data == NODATA):
                return False, "all pixels are NoData", meta
            if detect_bit_depth_stretch(path):
                return False, "possible bit-depth stretching detected", meta
            ndvi_values = data[0][data[0] != NODATA]
            if ndvi_values.size and (ndvi_values.min() < 0 or ndvi_values.max() > 255):
                return False, "NDVI raw values outside UINT8 range", meta
            if reference:
                for key in ("crs", "width", "height", "transform", "bounds"):
                    if meta[key] != reference[key]:
                        return False, f"{key} differs from reference grid", meta
            return True, "", meta
    except Exception as exc:  # noqa: BLE001
        return False, str(exc), {}


def reference_from(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as src:
        return {
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "transform": src.transform,
            "bounds": src.bounds,
        }


def write_masked_geotiff(input_path: Path, output_path: Path, geometry: Any) -> None:
    with rasterio.open(input_path) as src:
        out_data, out_transform = mask(
            src,
            [mapping(geometry)],
            crop=False,
            filled=True,
            nodata=NODATA,
        )
        profile = src.profile.copy()
        profile.update(
            count=4,
            dtype="int16",
            nodata=NODATA,
            transform=out_transform,
            compress="DEFLATE",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(out_data.astype(np.int16, copy=False))
            for idx, description in enumerate(BAND_DESCRIPTIONS, start=1):
                dst.set_band_description(idx, description)


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {row["date"]: row for row in csv.DictReader(handle)}


def write_manifest(path: Path, rows_by_date: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for key in sorted(rows_by_date):
            row = {field: rows_by_date[key].get(field, "") for field in MANIFEST_FIELDS}
            writer.writerow(row)


def manifest_row(period: Dekad, status: str, path: Path, retry_count: int, error: str = "") -> dict[str, str]:
    row = {
        "date": period.start.isoformat(),
        "year": str(period.year),
        "month": str(period.month),
        "dekad": str(period.dekad),
        "window_start": period.start.isoformat(),
        "window_end": period.end.isoformat(),
        "status": status,
        "retry_count": str(retry_count),
        "error_message": error,
    }
    if path.exists() and status in {"downloaded", "existing_valid"}:
        row.update(raster_summary(path))
    else:
        row["filepath"] = str(path)
    return row


def write_missing_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    fields = ["date", "year", "month", "dekad", "status", "filepath", "error_message"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
