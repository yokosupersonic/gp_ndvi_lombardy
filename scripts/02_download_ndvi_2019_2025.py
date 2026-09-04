from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from sentinelhub import BBox, CRS, DataCollection, MimeType, SentinelHubRequest, SHConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ndvi_common import (  # noqa: E402
    COLLECTION_ID,
    NATIVE_DEGREE_RESOLUTION,
    SH_BASE_URL,
    SH_TOKEN_URL,
    Dekad,
    ensure_project_dirs,
    iter_dekads,
    load_lombardia_geometry,
    manifest_row,
    parse_date,
    read_manifest,
    reference_from,
    validate_raster,
    write_manifest,
    write_masked_geotiff,
    write_missing_csv,
)


EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["NDVI", "UNC", "NOBS", "QFLAG"],
      units: "DN"
    }],
    output: {
      id: "default",
      bands: 4,
      sampleType: "INT16",
      nodataValue: -32768
    }
  };
}

function evaluatePixel(sample) {
  return [sample.NDVI, sample.UNC, sample.NOBS, sample.QFLAG];
}
"""


def setup_logging(root: Path) -> logging.Logger:
    log_path = root / "logs" / "download_ndvi_2019_2025.log"
    logger = logging.getLogger("download_ndvi")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def make_config() -> SHConfig:
    load_dotenv(ROOT / ".env")
    client_id = os.getenv("CDSE_CLIENT_ID")
    client_secret = os.getenv("CDSE_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError("CDSE_CLIENT_ID and CDSE_CLIENT_SECRET must be present in .env")
    config = SHConfig(use_defaults=True)
    config.sh_base_url = SH_BASE_URL
    config.sh_auth_base_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
    config.sh_token_url = SH_TOKEN_URL
    config.sh_client_id = client_id
    config.sh_client_secret = client_secret
    config.max_download_attempts = 1
    config.download_timeout_seconds = 180
    return config


def request_for(period: Dekad, bbox: BBox, config: SHConfig) -> SentinelHubRequest:
    collection = DataCollection.define_byoc(collection_id=COLLECTION_ID, service_url=config.sh_base_url)
    return SentinelHubRequest(
        evalscript=EVALSCRIPT,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=collection,
                time_interval=(period.start.isoformat(), period.end.isoformat()),
                upsampling="NEAREST",
                downsampling="NEAREST",
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        resolution=(NATIVE_DEGREE_RESOLUTION, NATIVE_DEGREE_RESOLUTION),
        config=config,
    )


def download_bytes(request: SentinelHubRequest, logger: logging.Logger) -> tuple[bytes, int]:
    delays = [5, 10, 20, 40, 80]
    last_error: Exception | None = None
    for attempt, delay in enumerate(delays, start=1):
        try:
            response = request.get_data(
                save_data=False,
                redownload=True,
                max_threads=1,
                decode_data=False,
                raise_download_errors=True,
            )[0]
            return response.content, attempt - 1
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == len(delays):
                break
            logger.warning("Temporary download error, retrying in %s s: %s", delay, exc)
            time.sleep(delay)
    raise RuntimeError(f"Download failed after {len(delays)} attempts: {last_error}")


def print_preflight(path: Path, logger: logging.Logger) -> None:
    import rasterio

    with rasterio.open(path) as src:
        logger.info("Preflight dtype: %s", src.dtypes)
        logger.info("Preflight shape: bands=%s height=%s width=%s", src.count, src.height, src.width)
        logger.info("Preflight CRS: %s", src.crs)
        logger.info("Preflight transform: %s", src.transform)
        logger.info("Preflight pixel size: %s, %s", src.transform.a, src.transform.e)
        for idx, name in enumerate(("NDVI", "UNC", "NOBS", "QFLAG"), start=1):
            data = src.read(idx)
            values = data[data != src.nodata]
            if values.size:
                logger.info("Preflight %s min/max: %s / %s", name, int(values.min()), int(values.max()))
            else:
                logger.info("Preflight %s min/max: NoData only", name)


def process_period(
    period: Dekad,
    total: int,
    bbox: BBox,
    mask_geometry: object,
    config: SHConfig,
    logger: logging.Logger,
    reference: dict | None,
) -> tuple[str, dict, dict | None]:
    target = ROOT / "raw_10daily" / str(period.year) / period.filename
    if target.exists():
        ok, error, meta = validate_raster(target, reference)
        if ok:
            logger.info("[%03d/%03d] %s SKIP: already valid", period.index, total, period.start)
            return "existing_valid", manifest_row(period, "existing_valid", target, 0), reference or meta
        logger.warning("[%03d/%03d] %s existing file invalid: %s", period.index, total, period.start, error)

    logger.info("[%03d/%03d] %s downloading...", period.index, total, period.start)
    download_tmp = target.with_suffix(".download.tmp.tif")
    output_tmp = target.with_suffix(".tmp.tif")
    for tmp in (download_tmp, output_tmp):
        if tmp.exists():
            tmp.unlink()
    try:
        content, retry_count = download_bytes(request_for(period, bbox, config), logger)
        download_tmp.write_bytes(content)
        write_masked_geotiff(download_tmp, output_tmp, mask_geometry)
        ok, error, meta = validate_raster(output_tmp, reference)
        if not ok:
            output_tmp.unlink(missing_ok=True)
            return "failed", manifest_row(period, "failed", target, retry_count, error), reference
        output_tmp.replace(target)
        logger.info("[%03d/%03d] SUCCESS", period.index, total)
        return "downloaded", manifest_row(period, "downloaded", target, retry_count), reference or meta
    except Exception as exc:  # noqa: BLE001
        logger.error("[%03d/%03d] FAILED: %s", period.index, total, exc)
        return "failed", manifest_row(period, "failed", target, 5, str(exc)), reference
    finally:
        download_tmp.unlink(missing_ok=True)
        output_tmp.unlink(missing_ok=True)


def final_check(periods: list[Dekad], manifest: dict[str, dict[str, str]], logger: logging.Logger) -> None:
    missing = [
        manifest.get(period.start.isoformat())
        or manifest_row(period, "missing", ROOT / "raw_10daily" / str(period.year) / period.filename, 0)
        for period in periods
        if manifest.get(period.start.isoformat(), {}).get("status") not in {"downloaded", "existing_valid"}
    ]
    if missing:
        write_missing_csv(ROOT / "outputs" / "missing_dekads.csv", missing)
    else:
        (ROOT / "outputs" / "missing_dekads.csv").unlink(missing_ok=True)
    expected = len(periods)
    valid = expected - len(missing)
    logger.info("expected periods = %s", expected)
    logger.info("valid files      = %s", valid)
    logger.info("failed/missing   = %s", len(missing))
    for year in range(2019, 2026):
        year_periods = [p for p in periods if p.year == year]
        year_valid = sum(
            manifest.get(p.start.isoformat(), {}).get("status") in {"downloaded", "existing_valid"}
            for p in year_periods
        )
        logger.info("%s: %s/%s", year, year_valid, len(year_periods))
    if valid == expected:
        logger.info("DOWNLOAD COMPLETE: %s / %s dekads", valid, expected)
    else:
        logger.warning("DOWNLOAD INCOMPLETE: %s / %s dekads", valid, expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--test-date")
    args = parser.parse_args()

    ensure_project_dirs(ROOT)
    logger = setup_logging(ROOT)
    _, geometry_wgs84, boundary_path = load_lombardia_geometry(ROOT)
    bbox = BBox(list(geometry_wgs84.bounds), crs=CRS.WGS84)
    config = make_config()
    logger.info("Boundary: %s", boundary_path)
    logger.info("Collection ID: %s", COLLECTION_ID)
    logger.info("Sentinel Hub base URL: %s", SH_BASE_URL)

    if args.test_date:
        start = parse_date(args.test_date)
        periods = [Dekad(start, start, 1)]
        status, row, _ = process_period(periods[0], 1, bbox, geometry_wgs84, config, logger, None)
        if status == "failed":
            logger.error("Test-date preflight failed: %s", row.get("error_message"))
            return 1
        print_preflight(Path(row["filepath"]), logger)
        manifest_path = ROOT / "outputs" / "download_manifest.csv"
        manifest = read_manifest(manifest_path)
        manifest[periods[0].start.isoformat()] = row
        write_manifest(manifest_path, manifest)
        final_check(periods, manifest, logger)
        return 0
    else:
        periods = iter_dekads(parse_date(args.start), parse_date(args.end))
        preflight = Dekad(parse_date("2019-06-11"), parse_date("2019-06-20"), 0)
        status, row, _ = process_period(preflight, 1, bbox, geometry_wgs84, config, logger, None)
        if status == "failed":
            logger.error("Preflight failed; full download will not start: %s", row.get("error_message"))
            return 1
        print_preflight(Path(row["filepath"]), logger)

    manifest_path = ROOT / "outputs" / "download_manifest.csv"
    manifest = read_manifest(manifest_path)
    reference = None
    for row in manifest.values():
        path = Path(row.get("filepath", ""))
        if row.get("status") in {"downloaded", "existing_valid"} and path.exists():
            ok, _, _ = validate_raster(path)
            if ok:
                reference = reference_from(path)
                break

    for period in periods:
        status, row, reference = process_period(
            period, len(periods), bbox, geometry_wgs84, config, logger, reference
        )
        manifest[period.start.isoformat()] = row
        write_manifest(manifest_path, manifest)
        if status == "failed" and "differs from reference grid" in row.get("error_message", ""):
            logger.error("Reference grid mismatch; stopping.")
            return 1

    final_check(periods, manifest, logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
