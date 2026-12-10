"""Pure-Python helpers for the GEE pipeline (no earthengine/rasterio import, so they can be tested offline).

Dekad calendar of the CLMS NDVI 300 m V3 product: composites start on day 1, 11 and 21 of each month.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import groupby

# QA rules copied from scripts/05_qa_filter_ndvi.py (docs/QA_FILTERING.md)
DN_MAX_VALID = 250          # DN 251-255 are special states
QFLAG_REJECT_MASK = 170     # zero-based bits 1,3,5,7 = 2+8+32+128
NDVI_SCALE, NDVI_OFFSET = 0.004, -0.08
NODATA = -32768
VARS = ("NDVI", "UNC", "NOBS", "QFLAG")   # band order inside every dekad of a yearly stack


def dekad_starts(start: date, end: date) -> list[date]:
    """Dekad start dates d (day 1/11/21) with start <= d < end (end exclusive)."""
    out: list[date] = []
    y, m = start.year, start.month
    while date(y, m, 1) < end:
        for day in (1, 11, 21):
            d = date(y, m, day)
            if start <= d < end:
                out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def dekad_end(d: date) -> date:
    """Exclusive end date of the dekad that starts on d."""
    if d.day == 1:
        return date(d.year, d.month, 11)
    if d.day == 11:
        return date(d.year, d.month, 21)
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


@dataclass(frozen=True)
class Window:
    label: date               # first day of the window; written to the `date` column
    dekads: tuple[date, ...]  # native dekads that fall in the window
    start: date
    end: date                 # exclusive


def build_windows(start: date, end: date, kind: str = "month", k: int | None = None) -> list[Window]:
    """Temporal aggregation windows made of whole dekads. Incomplete windows at the edges are dropped.

    kind = "dekad"    -> every native dekad (finest resolution of the CLMS product)
           "month"    -> calendar months (3 dekads each)  <- what the 5 km monthly dataset used
           "k_dekads" -> k consecutive dekads (k=2 -> ~20 days, k=6 -> ~2 months, ...)
    """
    ds = dekad_starts(start, end)
    if kind == "dekad":
        groups = [[d] for d in ds]
    elif kind == "month":
        groups = [list(g) for _, g in groupby(ds, key=lambda d: (d.year, d.month))]
        groups = [g for g in groups if len(g) == 3]
    elif kind == "k_dekads":
        if not k or k < 1:
            raise ValueError("window.k must be a positive integer for kind='k_dekads'")
        groups = [ds[i:i + k] for i in range(0, len(ds), k)]
        groups = [g for g in groups if len(g) == k]
    else:
        raise ValueError(f"unknown window kind: {kind}")
    return [Window(g[0], tuple(g), g[0], dekad_end(g[-1])) for g in groups]


def stack_band_names(year: int) -> list[str]:
    """Canonical band names of the yearly stack: for each dekad, NDVI, UNC, NOBS, QFLAG (in that order)."""
    names = []
    for d in dekad_starts(date(year, 1, 1), date(year + 1, 1, 1)):
        names += [f"{v}_{d:%Y%m%d}" for v in VARS]
    return names


def band(var: str, d: date) -> str:
    return f"{var}_{d:%Y%m%d}"
