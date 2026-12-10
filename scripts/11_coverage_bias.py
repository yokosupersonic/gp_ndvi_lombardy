"""Are low-coverage 5 km NDVI values biased? Temporal-residual check (statistics only, no data is changed).

Idea: dekadal NDVI changes slowly, so a reliable value should sit close to the mean of its two neighbouring dekads.
For every valid grid-dekad we compute

    residual = NDVI_t - (NDVI_{t-1} + NDVI_{t+1}) / 2

using only neighbours whose ndvi_coverage >= REF_COV (well-observed reference). Residuals are then grouped by the
coverage of the middle value. If low-coverage values are unrepresentative, their residuals show a shift (bias)
and/or a larger spread than the residuals of high-coverage values in the same season and elevation band.

- Only train + val years (2019-2024) are used; test 2025 is never looked at, so the threshold choice cannot leak.
- Two cell types where a coverage threshold has a different meaning are reported separately, not mixed in:
  * "edge": fewer than MIN_PIXELS pixels in the cell (coverage only takes a few discrete values);
  * "masked": cells whose summer (Jun-Sep) median coverage < SUMMER_COV, i.e. part of the cell is invalid all year
    (lake surfaces such as Garda / Maggiore shores). Low coverage there is not caused by snow.
- REF_COV = 0.9 is the main setting; REF_COV = 0.5 is a sensitivity run (more neighbours qualify in winter).

Output: outputs/coverage_bias/*.csv, summarised in docs/COVERAGE_BIAS.md.

Run from code/ in PowerShell:
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/11_coverage_bias.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEKAD = ROOT / "outputs" / "final_dataset_raw_5km_dekad_2019_2025_era5.csv"
OUT = ROOT / "outputs" / "coverage_bias"
N_CELLS, N_DEKADS = 1096, 252
LAST_YEAR = 2024                     # train 2019-23 + val 2024; test 2025 excluded
REF_COVS = [0.9, 0.5]                # neighbour coverage required for the reference
MIN_PIXELS = 50
SUMMER_COV = 0.8
BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9]
BIN_LABELS = [f"{a:.1f}-{b:.1f}" for a, b in zip(BIN_EDGES[:-2], BIN_EDGES[1:-1])] + ["0.9-1.0"]
EPS = 1e-6


def load() -> pd.DataFrame:
    d = pd.read_csv(DEKAD, usecols=["grid_id", "date", "NDVI", "ndvi_coverage", "n_pixels", "elevation"])
    d["date"] = pd.to_datetime(d["date"], format="mixed")
    d = d.sort_values(["grid_id", "date"]).reset_index(drop=True)
    assert len(d) == N_CELLS * N_DEKADS and d["grid_id"].nunique() == N_CELLS
    assert (d["NDVI"].isna() == (d["ndvi_coverage"] == 0)).all()
    return d


def cell_types(d: pd.DataFrame) -> pd.Series:
    first = d.groupby("grid_id")["n_pixels"].first()
    summer = d[d["date"].dt.month.between(6, 9) & (d["date"].dt.year <= LAST_YEAR)]
    summer_cov = summer.groupby("grid_id")["ndvi_coverage"].median()
    kind = pd.Series("normal", index=first.index)
    kind[summer_cov < SUMMER_COV] = "masked"
    kind[first < MIN_PIXELS] = "edge"            # edge wins if both apply
    return kind


def residuals(d: pd.DataFrame, ref_cov: float) -> pd.DataFrame:
    g = d.groupby("grid_id")
    prev_v, next_v = g["NDVI"].shift(1), g["NDVI"].shift(-1)
    prev_c, next_c = g["ndvi_coverage"].shift(1), g["ndvi_coverage"].shift(-1)
    next_year = g["date"].shift(-1).dt.year
    ok = (d["NDVI"].notna() & (d["date"].dt.year <= LAST_YEAR) & (next_year <= LAST_YEAR)
          & (prev_c >= ref_cov - EPS) & (next_c >= ref_cov - EPS))
    r = d.loc[ok].copy()
    r["residual"] = r["NDVI"] - (prev_v[ok] + next_v[ok]) / 2
    assert r["residual"].notna().all()
    return r


def stats(r: pd.Series) -> pd.Series:
    a = r.abs()
    return pd.Series({
        "n": len(r),
        "bias_mean": r.mean(),
        "bias_median": r.median(),
        "mae": a.mean(),
        "rmse": float(np.sqrt((r ** 2).mean())) if len(r) else np.nan,
        "p05": r.quantile(0.05),
        "p95": r.quantile(0.95),
        "share_abs_gt_0.05": (a > 0.05).mean(),
        "share_abs_gt_0.10": (a > 0.10).mean(),
    })


def table(r: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    t = r.groupby(keys + ["cov_bin"], observed=False)["residual"].apply(stats).unstack()
    t["n"] = t["n"].fillna(0).astype(int)
    # MAE relative to the well-observed bin (0.9-1.0) of the same group: >1 means noisier than "good" values
    ref = t.xs("0.9-1.0", level="cov_bin")["mae"] if keys else t.loc["0.9-1.0", "mae"]
    if keys:
        t["mae_ratio_vs_0.9"] = t["mae"] / ref.reindex(t.index.droplevel("cov_bin")).to_numpy()
    else:
        t["mae_ratio_vs_0.9"] = t["mae"] / ref
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    kind = cell_types(d)
    d["cell_type"] = d["grid_id"].map(kind)
    d["season"] = np.where(d["date"].dt.month.isin([11, 12, 1, 2, 3, 4]), "Nov-Apr", "May-Oct")
    d["elev_band"] = pd.cut(d["elevation"], [-np.inf, 1000, 1500, 2000, np.inf], right=False,
                            labels=["<1000 m", "1000-1499 m", "1500-1999 m", ">=2000 m"])
    d["cov_bin"] = pd.cut(d["ndvi_coverage"], BIN_EDGES, right=False, labels=BIN_LABELS)

    kind.rename("cell_type").to_frame().to_csv(OUT / "cell_types.csv")
    print("cell types:", kind.value_counts().to_dict())
    print("masked cells:", sorted(kind[kind == "masked"].index.tolist()))

    for ref_cov in REF_COVS:
        tag = f"ref{int(ref_cov * 10):02d}"
        r = residuals(d, ref_cov)
        normal = r[r["cell_type"] == "normal"]
        outs = {
            f"{tag}_overall": table(normal, []),
            f"{tag}_by_season": table(normal, ["season"]),
            f"{tag}_by_season_elev": table(normal, ["season", "elev_band"]),
            f"{tag}_special_cells": table(r[r["cell_type"] != "normal"], ["cell_type"]),
        }
        for name, t in outs.items():
            t.to_csv(OUT / f"{name}.csv", float_format="%.6f")
        print(f"\n=== reference neighbours coverage >= {ref_cov}: {len(normal):,} normal-cell residuals ===")
        print(outs[f"{tag}_by_season"][["n", "bias_mean", "mae", "share_abs_gt_0.10", "mae_ratio_vs_0.9"]]
              .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote tables to {OUT}")


if __name__ == "__main__":
    main()
