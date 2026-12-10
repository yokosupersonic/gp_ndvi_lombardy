"""T1 baselines: forecast the next-dekad NDVI with persistence, seasonal climatology and anomaly persistence.

Task (T1): at dekad t only information up to t may be used to predict NDVI at t+1 of the same cell.
  - Targets: the raw `NDVI` at t+1 where `is_observed` = 1 (filled values are never targets).
  - t and t+1 are consecutive dekads of the same cell; the split (train 2019-23 / val 2024 / test 2025) is the
    year of the TARGET date, so the first val target (2024-01-01) uses the input of 2023-12-21.

Baselines
  1. persistence   y(t+1) = ndvi_input(t)                      (causally filled input, see docs/MODEL_DATASET.md)
  2. seasonal      y(t+1) = clim(cell, doy(t+1))
  3. anomaly       y(t+1) = clim(cell, doy(t+1)) + ndvi_input(t) - clim(cell, doy(t))
  clim = mean of OBSERVED NDVI of the cell in the TRAIN years (2019-2023) for that dekad-of-year (1..36).
  Fallback when a cell has fewer than MIN_CLIM_OBS train observations for a dekad-of-year (first match wins):
     own          cell x dekad-of-year mean, n >= MIN_CLIM_OBS
     window       cell, dekad-of-year +-CLIM_WINDOW (circular over the year), pooled mean, n >= MIN_CLIM_OBS
     winter_bg    Nov-Mar only: the cell's winter background from 12 (median of train Nov-Mar observations,
                  elevation-band median for cells with < 5 of them; also train years only)
     elev_band    median of the `own` values of non-water cells in the same 250 m elevation band and
                  dekad-of-year (nearest band that has one)
  The seasonal and anomaly baselines are in-sample on the train split (the target is part of the mean), so train
  metrics are for reference only.

Evaluation
  RMSE, MAE, R^2 (1 - SSE/SST, SST around the group's own mean) and bias (mean of prediction - truth), for every
  split x cell_type, overall and by season (DJF/MAM/JJA/SON of the target month), elevation band (<1000, 1000-1499,
  1500-1999, >=2000 m), season x elevation band, by how the input at t was obtained (fill_method at t) and by
  target year (only informative inside train).
  Main evaluation set: cell_type == normal, val and test. Target sets:
     all_observed   every is_observed = 1 target
     prior_lt_0.5   only targets with prior_share < PRIOR_MAX (sensitivity: most high-alpine winter "observations"
                    are NOBS = 0 prior values, see docs/MODEL_DATASET.md finding B)

Inputs:  outputs/model_dataset/model_dataset_5km_dekad_2019_2025.csv, outputs/model_dataset/cells.csv
Outputs: outputs/baselines_t1/
   predictions_t1.csv           one row per target (all splits, all cell types): ids, grouping fields, y_true,
                                the three predictions. The LSTM must be scored on exactly these rows.
   metrics_t1.csv               long table: target_set x split x cell_type x grouping x baseline
   summary_normal_t1.csv        normal cells, one row per group, baselines side by side
   seasonal_climatology_t1.csv  cell x dekad-of-year climatology with its source and train-observation count

Run from code/ in PowerShell (no rasterio needed, PROJ variables are harmless):
  & E:/conda_envs/lombardy_ndvi/python.exe ndvi_lombardy/scripts/13_baselines_t1.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "outputs" / "model_dataset" / "model_dataset_5km_dekad_2019_2025.csv"
CELLS = ROOT / "outputs" / "model_dataset" / "cells.csv"
OUT = ROOT / "outputs" / "baselines_t1"

FIRST_YEAR, TRAIN_LAST = 2019, 2023          # train 2019-23, val 2024, test 2025
N_CELLS, N_DEKADS, N_DOY = 1096, 252, 36
MIN_CLIM_OBS = 2                             # train observations needed for a climatology value
CLIM_WINDOW = 1                              # +-1 dekad-of-year for the first fallback
BG_MONTHS = (11, 12, 1, 2, 3)                # same months as the winter background in 12
ELEV_BAND_M = 250                            # same bands as the winter background in 12
PRIOR_MAX = 0.5                              # sensitivity target set: prior_share < PRIOR_MAX
BASELINES = ["persistence", "seasonal", "anomaly"]
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASONS = ["DJF", "MAM", "JJA", "SON"]
ELEV_EDGES = [-np.inf, 1000, 1500, 2000, np.inf]
ELEV_LABELS = ["<1000", "1000-1499", "1500-1999", ">=2000"]
SPLITS = ["train", "val", "test"]
CELL_TYPES = ["normal", "edge", "masked", "water"]
INPUT_FILLS = ["observed", "carry_forward", "winter_background", "climatology"]
GROUPINGS = {"overall": [], "season": ["season"], "elev_band": ["elev_band"],
             "season_elev": ["season", "elev_band"], "input_fill": ["input_fill"], "year": ["year"]}
GROUP_COLS = ["season", "elev_band", "input_fill", "year"]
KEYS = ["target_set", "grouping", "split", "cell_type"] + GROUP_COLS     # identifies one metrics group
EPS = 1e-9


def load() -> pd.DataFrame:
    cols = ["grid_id", "date", "dekad", "split", "cell_type", "NDVI", "is_observed", "prior_share", "ndvi_input",
            "fill_method", "dekads_since_obs", "elevation"]
    d = pd.read_csv(TABLE, usecols=cols)
    d["date"] = pd.to_datetime(d["date"], format="%Y-%m-%d")
    d = d.sort_values(["grid_id", "date"]).reset_index(drop=True)

    assert len(d) == N_CELLS * N_DEKADS and d["grid_id"].nunique() == N_CELLS, "expected 1096 cells x 252 dekads"
    assert not d.duplicated(["grid_id", "date"]).any()
    # dekad calendar: starts on the 1st / 11th / 21st, dekad number 1..3
    assert (d["date"].dt.day == (d["dekad"] - 1) * 10 + 1).all(), "dekad calendar mismatch"
    d["doy"] = (d["date"].dt.month - 1) * 3 + d["dekad"]
    d["step"] = (d["date"].dt.year - FIRST_YEAR) * N_DOY + d["doy"] - 1
    # every cell has all 252 dekads in order, so rows i and i+1 of a cell are consecutive dekads
    assert (d["step"].to_numpy().reshape(N_CELLS, N_DEKADS) == np.arange(N_DEKADS)).all(), "gaps in the series"
    year = d["date"].dt.year
    exp_split = np.select([year <= TRAIN_LAST, year == TRAIN_LAST + 1], ["train", "val"], "test")
    assert (d["split"] == exp_split).all(), "split column does not follow the year rule"
    assert set(d["cell_type"]) == set(CELL_TYPES)
    assert d.groupby("grid_id")["cell_type"].nunique().eq(1).all()
    assert d.groupby("grid_id")["elevation"].nunique().eq(1).all()
    assert d["ndvi_input"].notna().all(), "ndvi_input must be gap-free"
    obs = d["is_observed"] == 1
    assert d.loc[obs, "NDVI"].notna().all() and d.loc[obs, "prior_share"].notna().all()
    assert (d.loc[obs, "ndvi_input"] == d.loc[obs, "NDVI"]).all()
    assert set(d["fill_method"]) <= set(INPUT_FILLS)
    return d


def seasonal_climatology(d: pd.DataFrame, bg: pd.Series) -> pd.DataFrame:
    """Cell x dekad-of-year climatology from observed TRAIN-year NDVI only, with the fallback chain of the docstring."""
    train = d[(d["date"].dt.year <= TRAIN_LAST) & (d["is_observed"] == 1)]
    assert train["date"].dt.year.max() <= TRAIN_LAST and train["NDVI"].notna().all()
    cells = np.sort(d["grid_id"].unique())
    full = pd.MultiIndex.from_product([cells, range(1, N_DOY + 1)], names=["grid_id", "doy"])
    g = train.groupby(["grid_id", "doy"])["NDVI"]
    S = g.sum().reindex(full, fill_value=0.0).to_numpy().reshape(len(cells), N_DOY)
    N = g.size().reindex(full, fill_value=0).to_numpy().reshape(len(cells), N_DOY)

    own = np.where(N >= MIN_CLIM_OBS, S / np.maximum(N, 1), np.nan)
    shifts = range(-CLIM_WINDOW, CLIM_WINDOW + 1)
    Sw = sum(np.roll(S, k, axis=1) for k in shifts)
    Nw = sum(np.roll(N, k, axis=1) for k in shifts)
    win = np.where(Nw >= MIN_CLIM_OBS, Sw / np.maximum(Nw, 1), np.nan)

    month = (np.arange(1, N_DOY + 1) - 1) // 3 + 1
    winter = np.isin(month, BG_MONTHS)[None, :]
    bgv = bg.reindex(cells).to_numpy()
    assert np.isfinite(bgv).all(), "winter background missing for some cell"
    wbg = np.where(winter, bgv[:, None], np.nan)

    first = d.groupby("grid_id")[["elevation", "cell_type"]].first().reindex(cells)
    band = (first["elevation"] // ELEV_BAND_M * ELEV_BAND_M).astype(int).to_numpy()
    land = (first["cell_type"] != "water").to_numpy()
    bands = np.unique(band)
    band_val = np.full((len(bands), N_DOY), np.nan)
    for i, b in enumerate(bands):
        sel = own[(band == b) & land]
        if len(sel):
            band_val[i] = _nanmedian_cols(sel)
    for j in range(N_DOY):           # bands without any value for this dekad-of-year: nearest band that has one
        ok = np.isfinite(band_val[:, j])
        assert ok.any(), f"no elevation band has a climatology for dekad-of-year {j + 1}"
        for i in np.flatnonzero(~ok):
            band_val[i, j] = band_val[ok, j][np.argmin(np.abs(bands[ok] - bands[i]))]
    ebv = band_val[np.searchsorted(bands, band)]

    clim = own.copy()
    source = np.where(np.isfinite(own), "own", "").astype(object)     # object: no fixed-width truncation
    for val, name in ((win, "window"), (wbg, "winter_bg"), (ebv, "elev_band")):
        take = ~np.isfinite(clim) & np.isfinite(val)
        clim[take] = val[take]
        source[take] = name
    assert np.isfinite(clim).all() and set(source.ravel()) <= {"own", "window", "winter_bg", "elev_band"}
    return pd.DataFrame({"grid_id": np.repeat(cells, N_DOY), "doy": np.tile(np.arange(1, N_DOY + 1), len(cells)),
                         "cell_type": np.repeat(first["cell_type"].to_numpy(), N_DOY),
                         "n_train_obs": N.ravel(), "clim": clim.ravel(), "clim_source": source.ravel()})


def _nanmedian_cols(a: np.ndarray) -> np.ndarray:
    """Column-wise nanmedian that returns NaN (without a warning) for all-NaN columns."""
    out = np.full(a.shape[1], np.nan)
    ok = np.isfinite(a).any(axis=0)
    out[ok] = np.nanmedian(a[:, ok], axis=0)
    return out


def check_train_only(d: pd.DataFrame, bg: pd.Series, clim: pd.DataFrame) -> None:
    """Scramble every val/test NDVI (and mark it observed): the climatology must not change at all."""
    rng = np.random.default_rng(0)
    fake = d.copy()
    later = fake["date"].dt.year > TRAIN_LAST
    fake.loc[later, "NDVI"] = rng.uniform(-0.08, 0.92, int(later.sum()))
    fake.loc[later, "is_observed"] = 1
    again = seasonal_climatology(fake, bg)
    assert again["clim"].equals(clim["clim"]) and again["clim_source"].equals(clim["clim_source"]), \
        "seasonal climatology depends on val/test values"


def build_targets(d: pd.DataFrame) -> pd.DataFrame:
    pos = d["step"].to_numpy()
    i_t = np.flatnonzero(pos < N_DEKADS - 1)
    i_t1 = i_t + 1
    gid = d["grid_id"].to_numpy()
    assert (gid[i_t] == gid[i_t1]).all() and (pos[i_t1] - pos[i_t] == 1).all(), "t and t+1 not consecutive"
    keep = d["is_observed"].to_numpy()[i_t1] == 1
    i_t, i_t1 = i_t[keep], i_t1[keep]
    a = d.iloc[i_t].reset_index(drop=True)
    b = d.iloc[i_t1].reset_index(drop=True)
    assert ((b["date"] - a["date"]).dt.days.between(8, 11)).all()

    p = pd.DataFrame({
        "grid_id": b["grid_id"],
        "date": b["date"],                      # target date t+1
        "input_date": a["date"],                # t
        "split": b["split"],
        "cell_type": b["cell_type"],
        "year": b["date"].dt.year.astype(str),
        "month": b["date"].dt.month,
        "doy": b["doy"],
        "season": b["date"].dt.month.map(SEASON),
        "elevation": b["elevation"],
        "elev_band": pd.cut(b["elevation"], ELEV_EDGES, right=False, labels=ELEV_LABELS).astype(str),
        "prior_share": b["prior_share"],
        "input_fill": a["fill_method"],
        "input_dekads_since_obs": a["dekads_since_obs"],
        "clim_source": b["clim_source"],        # source of the seasonal value at t+1
        "clim_t": a["clim"],
        "y_true": b["NDVI"],
        "pred_persistence": a["ndvi_input"],
        "pred_seasonal": b["clim"],
        "pred_anomaly": b["clim"] + (a["ndvi_input"] - a["clim"]),
    })

    # --- checks on the target table
    assert (d.iloc[i_t1]["is_observed"].to_numpy() == 1).all() and p["y_true"].notna().all()
    assert (p["y_true"].to_numpy() == d["NDVI"].to_numpy()[i_t1]).all()
    prev = d.groupby("grid_id")["ndvi_input"].shift(1).to_numpy()[i_t1]   # independent re-alignment
    assert np.array_equal(p["pred_persistence"].to_numpy(), prev), "persistence is not ndvi_input(t)"
    year = p["date"].dt.year
    assert (p["split"] == np.select([year <= TRAIN_LAST, year == TRAIN_LAST + 1], ["train", "val"], "test")).all()
    assert (p["input_date"] < p["date"]).all()
    expected = d[(d["step"] > 0) & (d["is_observed"] == 1)].groupby("split").size()
    assert p.groupby("split").size().reindex(expected.index).equals(expected), "target count mismatch"
    assert p[[f"pred_{b}" for b in BASELINES]].notna().all().all()
    assert set(p["elev_band"]) <= set(ELEV_LABELS)
    return p


def group_metrics(p: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    t = p[keys].copy()
    t["y"] = p["y_true"]
    t["y2"] = p["y_true"] ** 2
    for b in BASELINES:
        e = p[f"pred_{b}"] - p["y_true"]
        t[f"se_{b}"], t[f"ae_{b}"], t[f"e_{b}"] = e ** 2, e.abs(), e
    g = t.groupby(keys, observed=True)
    s, n = g.sum(), g.size()
    sst = s["y2"] - s["y"] ** 2 / n
    parts = []
    for b in BASELINES:
        r = pd.DataFrame({"baseline": b, "n": n,
                          "rmse": np.sqrt(s[f"se_{b}"] / n),
                          "mae": s[f"ae_{b}"] / n,
                          "r2": np.where((n > 1) & (sst > EPS), 1 - s[f"se_{b}"] / sst.where(sst > EPS), np.nan),
                          "bias": s[f"e_{b}"] / n})
        parts.append(r.reset_index())
    return pd.concat(parts, ignore_index=True)


def all_metrics(p: pd.DataFrame) -> pd.DataFrame:
    sets = {"all_observed": p, f"prior_lt_{PRIOR_MAX}": p[p["prior_share"] < PRIOR_MAX]}
    out = []
    for name, q in sets.items():
        for grouping, extra in GROUPINGS.items():
            m = group_metrics(q, ["split", "cell_type"] + extra)
            m.insert(0, "grouping", grouping)
            m.insert(0, "target_set", name)
            out.append(m)
    m = pd.concat(out, ignore_index=True)
    for c in GROUP_COLS:
        m[c] = m[c].fillna("all")
    ref = m[m["baseline"] == "persistence"].set_index(KEYS)["rmse"]
    assert ref.index.is_unique
    m["rmse_gain_vs_persistence"] = 1 - m["rmse"] / m.set_index(KEYS).index.map(ref).to_numpy()

    # sort in a readable order
    years = [str(y) for y in range(FIRST_YEAR, TRAIN_LAST + 3)]
    order = {"target_set": list(sets), "grouping": list(GROUPINGS), "split": SPLITS, "cell_type": CELL_TYPES,
             "season": ["all"] + SEASONS, "elev_band": ["all"] + ELEV_LABELS, "input_fill": ["all"] + INPUT_FILLS,
             "year": ["all"] + years, "baseline": BASELINES}
    for c, cats in order.items():
        m[c] = pd.Categorical(m[c], cats, ordered=True)
    m = m.sort_values(list(order)).reset_index(drop=True)
    for c in order:
        m[c] = m[c].astype(str)
    cols = KEYS + ["baseline", "n", "rmse", "mae", "r2", "bias", "rmse_gain_vs_persistence"]
    return m[cols]


def check_metrics(p: pd.DataFrame, m: pd.DataFrame) -> None:
    """Spot check the grouped sums against a direct computation, and that group sizes add up."""
    q = p[(p["split"] == "test") & (p["cell_type"] == "normal") & (p["season"] == "DJF")]
    e = q["pred_anomaly"] - q["y_true"]
    row = m[(m["target_set"] == "all_observed") & (m["grouping"] == "season") & (m["split"] == "test")
            & (m["cell_type"] == "normal") & (m["season"] == "DJF") & (m["baseline"] == "anomaly")].iloc[0]
    r2 = 1 - (e ** 2).sum() / ((q["y_true"] - q["y_true"].mean()) ** 2).sum()
    assert row["n"] == len(q)
    assert np.isclose(row["rmse"], np.sqrt((e ** 2).mean())) and np.isclose(row["mae"], e.abs().mean())
    assert np.isclose(row["r2"], r2) and np.isclose(row["bias"], e.mean())
    base = (m["baseline"] == "persistence") & (m["target_set"] == "all_observed")
    tot = m[base & (m["grouping"] == "overall")].set_index(["split", "cell_type"])["n"]
    for grouping in [g for g in GROUPINGS if g != "overall"]:
        s = m[base & (m["grouping"] == grouping)].groupby(["split", "cell_type"])["n"].sum()
        assert s.reindex(tot.index).equals(tot), f"group sizes do not add up for {grouping}"
    assert tot.sum() == len(p)


def wide_normal(m: pd.DataFrame) -> pd.DataFrame:
    w = (m[m["cell_type"] == "normal"].set_index(KEYS + ["baseline"])[["rmse", "mae", "r2", "bias", "n"]]
         .unstack("baseline"))       # keeps only existing groups (and NaN R^2), in the sorted order of m
    w = w.reindex(m[m["cell_type"] == "normal"].set_index(KEYS).index.unique())
    n = w["n"]["persistence"].astype(int).rename("n")
    w = w.drop(columns="n", level=0)
    w.columns = [f"{metric}_{b}" for metric, b in w.columns]
    cols = [f"{metric}_{b}" for metric in ("rmse", "mae", "r2", "bias") for b in BASELINES]
    w = pd.concat([n, w[cols]], axis=1).reset_index()
    return w.drop(columns="cell_type")


def show(m: pd.DataFrame, target_set: str, grouping: str, splits=("val", "test"), cell_type="normal") -> None:
    q = m[(m["target_set"] == target_set) & (m["grouping"] == grouping) & m["split"].isin(splits)
          & (m["cell_type"] == cell_type)]
    keys = ["split"] + GROUPINGS[grouping]
    t = q.pivot_table(index=keys, columns="baseline", values=["rmse", "mae", "r2"], sort=False)
    n = q[q["baseline"] == "persistence"].set_index(keys)["n"]
    t.columns = [f"{a}_{b[:4]}" for a, b in t.columns]
    t.insert(0, "n", n.reindex(t.index))
    print(f"\n[{target_set} | {cell_type} | {grouping}]")
    print(t.round(4).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    bg = pd.read_csv(CELLS, index_col="grid_id")["winter_background"]
    assert len(bg) == N_CELLS

    clim = seasonal_climatology(d, bg)
    check_train_only(d, bg, clim)
    d = d.merge(clim[["grid_id", "doy", "clim", "clim_source"]], on=["grid_id", "doy"], how="left",
                validate="many_to_one")
    assert d["clim"].notna().all()

    p = build_targets(d)
    m = all_metrics(p)
    check_metrics(p, m)

    p.to_csv(OUT / "predictions_t1.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    m.to_csv(OUT / "metrics_t1.csv", index=False, float_format="%.6f")
    wide_normal(m).to_csv(OUT / "summary_normal_t1.csv", index=False, float_format="%.6f")
    clim.to_csv(OUT / "seasonal_climatology_t1.csv", index=False, float_format="%.6f")

    print(f"targets: {len(p):,}  (by split: {p['split'].value_counts().reindex(SPLITS).to_dict()})")
    print("targets by split x cell_type:")
    print(p.groupby(["split", "cell_type"]).size().unstack().reindex(index=SPLITS, columns=CELL_TYPES).to_string())
    print("\nclimatology source of the target dekad (normal cells):")
    print(p[p["cell_type"] == "normal"].groupby("split")["clim_source"].value_counts().unstack(fill_value=0)
          .reindex(SPLITS).to_string())
    print("\nclimatology source, all cell x dekad-of-year (normal cells):",
          clim[clim["cell_type"] == "normal"]["clim_source"].value_counts().to_dict())
    for grouping in ("overall", "season", "elev_band", "season_elev", "input_fill"):
        show(m, "all_observed", grouping)
    show(m, "all_observed", "year", splits=SPLITS)
    for grouping in ("overall", "season", "elev_band"):
        show(m, f"prior_lt_{PRIOR_MAX}", grouping)
    for ct in ("edge", "masked", "water"):
        show(m, "all_observed", "overall", cell_type=ct)
    excl = (p["prior_share"] >= PRIOR_MAX) & (p["cell_type"] == "normal")
    print("\nnormal-cell targets removed by prior_share >= 0.5:")
    print(p[excl].groupby(["split", "season", "elev_band"]).size().unstack(fill_value=0).to_string())
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
