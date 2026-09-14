"""Check the same fixed pixels as 04; --plot-only supports a plotting environment."""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "qa_seasonality"


def extract():
    import rasterio
    from rasterio.warp import transform

    points = pd.read_csv(ROOT / "dataset" / "qa_points.csv")
    assert points.id.is_unique and np.isfinite(points[["lon", "lat"]]).all().all()
    files = sorted((ROOT / "outputs" / "qa_filtered").glob("*/*.tif"))
    expected = {f"{y}-{m:02d}-{d:02d}" for y in range(2019, 2026)
                for m in range(1, 13) for d in (1, 11, 21)}
    assert {re.search(r"\d{4}-\d{2}-\d{2}", f.name)[0] for f in files} == expected
    assert len(files) == 252
    records = []
    reference = None
    for path in files:
        date = re.search(r"\d{4}-\d{2}-\d{2}", path.name)[0]
        raw_path = ROOT / "raw_10daily" / date[:4] / path.name.replace("_qa.tif", "_raw.tif")
        with rasterio.open(path) as qa, rasterio.open(raw_path) as raw:
            grid = (qa.crs, qa.transform, qa.shape)
            reference = grid if reference is None else reference
            assert grid == reference == (raw.crs, raw.transform, raw.shape)
            assert qa.descriptions[:2] == ("filtered_NDVI", "valid_mask")
            xs, ys = transform("EPSG:4326", qa.crs, points.lon.tolist(), points.lat.tolist())
            coords = list(zip(xs, ys))
            qvalues = list(qa.sample(coords, masked=True))
            rvalues = list(raw.sample(coords, masked=True))
            for point, coord, q, r in zip(points.itertuples(), coords, qvalues, rvalues):
                row, col = qa.index(*coord)
                assert 0 <= row < qa.height and 0 <= col < qa.width
                q = q.astype(float).filled(np.nan)
                r = r.astype(float).filled(np.nan)
                dn, _, _, flag = r
                before = dn * .004 - .08 if np.isfinite(dn) and 0 <= dn <= 250 else np.nan
                expected_valid = (np.isfinite(before) and np.isfinite(flag)
                                  and 0 <= flag < 255 and int(flag) & 170 == 0)
                assert np.isfinite(q[1]), f"Point outside Lombardia: {point.id}"
                assert bool(q[1]) == expected_valid == bool(np.isfinite(q[0]))
                if expected_valid:
                    np.testing.assert_allclose(q[0], before, atol=1e-7)
                records.append(dict(date=date, point_id=point.id, type=point.type,
                                    lon=point.lon, lat=point.lat, row=row, col=col,
                                    raw_ndvi=before, qa_ndvi=q[0], qflag=flag,
                                    valid_mask=q[1], unc=q[2], nobs=q[3]))
    df = pd.DataFrame(records).sort_values(["point_id", "date"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "timeseries.csv", index=False)
    return df


def summarize(df):
    df["date"] = pd.to_datetime(df.date)
    df["month"] = df.date.dt.month
    df["year"] = df.date.dt.year
    monthly = df.groupby(["point_id", "type", "month"]).agg(
        raw_median=("raw_ndvi", "median"), qa_median=("qa_ndvi", "median"),
        qa_q25=("qa_ndvi", lambda s: s.quantile(.25)),
        qa_q75=("qa_ndvi", lambda s: s.quantile(.75)),
        valid=("qa_ndvi", "count"), total=("qa_ndvi", "size")).reset_index()
    monthly.to_csv(OUT / "monthly.csv", index=False)
    annual = []
    for (pid, year), g in df.groupby(["point_id", "year"]):
        summer = g.loc[g.month.isin([6, 7, 8]), "qa_ndvi"]
        winter = g.loc[g.month.isin([12, 1, 2]), "qa_ndvi"]
        annual.append(dict(point_id=pid, year=year, valid=g.qa_ndvi.count(),
                           summer_n=summer.count(), winter_n=winter.count(),
                           summer_median=summer.median(), winter_median=winter.median(),
                           summer_minus_winter=summer.median()-winter.median()))
    pd.DataFrame(annual).to_csv(OUT / "annual.csv", index=False)
    summary = []
    for pid, g in df.groupby("point_id"):
        m = monthly[monthly.point_id == pid].set_index("month")
        missing = g.qa_ndvi.isna()
        runs = missing.groupby((missing != missing.shift()).cumsum()).sum()
        summary.append(dict(point_id=pid, type=g.type.iloc[0], total=len(g),
                            raw_valid=g.raw_ndvi.count(), qa_valid=g.qa_ndvi.count(),
                            retention=g.qa_ndvi.count()/len(g),
                            longest_missing_dekads=int(runs.max()),
                            peak_month=m.qa_median.idxmax(), trough_month=m.qa_median.idxmin(),
                            monthly_amplitude=m.qa_median.max()-m.qa_median.min(),
                            summer_median=g.loc[g.month.isin([6, 7, 8]), "qa_ndvi"].median(),
                            winter_median=g.loc[g.month.isin([12, 1, 2]), "qa_ndvi"].median()))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    return monthly


def plot(df, monthly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(df.groupby("point_id"))
    fig, axes = plt.subplots(len(groups), 2, figsize=(17, 3.2 * len(groups)),
                             gridspec_kw={"width_ratios": [2.5, 1]}, squeeze=False)
    for (pid, g), (left, right) in zip(groups, axes):
        left.plot(g.date, g.raw_ndvi, color="0.7", lw=.9, label="Before QA")
        left.plot(g.date, g.qa_ndvi, color="#16834a", lw=1, marker=".", ms=3, label="After QA")
        rejected = g.raw_ndvi.notna() & g.qa_ndvi.isna()
        left.scatter(g.loc[rejected, "date"], g.loc[rejected, "raw_ndvi"],
                     color="#cc4939", marker="x", s=15, label="Rejected by QA")
        left.set_title(f"{pid}: {g.type.iloc[0]} | retained {g.qa_ndvi.count()}/{len(g)}", loc="left")
        m = monthly[monthly.point_id == pid]
        right.plot(m.month, m.raw_median, color="0.6", label="Before QA median")
        right.plot(m.month, m.qa_median, "o-", color="#16834a", label="After QA median")
        right.fill_between(m.month, m.qa_q25, m.qa_q75, color="#16834a", alpha=.15, label="After QA IQR")
        right.set_xticks(range(1, 13))
        right.set_xlabel("Month (2019-2025 pooled)")
        right.set_title("Monthly cycle; labels = valid / 21")
        for r in m.itertuples():
            right.text(r.month, -.07, str(r.valid), ha="center", fontsize=8)
        for ax in (left, right):
            ax.set_ylim(-.1, 1)
            ax.set_ylabel("NDVI")
            ax.grid(alpha=.2)
        left.legend(loc="upper right", fontsize=8, ncol=3)
    axes[0, 1].legend(fontsize=7)
    fig.suptitle("Fixed-pixel NDVI seasonality after QA | gaps preserved; no smoothing or interpolation")
    fig.tight_layout()
    fig.savefig(OUT / "seasonality.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(OUT / "timeseries.csv") if "--plot-only" in sys.argv else extract()
    monthly = summarize(df)
    if "--extract-only" not in sys.argv:
        plot(df, monthly)
