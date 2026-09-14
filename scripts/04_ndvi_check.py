from pathlib import Path
import re

import numpy as np
import pandas as pd
import rasterio


# =========================================================
# 1. Paths
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"

RASTER_DIR = PROJECT_DIR / "raw_10daily"
POINT_CSV = DATASET_DIR / "qa_points.csv"

OUTPUT_CSV = PROJECT_DIR / "outputs" / "qa_fixed_pixel_timeseries.csv"
OUTPUT_FIG = PROJECT_DIR / "outputs" / "qa_fixed_pixel_timeseries.png"


# =========================================================
# 2. Read QA points
# =========================================================

points = pd.read_csv(POINT_CSV)

# qa_points.csv should contain:
# id,type,lon,lat

print(points)


# =========================================================
# 3. Find all NDVI rasters
# =========================================================

files = sorted(RASTER_DIR.glob("*/*.tif"))

print("Number of rasters:", len(files))

if len(files) != 252:
    print("WARNING: expected 252 rasters, found", len(files))

if not files:
    raise SystemExit(f"No .tif files found under {RASTER_DIR}")


# =========================================================
# 4. Extract NDVI
# =========================================================

records = []

for tif in files:

    # Extract YYYY-MM-DD from filename
    match = re.search(r"\d{4}-\d{2}-\d{2}", tif.name)

    if match is None:
        print("Cannot find date:", tif.name)
        continue

    date = pd.to_datetime(match.group())

    with rasterio.open(tif) as src:

        # Band 1 = NDVI
        coords = list(zip(points["lon"], points["lat"]))

        values = list(src.sample(coords, indexes=1))

        for (_, point), value in zip(points.iterrows(), values):

            dn = value[0]

            # Valid NDVI DN = 0-250.
            if np.isfinite(dn) and 0 <= dn <= 250:

                ndvi = dn / 250.0 - 0.08

            else:

                # 251-255 / NoData etc.
                ndvi = np.nan

            records.append({
                "date": date,
                "point_id": point["id"],
                "type": point["type"],
                "lon": point["lon"],
                "lat": point["lat"],
                "raw_dn": dn,
                "ndvi": ndvi
            })


# =========================================================
# 5. Save table
# =========================================================

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(records)

df = df.sort_values(["point_id", "date"])

df.to_csv(OUTPUT_CSV, index=False)

print(df.head())
print("Saved:", OUTPUT_CSV)


# =========================================================
# 6. Plot
# =========================================================

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1500, 700
    margin_left, margin_right, margin_top, margin_bottom = 90, 220, 45, 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    y_min, y_max = -0.1, 1.0
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    dates = df["date"]
    x_min = dates.min().toordinal()
    x_max = dates.max().toordinal()
    x_span = max(1, x_max - x_min)

    def xy(date_value, ndvi_value):
        x = margin_left + (date_value.toordinal() - x_min) / x_span * plot_w
        y = margin_top + (y_max - ndvi_value) / (y_max - y_min) * plot_h
        return x, y

    draw.rectangle(
        [margin_left, margin_top, margin_left + plot_w, margin_top + plot_h],
        outline="black",
    )

    for value in np.arange(0.0, 1.01, 0.2):
        y = xy(dates.min(), value)[1]
        draw.line([(margin_left, y), (margin_left + plot_w, y)], fill="#dddddd")
        draw.text((35, y - 5), f"{value:.1f}", fill="black", font=font)

    for tick in pd.date_range(dates.min(), dates.max(), freq="YS"):
        x = xy(tick, y_min)[0]
        draw.line([(x, margin_top + plot_h), (x, margin_top + plot_h + 5)], fill="black")
        draw.text((x - 15, margin_top + plot_h + 12), str(tick.year), fill="black", font=font)

    draw.text((width // 2 - 120, 15), "NDVI fixed-pixel time series", fill="black", font=font)
    draw.text((width // 2 - 20, height - 30), "Date", fill="black", font=font)
    draw.text((20, margin_top + plot_h // 2), "NDVI", fill="black", font=font)

    for idx, (point_id, group) in enumerate(df.groupby("point_id")):
        color = colors[idx % len(colors)]
        points = [
            xy(row.date, row.ndvi)
            for row in group.itertuples()
            if np.isfinite(row.ndvi)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        legend_y = margin_top + idx * 24
        draw.line([(width - margin_right + 25, legend_y + 7), (width - margin_right + 70, legend_y + 7)], fill=color, width=3)
        draw.text((width - margin_right + 80, legend_y), str(point_id), fill="black", font=font)

    image.save(OUTPUT_FIG)
    print("matplotlib is not installed; saved fallback plot:", OUTPUT_FIG)
    raise SystemExit(0)

plt.figure(figsize=(15, 7))

for point_id, group in df.groupby("point_id"):

    plt.plot(
        group["date"],
        group["ndvi"],
        label=point_id,
        linewidth=1
    )

plt.xlabel("Date")
plt.ylabel("NDVI")
plt.ylim(-0.1, 1.0)

plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_FIG, dpi=200)

plt.show()
