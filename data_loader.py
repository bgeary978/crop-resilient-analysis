"""Sprint 2 - loading and filtering data for the dashboard.

Keeps all the pandas work in one place so app.py only deals with layout,
and so the functions can be tested on their own (see test_sprint2.py).
"""
import glob
import os

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))

# Friendly labels so farmers never see raw column names
WEATHER_METRICS = {
    "meant": "Average temperature (°C)",
    "maxtp": "Highest temperature (°C)",
    "mintp": "Lowest temperature (°C)",
    "rain": "Rainfall (mm)",
    "sun": "Sunshine (hours)",
}

CROP_METRICS = {
    "yield_t_per_ha": "Yield (tonnes per hectare)",
    "yield_vs_trend_pct": "Yield vs normal (%)",
    "area_000ha": "Area grown ('000 hectares)",
    "production_000t": "Production ('000 tonnes)",
}

COMPARE_WEATHER = {
    "summer_rain_mm": "Summer rainfall, Jun-Aug (mm)",
    "spring_rain_mm": "Spring rainfall, Mar-May (mm)",
    "harvest_rain_mm": "Harvest rainfall, Aug-Sep (mm)",
    "grow_rain_mm": "Growing season rainfall, Apr-Sep (mm)",
    "summer_temp": "Summer average temperature (°C)",
    "spring_temp": "Spring average temperature (°C)",
    "grow_mean_temp": "Growing season average temperature (°C)",
    "summer_sun_hrs": "Summer sunshine (hours)",
}


# Readable headings for the processed tables (raw tables keep their original names)
COLUMN_LABELS = {
    "crop": "Crop", "year": "Year", "source": "Source",
    "yield_t_per_ha": "Yield (t/ha)", "yield_vs_trend_pct": "Yield vs normal (%)",
    "area_000ha": "Area ('000 ha)", "production_000t": "Production ('000 t)",
    "grow_mean_temp": "Growing season temp (°C)", "grow_rain_mm": "Growing season rain (mm)",
    "grow_sun_hrs": "Growing season sunshine (hrs)", "annual_rain_mm": "Annual rain (mm)",
    "wet_months": "Very wet months", "hot_months": "Hot months", "frost_months": "Frost months",
    "year_max_temp": "Year's highest temp (°C)", "year_min_temp": "Year's lowest temp (°C)",
    "stations_used": "Weather stations used",
    "spring_rain_mm": "Spring rain (mm)", "summer_rain_mm": "Summer rain (mm)",
    "harvest_rain_mm": "Harvest rain (mm)", "spring_temp": "Spring temp (°C)",
    "summer_temp": "Summer temp (°C)", "summer_sun_hrs": "Summer sunshine (hrs)",
    "dry_summer": "Dry summer", "wet_summer": "Wet summer", "wet_harvest": "Wet harvest",
    "hot_summer": "Hot summer", "cold_spring": "Cold spring", "dull_summer": "Dull summer",
    "low_yield": "Low yield",
    "station_no": "Station no.", "station_name": "Station", "month": "Month",
    "meant": "Average temp (°C)", "maxtp": "Max temp (°C)", "mintp": "Min temp (°C)",
    "mnmax": "Average daily high (°C)", "mnmin": "Average daily low (°C)", "rain": "Rainfall (mm)",
    "gmin": "Grass min temp (°C)", "wdsp": "Average wind speed (knots)",
    "maxgt": "Highest gust (knots)", "sun": "Sunshine (hrs)",
}


def for_display(df):
    """Round numbers, show True/False flags as a tick, and use readable headings."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == bool:
            out[col] = out[col].map({True: "✓", False: ""})
    out = out.round(1)
    return out.rename(columns=COLUMN_LABELS)


def path(*parts):
    return os.path.join(BASE, *parts)


# ---------------------------------------------------------------- raw data
def load_raw_weather():
    """Read the three Met Éireann files as downloaded (no cleaning).

    Only the description lines at the top are skipped so the table has
    proper column headers. Blank values stay blank.
    """
    frames = []
    for file in sorted(glob.glob(path("weather", "*.csv"))):
        with open(file, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        header = next(i for i, l in enumerate(lines)
                      if l.strip().lower().startswith("year") and "month" in l.lower())
        station = next((l.split(":", 1)[1].strip(" ,\t") for l in lines
                        if l.lower().startswith("station name")), "UNKNOWN")
        df = pd.read_csv(file, skiprows=header, dtype=str, keep_default_na=False)
        df.columns = [c.strip() for c in df.columns]
        df.insert(0, "station", station.title())
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_raw_crops(source):
    """Return the crop file exactly as downloaded: 'CSO' or 'FAO'."""
    if source == "CSO":
        return pd.read_csv(path("crops", "aqa04.csv"), encoding="utf-8-sig", dtype=str)
    return pd.read_csv(path("fao", "fao_yield.csv"), encoding="utf-8-sig", dtype=str)


# ---------------------------------------------------------- processed data
def load_weather():
    """Cleaned monthly weather (output of merge_weather.py)."""
    df = pd.read_csv(path("cork_weather_monthly.csv"))
    df["station_name"] = df["station_name"].str.title()
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    return df


def load_crops():
    """Cleaned crop + weather dataset (output of finalize_dataset.py)."""
    df = pd.read_csv(path("crop_weather_final.csv"))
    df["crop"] = df["crop"].str.title()
    return df


# ----------------------------------------------------------------- filters
def filter_table(df, year_range=None, column=None, values=None, search=None):
    """Shared filter used by every table: year range, a category, free text."""
    out = df
    if year_range and "year" in out.columns:
        years = pd.to_numeric(out["year"], errors="coerce")
        out = out[years.between(year_range[0], year_range[1])]
    if column and values:
        out = out[out[column].isin(values)]
    if search:
        text = out.apply(lambda row: " ".join(map(str, row)), axis=1)
        out = out[text.str.contains(search, case=False, regex=False)]
    return out


def weather_series(df, metric, stations, year_range, period="Yearly"):
    """Weather over time, monthly or one value per year per station.

    Rain and sunshine are totalled for the year, temperatures averaged.
    Years with missing months are dropped so totals aren't misleadingly low.
    """
    d = df[df["station_name"].isin(stations) & df["year"].between(*year_range)]
    if period == "Monthly":
        return d[["date", "station_name", metric]].dropna().rename(columns={"date": "x"})

    how = "sum" if metric in ("rain", "sun") else "mean"
    g = d.groupby(["station_name", "year"])[metric]
    yearly = g.agg(how)[g.count() == 12].reset_index()
    return yearly.rename(columns={"year": "x"})


def crop_series(df, metric, crops, year_range):
    d = df[df["crop"].isin(crops) & df["year"].between(*year_range)]
    return d[["crop", "year", metric]].dropna()


def compare_series(df, crop, weather_metric, year_range):
    d = df[(df["crop"] == crop) & df["year"].between(*year_range)]
    return d[["year", "yield_t_per_ha", "yield_vs_trend_pct", weather_metric]].dropna()


# ---------------------------------------------------------------- clusters
# Seasonal weather used to group similar years together
CLUSTER_FEATURES = ["spring_rain_mm", "summer_rain_mm", "harvest_rain_mm",
                    "spring_temp", "summer_temp", "summer_sun_hrs"]
RAIN = ["spring_rain_mm", "summer_rain_mm", "harvest_rain_mm"]
WARMTH = ["spring_temp", "summer_temp", "summer_sun_hrs"]


# Default measures to group years by, per crop, with the farming reason behind each.
# Using only the measures that matter for a crop makes the groups line up with yield
# (barley: the groups explain 22% of yield differences with these two, under 1% with all six).
CROP_FEATURES = {
    "Barley": (["spring_rain_mm", "summer_rain_mm"], "wet springs delay sowing and wet summers hurt grain fill"),
    "Spring Barley": (["spring_rain_mm", "summer_rain_mm"], "wet springs delay sowing and wet summers hurt grain fill"),
    "Winter Barley": (["spring_rain_mm", "summer_rain_mm"], "spring and summer rain decide how well the grain fills"),
    "Wheat": (["summer_rain_mm", "summer_sun_hrs"], "grain fills best in sunny, dry summers"),
    "Winter Wheat": (["summer_rain_mm", "summer_sun_hrs"], "grain fills best in sunny, dry summers"),
    "Oats": (["harvest_rain_mm", "summer_sun_hrs"], "oats suffer from wet harvests and dull summers"),
    "Potatoes": (["spring_temp", "summer_rain_mm"], "warm springs help planting and wet summers bring blight"),
}
SEASON = {"spring": "spring", "summer": "summer", "harvest": "harvest"}
WORDS = {"rain": ("wet", "dry"), "temp": ("warm", "cool"), "sun": ("sunny", "dull")}


def default_features(crop):
    """The measures to cluster a crop on, and why. Falls back to all six."""
    return CROP_FEATURES.get(crop, (CLUSTER_FEATURES, "no crop-specific choice, so all six measures"))


def describe_group(centre):
    """Turn a cluster centre (in standard units) into words like 'Wet spring, dry summer'.

    Each measure more than 0.3 standard deviations from average adds a word;
    the two biggest differences are used.
    """
    picked = []
    for col, z in centre.abs().sort_values(ascending=False).items():
        if z < 0.3 or len(picked) == 2:
            break
        season, kind = col.split("_")[:2]
        high, low = WORDS[kind]
        picked.append((list(SEASON).index(season), season, high if centre[col] > 0 else low))
    picked.sort()
    if not picked:
        return "Near-average"
    if len(picked) == 2 and picked[0][1] == picked[1][1]:  # same season: "Sunny, dry summer"
        name = f"{picked[0][2]}, {picked[1][2]} {picked[0][1]}"
    else:
        name = ", ".join(f"{word} {season}" for _, season, word in picked)
    return name.capitalize()


def explained_share(y, labels):
    """Share of the variation in y that the groups account for (eta squared, 0-1)."""
    y = pd.Series(y).reset_index(drop=True)
    labels = pd.Series(labels).reset_index(drop=True)
    total = ((y - y.mean()) ** 2).sum()
    between = sum(len(g) * (g.mean() - y.mean()) ** 2 for _, g in y.groupby(labels))
    return float(between / total) if total else 0.0


def cluster_years(df, crop, year_range, k=3, features=None):
    """Group years with similar seasonal weather using k-means.

    Weather is scaled first so rainfall (hundreds of mm) doesn't outweigh
    temperature (tens of degrees). Yield is NOT used to make the groups; it is
    only averaged afterwards. Returns one row per year with its group, and a
    summary per group. summary.attrs holds 'explained' (share of yield
    differences the groups account for) and 'silhouette' (how clearly the
    groups separate, -1 to 1).
    """
    features = list(features) if features else default_features(crop)[0]
    d = df[(df["crop"] == crop) & df["year"].between(*year_range)]
    d = d.dropna(subset=features + ["yield_vs_trend_pct"]).copy()
    if len(d) < k * 2:  # too few years to form sensible groups
        return pd.DataFrame(), pd.DataFrame()

    scaled = StandardScaler().fit_transform(d[features])
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
    centres = pd.DataFrame(model.cluster_centers_, columns=features)

    # Number groups from best to worst average yield so colours are consistent
    d["cluster_id"] = model.labels_
    order = d.groupby("cluster_id")["yield_vs_trend_pct"].mean().sort_values(ascending=False).index
    rank = {old: new + 1 for new, old in enumerate(order)}
    d["group_no"] = d["cluster_id"].map(rank)
    names = {rank[c]: f"Group {rank[c]}: {describe_group(centres.loc[c])}" for c in rank}
    d["group"] = d["group_no"].map(names)

    summary = (d.groupby(["group_no", "group"])
                .agg(years=("year", "count"),
                     yield_vs_normal=("yield_vs_trend_pct", "mean"),
                     worst=("yield_vs_trend_pct", "min"),
                     best=("yield_vs_trend_pct", "max"),
                     example_years=("year", lambda y: ", ".join(map(str, sorted(y)[-4:]))))
                .reset_index().sort_values("group_no"))
    summary.attrs["explained"] = explained_share(d["yield_vs_trend_pct"], d["group_no"])
    summary.attrs["silhouette"] = float(silhouette_score(scaled, model.labels_))
    summary.attrs["features"] = features
    return d.sort_values("group_no"), summary
