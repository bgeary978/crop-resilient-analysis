#!/usr/bin/env python3
"""
Rebuild dataset_final.csv and dataset_final_groups.csv.

Inputs (put all in one folder):
  AQA04_20261124T171156.csv   CSO crop area / yield / production
  mly575.csv    Moore Park          (Met Eireann monthly data)
  mly1075.csv   Roches Point
  mly3904.csv   Cork Airport
  mly2275.csv   Valentia Observatory
  mly1609.csv   Ardfert (rain only)

Usage:
    python build_datasets.py --in-dir data --out-dir rebuilt
    python build_datasets.py --in-dir data --out-dir rebuilt --compare-dir folder_with_your_originals

How the columns are built (all verified against your original files):
  rows ........... 9 crops (alphabetical) x 17 years (2009-2025) x 12 months = 1836
  groups file .... the year of each row
  winter_sown .... 1 for winter barley/oats/wheat + oilseed rape, else 0
  yield_class .... crop yield vs its 2008-2025 mean: >+5% High, <-5% Low, else Normal
  mean_temp_c .... monthly mean temp, average of the 4 temperature stations
  sunshine_hrs ... monthly sunshine, Cork Airport
  *_rain_mm ...... season rain: sum per station (a missing month is filled with the
                   mean of the other stations), then average of the 5 rain stations
                   winter=Dec(prev)-Feb, spring=Mar-May, early summer=Jun-Jul,
                   harvest=Aug-Sep, autumn sowing=Oct-Nov (prev year)
  spring/summer_mean_temp_c  Mar-May / Jun-Aug mean of the 4-station monthly mean
  summer_max_temp_c  highest Jun-Aug month of the 4-station average monthly max temp
  winter_min_temp_c  lowest Dec-Feb month of the 4-station average monthly min temp
  summer_sunshine_hrs  Cork Airport Jun-Aug total
  summer_max_gust_kt   highest Jun-Aug month of the 4-station average monthly max gust
  drought_months  BEST FIT (~94%): Apr-Jul months with < 50 mm, counted per
                  temperature station, then the median across the 4 stations
"""
import argparse, io, os
import numpy as np
import pandas as pd

AQA = "AQA04_20261124T171156.csv"
STATIONS = {"moore": "mly575.csv", "roches": "mly1075.csv", "cairport": "mly3904.csv",
            "valentia": "mly2275.csv", "ardfert": "mly1609.csv"}
TEMP_STN = ["moore", "roches", "cairport", "valentia"]
RAIN_STN = ["moore", "roches", "cairport", "valentia", "ardfert"]
YEARS = list(range(2009, 2026))
CROPS = ["Beans and peas", "Oilseed rape", "Potatoes", "Spring barley", "Spring oats",
         "Spring wheat", "Winter barley", "Winter oats", "Winter wheat"]
WINTER_CROPS = {"Winter barley", "Winter oats", "Winter wheat", "Oilseed rape"}
CLASS_BAND = 0.05
COLUMNS = ["winter_sown", "mean_temp_c", "sunshine_hrs", "winter_rain_mm", "spring_rain_mm",
           "early_summer_rain_mm", "harvest_rain_mm", "spring_mean_temp_c", "summer_mean_temp_c",
           "summer_max_temp_c", "winter_min_temp_c", "summer_sunshine_hrs", "drought_months",
           "autumn_sowing_rain_mm", "summer_max_gust_kt", "yield_class"]


def load_station(path):
    """Met Eireann monthly files have a text header; data starts at 'year,month'."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith("year,month"))
    df = pd.read_csv(io.StringIO("\n".join(lines[i:])), skipinitialspace=True)
    df = df.apply(pd.to_numeric, errors="coerce")   # blank cells -> NaN
    df.index = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    return df


def win(s, year, m0, m1):
    """Months m0..m1 of `year` (m <= 0 = previous year: 0=Dec, -1=Nov, -2=Oct)."""
    a = pd.Timestamp(year, 1, 1) + pd.DateOffset(months=m0 - 1)
    b = pd.Timestamp(year, 1, 1) + pd.DateOffset(months=m1 - 1)
    return s[a:b]


def cross_mean(st, names, col):
    """Monthly series averaged across stations (NaN if any station is missing)."""
    return pd.concat([st[n][col] for n in names], axis=1, sort=True).mean(axis=1, skipna=False)


def filled_rain(st):
    """Rain per station; a missing month is filled with the mean of the other stations."""
    r = pd.concat([st[n]["rain"] for n in RAIN_STN], axis=1, keys=RAIN_STN, sort=True)
    out = r.copy()
    for n in RAIN_STN:
        out[n] = r[n].fillna(r.drop(columns=n).mean(axis=1))
    return out


def season_rain(rain, year, m0, m1):
    vals = [win(rain[n], year, m0, m1).sum() for n in RAIN_STN]
    return float(np.mean(vals))


def yield_classes(path):
    a = pd.read_csv(path)
    y = a[a["Statistic Label"] == "Crop Yield per Hectare"].pivot(
        index="Year", columns="Type of Crop", values="VALUE")
    out = {}
    for crop in CROPS:
        s = y[crop]; m = s.loc[2008:2025].mean()
        out[crop] = {yr: "High" if s[yr] > m * (1 + CLASS_BAND)
                     else "Low" if s[yr] < m * (1 - CLASS_BAND) else "Normal" for yr in YEARS}
    return out


def build_year_features(st, rain, year, series):
    t_mean, t_max, t_min, gust = series
    months = [pd.Timestamp(year, m, 1) for m in range(1, 13)]
    monthly = pd.DataFrame({
        "mean_temp_c": [t_mean.get(t, np.nan) for t in months],
        "sunshine_hrs": [st["cairport"]["sun"].get(t, np.nan) for t in months]})
    # drought: per temperature station count Apr-Jul months < 50 mm, then median
    counts = [int((win(rain[n], year, 4, 7) < 50).sum()) for n in TEMP_STN]
    seasonal = {
        "winter_rain_mm": season_rain(rain, year, 0, 2),
        "spring_rain_mm": season_rain(rain, year, 3, 5),
        "early_summer_rain_mm": season_rain(rain, year, 6, 7),
        "harvest_rain_mm": season_rain(rain, year, 8, 9),
        "spring_mean_temp_c": win(t_mean, year, 3, 5).mean(),
        "summer_mean_temp_c": win(t_mean, year, 6, 8).mean(),
        "summer_max_temp_c": win(t_max, year, 6, 8).max(),
        "winter_min_temp_c": win(t_min, year, 0, 2).min(),
        "summer_sunshine_hrs": win(st["cairport"]["sun"], year, 6, 8).sum(min_count=3),
        "drought_months": int(np.median(counts)),
        "autumn_sowing_rain_mm": season_rain(rain, year, -2, -1),
        "summer_max_gust_kt": win(gust, year, 6, 8).max(),
    }
    return monthly, seasonal


def build(in_dir):
    st = {n: load_station(os.path.join(in_dir, f)) for n, f in STATIONS.items()}
    classes = yield_classes(os.path.join(in_dir, AQA))
    series = (cross_mean(st, TEMP_STN, "meant"), cross_mean(st, TEMP_STN, "maxtp"),
              cross_mean(st, TEMP_STN, "mintp"), cross_mean(st, TEMP_STN, "maxgt"))
    rain = filled_rain(st)
    feats = {y: build_year_features(st, rain, y, series) for y in YEARS}
    rows, groups = [], []
    for crop in CROPS:
        for yr in YEARS:
            monthly, seasonal = feats[yr]
            for m in range(12):
                rows.append({"winter_sown": int(crop in WINTER_CROPS),
                             "mean_temp_c": monthly.mean_temp_c[m],
                             "sunshine_hrs": monthly.sunshine_hrs[m],
                             **seasonal, "yield_class": classes[crop][yr]})
                groups.append({"year": yr})
    return pd.DataFrame(rows)[COLUMNS], pd.DataFrame(groups)


def compare(data, grp, cmp_dir):
    orig = pd.read_csv(os.path.join(cmp_dir, "dataset_final.csv"))
    ogrp = pd.read_csv(os.path.join(cmp_dir, "dataset_final_groups.csv"))
    print("\n=== Comparison with your original files ===")
    print("shape match       :", data.shape == orig.shape)
    print("groups identical  :", grp.equals(ogrp))
    print("winter_sown match : %.1f%%" % (100 * (data.winter_sown == orig.winter_sown).mean()))
    print("yield_class match : %.1f%%" % (100 * (data.yield_class == orig.yield_class).mean()))
    for c in COLUMNS[1:15]:
        a, b = data[c].round(3), orig[c]
        print(f"  {c:24s} rows matching: {100*np.isclose(a, b, atol=0.011).mean():5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=".")
    ap.add_argument("--out-dir", default="rebuilt")
    ap.add_argument("--compare-dir", default=None)
    a = ap.parse_args()
    data, grp = build(a.in_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    kw = dict(index=False, lineterminator="\r\n")
    data.round({"mean_temp_c": 3, "sunshine_hrs": 1, "winter_rain_mm": 2, "spring_rain_mm": 2,
                "early_summer_rain_mm": 2, "harvest_rain_mm": 2, "spring_mean_temp_c": 3,
                "summer_mean_temp_c": 3, "summer_max_temp_c": 3, "winter_min_temp_c": 3,
                "summer_sunshine_hrs": 1, "autumn_sowing_rain_mm": 2,
                "summer_max_gust_kt": 2}).to_csv(os.path.join(a.out_dir, "dataset_final.csv"), **kw)
    grp.to_csv(os.path.join(a.out_dir, "dataset_final_groups.csv"), **kw)
    print(f"Wrote {len(data)} rows to {a.out_dir}/")
    if a.compare_dir:
        compare(data, grp, a.compare_dir)


if __name__ == "__main__":
    main()