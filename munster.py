"""Munster county map data (Census of Agriculture 2000, 2010, 2020).

Sources
  - CSO Census of Agriculture county tables, downloaded from data.cso.ie (PxStat):
      AVA32 crop and land areas, AVA28 livestock, AVA24 number of farms,
      AVA34 farm types (2020), AVA30 average age of holder (2020).
    These are official county totals (they add up exactly to the State figures),
    unlike summing Electoral Divisions, where small values are hidden for confidentiality.
  - County boundaries: Ordnance Survey Ireland data via the open
    "click_that_hood" project, merged to the six Munster counties
    (city + county areas joined; North and South Tipperary joined) and simplified.
"""
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
COUNTIES = ["Clare", "Cork", "Kerry", "Limerick", "Tipperary", "Waterford"]
YEARS = [2000, 2010, 2020]

# Measures that can be coloured on the map: key -> (label, unit, decimals)
MEASURES = {
    "cereals_ha": ("Cereal area", "ha", 0),
    "cereal_share_pct": ("Cereals, share of farmed land", "%", 1),
    "cereals_change_pct": ("Cereal area change since previous census", "%", 1),
    "dairy_cows": ("Dairy cows", "", 0),
    "cows_per_100ha": ("Dairy cows per 100 ha farmed", "", 1),
    "dairy_change_pct": ("Dairy cow change since previous census", "%", 1),
    "farms": ("Number of farms", "", 0),
    "avg_farm_ha": ("Average farm size", "ha", 1),
    "grass_share_pct": ("Grassland, share of farmed land", "%", 1),
    "sheep": ("Sheep", "", 0),
}


def load():
    """All 26 counties x census year, with the derived measures added."""
    df = pd.read_csv(os.path.join(BASE, "munster_data", "county_agriculture.csv"))
    df = df.sort_values(["county", "year"])
    for col, base in (("cereals_change_pct", "cereals_ha"), ("dairy_change_pct", "dairy_cows")):
        df[col] = df.groupby("county")[base].pct_change() * 100
    return df.reset_index(drop=True)


def geojson():
    with open(os.path.join(BASE, "munster_data", "munster_counties.geojson")) as f:
        return json.load(f)


def context_geojson():
    """The rest of the Republic of Ireland, drawn in grey around Munster for context."""
    with open(os.path.join(BASE, "munster_data", "ireland_context.geojson")) as f:
        return json.load(f)


def munster(df, year):
    """The six Munster counties for one census year."""
    return df[df["county"].isin(COUNTIES) & (df["year"] == year)].copy()


def totals(df, year, counties):
    """Add up a group of counties (e.g. all of Munster, or the State) and re-derive the ratios."""
    d = df[df["county"].isin(counties)]
    sums = ["farmed_ha", "cereals_ha", "grassland_ha", "dairy_cows", "cattle", "sheep", "farms",
            "cereal_farms", "tillage_farms", "dairy_farms", "beef_farms"]
    now = d[d["year"] == year][sums].sum(min_count=1)
    out = now.to_dict()
    out["cereal_share_pct"] = now["cereals_ha"] / now["farmed_ha"] * 100
    out["grass_share_pct"] = now["grassland_ha"] / now["farmed_ha"] * 100
    out["cows_per_100ha"] = now["dairy_cows"] / now["farmed_ha"] * 100
    out["avg_farm_ha"] = now["farmed_ha"] / now["farms"]
    if year - 10 in YEARS:
        before = d[d["year"] == year - 10][sums].sum(min_count=1)
        out["cereals_change_pct"] = (now["cereals_ha"] / before["cereals_ha"] - 1) * 100
        out["dairy_change_pct"] = (now["dairy_cows"] / before["dairy_cows"] - 1) * 100
    return out


def region_stats(df, year, county=None):
    """Statistics for one county, or for Munster as a whole when county is None.

    Also returns the region's share of the State's cereals and dairy cows.
    """
    all_counties = df["county"].unique()
    state = totals(df, year, all_counties)
    if county is None:
        s = totals(df, year, COUNTIES)
        name = "Munster"
    else:
        row = df[(df["county"] == county) & (df["year"] == year)]
        s = row.iloc[0].to_dict()
        name = f"Co. {county}"
    s["name"] = name
    s["share_of_state_cereals_pct"] = s["cereals_ha"] / state["cereals_ha"] * 100
    s["share_of_state_dairy_pct"] = s["dairy_cows"] / state["dairy_cows"] * 100
    s["state_cereal_share_pct"] = state["cereal_share_pct"]
    s["state_cows_per_100ha"] = state["cows_per_100ha"]
    return s


def fmt(value, key):
    """Format a measure for display, e.g. 35,423 ha or 6.7%."""
    if value is None or pd.isna(value):
        return "–"
    _, unit, decimals = MEASURES.get(key, ("", "", 0))
    text = f"{value:,.{decimals}f}"
    return f"{text}{unit}" if unit == "%" else f"{text} {unit}".strip()


# ------------------------------------------------------------ farm types (k-means)
# How each county farms, per hectare so big and small counties compare fairly
FARM_FEATURES = {
    "cereal_share_pct": "Cereals, % of farmed land",
    "cows_per_100ha": "Dairy cows per 100 ha",
    "beef_per_100ha": "Other cattle per 100 ha",
    "sheep_per_100ha": "Sheep per 100 ha",
    "rough_share_pct": "Rough grazing, % of land",
    "avg_farm_ha": "Average farm size (ha)",
}
# A group is named after the measure where its centre is furthest above average
TYPE_NAMES = {
    "cows_per_100ha": "Dairy",
    "cereal_share_pct": "Tillage",
    "rough_share_pct": "Hill & sheep",
    "sheep_per_100ha": "Hill & sheep",
    "beef_per_100ha": "Beef & cattle",
    "avg_farm_ha": "Large farms",
}
TYPE_COLOURS = {"Dairy": "#1abb9c", "Tillage": "#f5a524", "Beef & cattle": "#3b82f6",
                "Hill & sheep": "#a855f7", "Large farms": "#64748b", "Mixed": "#94a3b8"}
TYPE_ORDER = list(TYPE_COLOURS)


def farm_profile(df, year):
    """All 26 counties for one census year with the per-hectare farm measures."""
    d = df[df["year"] == year].copy()
    d["cereal_share_pct"] = d["cereal_share_pct"].fillna(0)  # tiny cereal areas are suppressed by the CSO
    d["beef_per_100ha"] = (d["cattle"] - d["dairy_cows"]) / d["farmed_ha"] * 100
    d["sheep_per_100ha"] = d["sheep"] / d["farmed_ha"] * 100
    d["rough_share_pct"] = d["rough_grazing_ha"] / d["farmed_ha"] * 100
    return d.dropna(subset=list(FARM_FEATURES)).reset_index(drop=True)


def farm_types(df, year, k=4):
    """Group all 26 counties by how they farm, using k-means.

    Measures are scaled to standard units first so sheep counts don't outweigh
    percentages. Returns one row per county with its 'farm_type', and a profile
    with each type's average measures (real values and standard units).
    profile.attrs['silhouette'] says how clearly the counties separate (-1 to 1).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    d = farm_profile(df, year)
    cols = list(FARM_FEATURES)
    scaled = StandardScaler().fit_transform(d[cols])
    model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(scaled)
    centres = pd.DataFrame(model.cluster_centers_, columns=cols)

    # Name groups after their strongest trait; the most distinctive group picks first
    names, used = {}, set()
    for c in centres.max(axis=1).sort_values(ascending=False).index:
        for col in centres.loc[c].sort_values(ascending=False).index:
            if TYPE_NAMES[col] not in used:
                names[c] = TYPE_NAMES[col]
                break
        else:
            names[c] = "Mixed"
        used.add(names[c])
    d["farm_type"] = [names[c] for c in model.labels_]

    z = pd.DataFrame(scaled, columns=[f"z_{c}" for c in cols])
    d = pd.concat([d, z], axis=1)
    profile = d.groupby("farm_type")[cols + list(z.columns)].mean()
    profile["counties"] = d.groupby("farm_type")["county"].apply(lambda s: ", ".join(sorted(s)))
    profile["n"] = d.groupby("farm_type")["county"].count()
    profile = profile.loc[[t for t in TYPE_ORDER if t in profile.index]]
    profile.attrs["silhouette"] = float(silhouette_score(scaled, model.labels_))
    return d, profile


def context_county(feature_id):
    """County name for a feature of the context map ('Kilkenny County' -> 'Kilkenny', 'Fingal' -> 'Dublin')."""
    if feature_id in ("Dublin City", "Dún Laoghaire-Rathdown", "Fingal", "South Dublin"):
        return "Dublin"
    return feature_id.replace(" County", "").replace(" City", "")
