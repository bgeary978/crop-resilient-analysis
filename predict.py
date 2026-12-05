"""Sprint 3 - Predict Crop Performance (APPG5-63).

Two models predict how a crop's yield differs from normal (% vs trend)
from seasonal weather:
  - Linear Regression: one weight per weather measure, easy to explain
  - Decision Tree: if/else rules on the weather, captures thresholds

The target is yield vs trend, not raw yield. Raw yield mostly rises because
farming improves over time, so a model on raw yield would look accurate just
by learning "later years are higher" - nothing to do with weather.

Models are tested by back-testing: train only on years before Y, predict Y,
for each of the last N years. They are compared with a baseline that always
predicts a normal year (0%).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

FEATURES = ["spring_rain_mm", "summer_rain_mm", "harvest_rain_mm",
            "spring_temp", "summer_temp", "summer_sun_hrs"]
TARGET = "yield_vs_trend_pct"

FEATURE_LABELS = {
    "spring_rain_mm": "Spring rain (mm)", "summer_rain_mm": "Summer rain (mm)",
    "harvest_rain_mm": "Harvest rain (mm)", "spring_temp": "Spring temp (°C)",
    "summer_temp": "Summer temp (°C)", "summer_sun_hrs": "Summer sunshine (hrs)",
}

MODEL_NAMES = ["Linear Regression", "Decision Tree"]


def make_model(name):
    """Fresh, untrained model. Small tree settings stop it memorising single years."""
    if name == "Linear Regression":
        # Scaling first makes the weights comparable between rain (mm) and temperature (°C)
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Decision Tree":
        # Only 2 levels and at least 10 years per leaf: with ~60 years of data a deeper
        # tree learns individual years instead of general weather effects
        return DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0)
    raise ValueError(f"Unknown model: {name}")


def crop_data(df, crop):
    """One row per year for a crop, with complete weather and a yield-vs-trend value."""
    d = df[df["crop"] == crop].dropna(subset=FEATURES + [TARGET, "yield_t_per_ha"])
    return d.sort_values("year").reset_index(drop=True)


def backtest(df, crop, test_years=20):
    """Walk forward through the last `test_years` years.

    For each year Y both models are trained on years < Y only, then predict Y.
    Returns one row per test year with the actual value, each model's prediction,
    the baseline (0 = normal year) and how many years each model was trained on.
    """
    d = crop_data(df, crop)
    rows = []
    for year in d["year"].iloc[-test_years:]:
        train, test = d[d["year"] < year], d[d["year"] == year]
        row = {"year": int(year), "actual": float(test[TARGET].iloc[0]),
               "baseline": 0.0, "train_years": len(train)}
        for name in MODEL_NAMES:
            model = make_model(name).fit(train[FEATURES], train[TARGET])
            row[name] = float(model.predict(test[FEATURES])[0])
        rows.append(row)
    return pd.DataFrame(rows)


def score(results):
    """Average error (mean absolute error, % points) per model and the baseline."""
    out = []
    base = (results["actual"] - results["baseline"]).abs().mean()
    for name in ["baseline"] + MODEL_NAMES:
        mae = (results["actual"] - results[name]).abs().mean()
        out.append({"model": "Normal year (baseline)" if name == "baseline" else name,
                    "avg_error": round(mae, 2),
                    "vs_baseline": round((base - mae) / base * 100, 1)})
    return pd.DataFrame(out)


def train(df, crop, name):
    """Train a model on every year available for the crop."""
    d = crop_data(df, crop)
    return make_model(name).fit(d[FEATURES], d[TARGET])


def latest_trend(df, crop):
    """Trend yield (t/ha) for the most recent year.

    yield_vs_trend_pct = (yield / trend - 1) * 100, so trend = yield / (1 + pct/100).
    """
    d = crop_data(df, crop)
    last = d.iloc[-1]
    return float(last["yield_t_per_ha"] / (1 + last[TARGET] / 100)), int(last["year"])


def typical_weather(df, crop, years=10):
    """Average seasonal weather over the most recent years: the starting point for scenarios."""
    d = crop_data(df, crop)
    return d[FEATURES].iloc[-years:].mean()


def scenario_weather(base, rain_pct=0, temp_change=0, sun_pct=0):
    """Apply a what-if change: rain and sunshine in %, temperature in °C."""
    w = base.copy()
    for col in ["spring_rain_mm", "summer_rain_mm", "harvest_rain_mm"]:
        w[col] *= 1 + rain_pct / 100
    for col in ["spring_temp", "summer_temp"]:
        w[col] += temp_change
    w["summer_sun_hrs"] *= 1 + sun_pct / 100
    return w


def predict_scenario(df, crop, weather):
    """Predicted % vs normal and t/ha from each model for one season's weather."""
    trend, year = latest_trend(df, crop)
    errors = score(backtest(df, crop)).set_index("model")["avg_error"]
    X = pd.DataFrame([weather[FEATURES]])
    out = []
    for name in MODEL_NAMES:
        pct = float(train(df, crop, name).predict(X)[0])
        out.append({"model": name, "pct": pct, "t_per_ha": trend * (1 + pct / 100),
                    "error": float(errors[name]), "trend": trend, "trend_year": year})
    return out


def linear_weights(df, crop):
    """Linear Regression weights: % change in yield for a one standard-deviation change."""
    model = train(df, crop, "Linear Regression")
    coefs = model.named_steps["linearregression"].coef_
    return pd.Series(coefs, index=[FEATURE_LABELS[f] for f in FEATURES]).sort_values()


def tree_rules(df, crop):
    """The Decision Tree's if/else rules as text."""
    model = train(df, crop, "Decision Tree")
    return export_text(model, feature_names=[FEATURE_LABELS[f] for f in FEATURES], decimals=1)


def plain_rules(df, crop):
    """The Decision Tree as plain sentences a farmer can read, one per end point.

    e.g. 'Spring rain 312 mm or less and summer rain 304 mm or less: about +3% (a better than normal year)'
    """
    model = train(df, crop, "Decision Tree")
    tree = model.tree_
    names = [FEATURE_LABELS[f] for f in FEATURES]
    rules = []

    def unit(label):
        return label[label.find("(") + 1:label.find(")")] if "(" in label else ""

    def walk(node, conditions):
        if tree.children_left[node] == tree.children_right[node]:  # an end point
            value = float(tree.value[node][0][0])
            n = int(tree.n_node_samples[node])
            verdict = ("a better than normal year" if value >= 2 else
                       "a poorer than normal year" if value <= -2 else "about a normal year")
            rules.append({"when": " and ".join(conditions) or "Any season", "change_pct": value,
                          "verdict": verdict, "seasons": n})
            return
        label = names[tree.feature[node]]
        name = label.split(" (")[0]
        u = unit(label).replace("hrs", " hours").replace("mm", " mm").replace("°C", "°C")
        cut = tree.threshold[node]
        walk(tree.children_left[node], conditions + [f"{name.lower()} {cut:.0f}{u} or less"])
        walk(tree.children_right[node], conditions + [f"{name.lower()} over {cut:.0f}{u}"])

    walk(0, [])
    for r in rules:
        r["when"] = r["when"][0].upper() + r["when"][1:]
    return rules
