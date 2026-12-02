"""Random Forest yield-class model (Low / Normal / High) for the dashboard.

Rebuilds Ben's updated model (updated_random_forest.py) with the settings his
GridSearchCV chose over 120 combinations with 10-fold year-grouped cross-validation:
300 trees, max_depth=3, min_samples_leaf=96, max_features="sqrt", class_weight="balanced".
The app retrains it from the data instead of loading the pickled .joblib file, so it
always matches the data and never runs code from a downloaded file.

Data: rf_data/updated_dataset_final.csv (12 weather columns + yield_class) and
      rf_data/updated_dataset_final_groups.csv (the year of each row).
winter_sown, mean_temp_c and sunshine_hrs were removed to reduce overfitting, so the
model has no crop-type input: it predicts from the season's weather alone.
One row = one crop x one year x one month, 2009-2025. Train = 2009-2021, test = 2022-2025.
"""
import hashlib
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "rf_data", "updated_dataset_final.csv")
YEARS = os.path.join(BASE, "rf_data", "updated_dataset_final_groups.csv")
CACHE = os.path.join(BASE, "rf_data", "evaluation_cache.json")

CLASSES = ["Low", "Normal", "High"]
SEED, TEST_YEARS = 42, 4
PARAMS = {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 96, "max_features": "sqrt",
          "class_weight": "balanced", "random_state": SEED}

LABELS = {
    "winter_rain_mm": "Winter rain (mm)",
    "spring_rain_mm": "Spring rain (mm)", "early_summer_rain_mm": "Early-summer rain (mm)",
    "harvest_rain_mm": "Harvest rain (mm)", "spring_mean_temp_c": "Spring average temp (°C)",
    "summer_mean_temp_c": "Summer average temp (°C)", "summer_max_temp_c": "Summer max temp (°C)",
    "winter_min_temp_c": "Winter min temp (°C)", "summer_sunshine_hrs": "Summer sunshine (hrs)",
    "drought_months": "Very dry months", "autumn_sowing_rain_mm": "Autumn sowing rain (mm)",
    "summer_max_gust_kt": "Summer max gust (knots)",
}


def load():
    df = pd.read_csv(DATA)
    years = pd.read_csv(YEARS)["year"].to_numpy()
    X = df.drop(columns=["yield_class"])
    y = df["yield_class"].to_numpy()
    return X, y, years


def split():
    """Train on the early years, test on the last four (never used for tuning)."""
    X, y, years = load()
    test_years = sorted(set(years))[-TEST_YEARS:]
    te = np.isin(years, test_years)
    return X[~te], y[~te], years[~te], X[te], y[te], years[te]


def _auc(y_true, proba, classes):
    """Macro one-vs-rest AUC over the classes present (a single year may lack a class)."""
    aucs = [roc_auc_score(y_true == c, proba[:, i]) for i, c in enumerate(classes)
            if 0 < (y_true == c).sum() < len(y_true)]
    return float(np.mean(aucs)) if aucs else np.nan


def scores(y_true, y_pred, proba, classes):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "auc": _auc(y_true, proba, classes)}


@lru_cache(maxsize=None)
def model():
    """The final forest, trained on 2009-2021 only."""
    Xtr, ytr, *_ = split()
    return RandomForestClassifier(n_jobs=-1, **PARAMS).fit(Xtr, ytr)


@lru_cache(maxsize=None)
def evaluation():
    """Everything the Model page shows.

    The 10-fold CV and permutation importance take about 30 seconds, so the result is
    saved to rf_data/evaluation_cache.json and only recalculated when the data file changes.
    """
    with open(DATA, "rb") as f:          # fingerprint of the data, so a new dataset recalculates
        stamp = hashlib.md5(f.read()).hexdigest()
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            saved = json.load(f)
        if saved.get("data_mtime") == stamp:
            return _from_json(saved)
    result = _evaluate()
    with open(CACHE, "w") as f:
        json.dump(_to_json(result, stamp), f)
    return result


def _to_json(r, stamp):
    return {"data_mtime": stamp, "summary": r["summary"].reset_index().to_dict("records"),
            "baseline_accuracy": r["baseline_accuracy"], "baseline_class": str(r["baseline_class"]),
            "confusion": r["confusion"].tolist(), "folds": r["folds"].to_dict("records"),
            "importance": r["importance"].to_dict("records"), "by_year": r["by_year"].to_dict("records"),
            "test_rows": r["test_rows"], "train_rows": r["train_rows"]}


def _from_json(d):
    return {"summary": pd.DataFrame(d["summary"]).set_index("index"),
            "baseline_accuracy": d["baseline_accuracy"], "baseline_class": d["baseline_class"],
            "confusion": np.array(d["confusion"]), "folds": pd.DataFrame(d["folds"]),
            "importance": pd.DataFrame(d["importance"]), "by_year": pd.DataFrame(d["by_year"]),
            "test_rows": d["test_rows"], "train_rows": d["train_rows"]}


def _evaluate():
    Xtr, ytr, gtr, Xte, yte, gte = split()
    rf = model()
    pred, proba = rf.predict(Xte), rf.predict_proba(Xte)
    baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)

    folds = []
    for k, (i_tr, i_va) in enumerate(GroupKFold(n_splits=10).split(Xtr, ytr, gtr), start=1):
        m = RandomForestClassifier(n_jobs=-1, **PARAMS).fit(Xtr.iloc[i_tr], ytr[i_tr])
        s = scores(ytr[i_va], m.predict(Xtr.iloc[i_va]), m.predict_proba(Xtr.iloc[i_va]), m.classes_)
        s.update(fold=k, held_out=", ".join(map(str, sorted(set(gtr[i_va])))),
                 train_accuracy=accuracy_score(ytr[i_tr], m.predict(Xtr.iloc[i_tr])))
        folds.append(s)
    folds = pd.DataFrame(folds)

    summary = pd.DataFrame({
        "Training years (2009-2021)": scores(ytr, rf.predict(Xtr), rf.predict_proba(Xtr), rf.classes_),
        "10-fold CV (held-out years)": folds[["accuracy", "precision", "recall", "f1", "auc"]].mean(),
        "Test years (2022-2025)": scores(yte, pred, proba, rf.classes_),
    }).T

    perm = permutation_importance(rf, Xte, yte, n_repeats=20, random_state=SEED, scoring="accuracy")
    importance = pd.DataFrame({
        "column": Xtr.columns,
        "label": [LABELS.get(c, c) for c in Xtr.columns],
        "contribution_pct": rf.feature_importances_ * 100,
        "test_drop_pts": perm.importances_mean * 100,
    }).sort_values("contribution_pct", ascending=False)

    test = pd.DataFrame({"year": gte, "correct": pred == yte})
    by_year = test.groupby("year")["correct"].agg(rows="size", correct="sum").reset_index()
    by_year["accuracy"] = by_year["correct"] / by_year["rows"]

    return {
        "summary": summary,
        "baseline_accuracy": accuracy_score(yte, baseline.predict(Xte)),
        "baseline_class": baseline.predict(Xte[:1])[0],
        "confusion": confusion_matrix(yte, pred, labels=CLASSES),
        "folds": folds,
        "importance": importance,
        "by_year": by_year,
        "test_rows": len(yte), "train_rows": len(ytr),
    }


def typical_season():
    """Median of every column over the training years: the starting point for what-if inputs."""
    Xtr, *_ = split()
    return Xtr.median()


def classify(season):
    """Probabilities for Low / Normal / High for one season (a Series of the 12 columns)."""
    rf = model()
    X = pd.DataFrame([season[rf.feature_names_in_]])
    proba = rf.predict_proba(X)[0]
    return {c: float(proba[list(rf.classes_).index(c)]) for c in CLASSES}
