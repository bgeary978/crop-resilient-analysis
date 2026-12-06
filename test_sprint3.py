"""Sprint 3 tests for the Random Forest model page and the Munster map - run with:
    python -m pytest test_sprint3.py -v
"""
import json

import numpy as np
import pandas as pd
import pytest

import munster as mu
import rf_model as rm


# ---------------------------------------------------------------- Random Forest
def test_split_keeps_whole_years_apart():
    Xtr, ytr, gtr, Xte, yte, gte = rm.split()
    assert set(gtr).isdisjoint(set(gte))
    assert sorted(set(gte)) == [2022, 2023, 2024, 2025]
    assert max(gtr) < min(gte)          # test years are all later than training years


def test_model_uses_settings_chosen_by_cross_validation():
    rf = rm.model()
    assert rf.n_estimators == 300 and rf.max_depth == 3 and rf.min_samples_leaf == 96
    assert rf.max_features == "sqrt" and rf.class_weight == "balanced"


def test_removed_features_are_not_used():
    """winter_sown, mean_temp_c and sunshine_hrs were dropped to reduce overfitting; 12 remain."""
    cols = list(rm.model().feature_names_in_)
    assert len(cols) == 12
    assert not {"winter_sown", "mean_temp_c", "sunshine_hrs"} & set(cols)


def test_results_match_random_forest_report():
    """The rebuilt forest gives the scores in updated_rf_outputs/updated_metrics_summary.csv."""
    s = rm.evaluation()["summary"]
    assert s.loc["Test years (2022-2025)", "accuracy"] == pytest.approx(0.389, abs=0.001)
    assert s.loc["Test years (2022-2025)", "f1"] == pytest.approx(0.303, abs=0.001)
    assert s.loc["Test years (2022-2025)", "auc"] == pytest.approx(0.609, abs=0.001)
    assert s.loc["Training years (2009-2021)", "accuracy"] == pytest.approx(0.726, abs=0.001)
    # CV is within a few points of the report's 0.372: a few near-tied crop-years flip between machines
    assert s.loc["10-fold CV (held-out years)", "accuracy"] == pytest.approx(0.372, abs=0.03)


def test_confusion_matrix_covers_every_test_row():
    e = rm.evaluation()
    assert e["confusion"].sum() == e["test_rows"] == 432


def test_ten_folds_recorded():
    assert len(rm.evaluation()["folds"]) == 10


def test_feature_contributions_add_up_to_100():
    assert rm.evaluation()["importance"]["contribution_pct"].sum() == pytest.approx(100)


def test_classify_returns_probabilities():
    p = rm.classify(rm.typical_season())
    assert list(p) == rm.CLASSES
    assert sum(p.values()) == pytest.approx(1)


def test_cache_gives_same_results(tmp_path, monkeypatch):
    first = rm.evaluation()
    rm.evaluation.cache_clear()
    again = rm.evaluation()            # loaded from rf_data/evaluation_cache.json
    assert np.array_equal(first["confusion"], again["confusion"])
    pd.testing.assert_frame_equal(first["summary"], again["summary"], check_names=False)


# ---------------------------------------------------------------- Munster
@pytest.fixture(scope="module")
def df():
    return mu.load()


def test_six_munster_counties_each_year(df):
    for year in mu.YEARS:
        assert sorted(mu.munster(df, year)["county"]) == mu.COUNTIES


def test_county_figures_add_up_to_state(df):
    """Official county tables, so the 26 counties sum to the State total (unlike suppressed EDs)."""
    for year, cereals in ((2000, 279045), (2010, 273900), (2020, 265482.8)):
        assert df[df.year == year]["cereals_ha"].sum() == pytest.approx(cereals, rel=0.001)


def test_munster_totals(df):
    s = mu.region_stats(df, 2020)
    assert s["name"] == "Munster"
    assert s["cereals_ha"] == pytest.approx(mu.munster(df, 2020)["cereals_ha"].sum())
    assert 0 < s["share_of_state_cereals_pct"] < 100


def test_county_stats_and_change(df):
    cork = mu.region_stats(df, 2020, "Cork")
    assert cork["name"] == "Co. Cork"
    c2010 = df[(df.county == "Cork") & (df.year == 2010)]["cereals_ha"].iloc[0]
    assert cork["cereals_change_pct"] == pytest.approx((cork["cereals_ha"] / c2010 - 1) * 100)


def test_no_change_for_first_census(df):
    assert mu.munster(df, 2000)["cereals_change_pct"].isna().all()


def test_every_county_has_a_shape(df):
    ids = {f["id"] for f in mu.geojson()["features"]}
    assert ids == set(mu.COUNTIES)
    context = {f["id"] for f in mu.context_geojson()["features"]}
    assert ids.isdisjoint(context)


def test_format():
    assert mu.fmt(35422.9, "cereals_ha") == "35,423 ha"
    assert mu.fmt(6.68, "cereal_share_pct") == "6.7%"
    assert mu.fmt(None, "cereals_ha") == "–"


# ---- farm types (k-means on county farming) ----
def test_every_county_gets_a_farm_type(df):
    for year in mu.YEARS:
        d, profile = mu.farm_types(df, year)
        assert len(d) == 26 and d["farm_type"].notna().all()
        assert profile["n"].sum() == 26 and len(profile) == 4
        assert profile.index.is_unique


def test_farm_types_match_known_farming_regions(df):
    d, _ = mu.farm_types(df, 2020)
    kind = dict(zip(d["county"], d["farm_type"]))
    assert kind["Cork"] == kind["Waterford"] == "Dairy"
    assert kind["Wexford"] == "Tillage"
    assert kind["Kerry"] == "Hill & sheep"


def test_farm_types_are_repeatable(df):
    a, _ = mu.farm_types(df, 2010)
    b, _ = mu.farm_types(df, 2010)
    assert a["farm_type"].tolist() == b["farm_type"].tolist()


def test_context_map_names_match_county_data(df):
    counties = set(df["county"])
    assert {mu.context_county(f["id"]) for f in mu.context_geojson()["features"]} <= counties
