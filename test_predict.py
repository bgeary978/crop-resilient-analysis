"""Sprint 3 prediction tests - run with:  python -m pytest test_predict.py -v

Covers APPG5-66 (validate model accuracy) and APPG5-69 (test prediction output).
"""
import pandas as pd
import pytest

import data_loader as dl
import predict as pr


@pytest.fixture(scope="module")
def crops():
    return dl.load_crops()


@pytest.fixture(scope="module")
def barley_results(crops):
    return pr.backtest(crops, "Barley", test_years=20)


def test_backtest_covers_last_20_years(barley_results):
    assert len(barley_results) == 20
    assert barley_results["year"].is_monotonic_increasing


def test_backtest_never_trains_on_future_years(crops, barley_results):
    """Each test year must be trained only on the years before it."""
    years = pr.crop_data(crops, "Barley")["year"]
    for _, row in barley_results.iterrows():
        assert row["train_years"] == (years < row["year"]).sum()


def test_baseline_error_is_average_size_of_real_swings(barley_results):
    scores = pr.score(barley_results).set_index("model")
    assert scores.loc["Normal year (baseline)", "avg_error"] == pytest.approx(
        barley_results["actual"].abs().mean(), abs=0.01)
    assert scores.loc["Normal year (baseline)", "vs_baseline"] == 0


@pytest.mark.parametrize("name", pr.MODEL_NAMES)
def test_models_are_repeatable(crops, name):
    a = pr.train(crops, "Barley", name).predict(pr.crop_data(crops, "Barley")[pr.FEATURES])
    b = pr.train(crops, "Barley", name).predict(pr.crop_data(crops, "Barley")[pr.FEATURES])
    assert list(a) == list(b)


def test_tree_stays_small(crops):
    tree = pr.train(crops, "Barley", "Decision Tree")
    assert tree.get_depth() <= 2
    assert tree.get_n_leaves() <= 4


def test_unchanged_scenario_uses_typical_weather(crops):
    base = pr.typical_weather(crops, "Barley")
    same = pr.scenario_weather(base)
    assert (same == base).all()


def test_scenario_changes_rain_and_temperature(crops):
    base = pr.typical_weather(crops, "Barley")
    w = pr.scenario_weather(base, rain_pct=-50, temp_change=2, sun_pct=10)
    assert w["summer_rain_mm"] == pytest.approx(base["summer_rain_mm"] * 0.5)
    assert w["summer_temp"] == pytest.approx(base["summer_temp"] + 2)
    assert w["summer_sun_hrs"] == pytest.approx(base["summer_sun_hrs"] * 1.1)


def test_prediction_output_is_usable(crops):
    out = pr.predict_scenario(crops, "Barley", pr.typical_weather(crops, "Barley"))
    assert [o["model"] for o in out] == pr.MODEL_NAMES
    for o in out:
        assert 2 < o["t_per_ha"] < 15            # realistic barley yield
        assert o["error"] > 0                    # every prediction comes with its tested error
        assert o["t_per_ha"] == pytest.approx(o["trend"] * (1 + o["pct"] / 100))


def test_trend_matches_latest_year(crops):
    trend, year = pr.latest_trend(crops, "Barley")
    last = pr.crop_data(crops, "Barley").iloc[-1]
    assert year == last["year"]
    assert trend * (1 + last["yield_vs_trend_pct"] / 100) == pytest.approx(last["yield_t_per_ha"])


def test_explanations_available(crops):
    assert len(pr.linear_weights(crops, "Barley")) == len(pr.FEATURES)
    assert "|---" in pr.tree_rules(crops, "Barley")


def test_plain_rules_read_as_sentences(crops):
    rules = pr.plain_rules(crops, "Barley")
    assert len(rules) >= 2
    assert all(r["when"] and r["seasons"] >= 10 for r in rules)
    assert all("|---" not in r["when"] for r in rules)
