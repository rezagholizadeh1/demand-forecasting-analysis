import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demand_forecasting import (DynamicRegression, SeasonalNaive, adstock, backtest, diebold_mariano, mase_scale,  # noqa: E402
                                paired_comparison, rolling_origins, simulate_panel, smape, winkler)
from demand_forecasting.effects import estimate_effects, recovery_summary, scenario_uplift, shuffle_marketing  # noqa: E402
from demand_forecasting.models import Forecaster  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return simulate_panel(n_series=4, n_months=96, seed=5)


def planned_future(d, promo=False):
    fut = pd.DataFrame({"date": pd.date_range(d["date"].max() + pd.DateOffset(months=1), periods=12, freq="MS")})
    base_price = d.iloc[-12:].query("promo == 0")["price"].mean()
    fut["price"], fut["ad_spend"], fut["promo"] = base_price, d["ad_spend"].mean(), 0
    if promo:
        on = fut["date"].dt.month.isin([3, 6, 11, 12])
        fut.loc[on, "promo"] = 1
        fut.loc[on, "price"] = base_price * 0.88
    return fut


# ------------------------------------------------------------------ building blocks
def test_adstock_by_hand():
    assert np.allclose(adstock([10, 0, 0, 20], 0.5), [10, 5, 2.5, 21.25])


def test_simulator_is_seeded_and_positive():
    a, ta = simulate_panel(n_series=3, n_months=60, seed=1)
    b, _ = simulate_panel(n_series=3, n_months=60, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert (a["units"] > 0).all() and len(a) == 180 and len(ta) == 3
    assert (ta["price_elasticity"] < 0).all() and (ta["promo_lift_log"] > 0).all()


def test_metrics_by_hand():
    assert mase_scale([10, 12, 11, 13, 14, 20], season=2) == pytest.approx(np.mean([1, 1, 3, 7]))
    assert smape([100], [50]) == pytest.approx(2 * 50 / 150)
    # actual 12 above the upper bound 10 with alpha 0.2: width 4 + (2/0.2)*2 = 24
    assert winkler([12], [6], [10], alpha=0.2) == pytest.approx(4 + 10 * 2)
    assert winkler([8], [6], [10]) == pytest.approx(4)


def test_rolling_origins():
    assert rolling_origins(n=108, initial=48, horizon=12, step=6) == list(range(48, 97, 6))
    assert rolling_origins(n=60, initial=48, horizon=12, step=6) == [48]


def test_seasonal_naive_is_same_month_last_year(data):
    panel, _ = data
    d = panel[panel["series_id"] == "cat_01"].reset_index(drop=True)
    fc = SeasonalNaive().fit(d.iloc[:60]).predict(d.iloc[60:72].drop(columns="units"))
    assert np.allclose(fc["mean"].to_numpy(), d["units"].iloc[48:60].to_numpy())


def test_diebold_mariano_behaviour():
    rng = np.random.default_rng(0)
    actual = rng.normal(100, 10, 200)
    good = actual + rng.normal(0, 1, 200)
    bad = actual + rng.normal(0, 8, 200)
    stat, p = diebold_mariano(actual, good, bad)
    assert stat < 0 and p < 0.001                         # forecast 1 clearly better
    stat2, p2 = diebold_mariano(actual, good, good + rng.normal(0, 1, 200) * 0.0 + 1e-9 * rng.normal(size=200))
    assert np.isnan(p2) or p2 > 0.05                      # essentially the same forecast
    a, b = actual + rng.normal(0, 5, 200), actual + rng.normal(0, 5, 200)
    assert diebold_mariano(actual, a, b)[1] > 0.01        # equally accurate on average


def test_paired_comparison_sign_and_counts():
    rows = []
    for s in range(6):
        for o in (0, 1):
            for h in (1, 2):
                rows += [{"series_id": f"s{s}", "origin": o, "h": h, "model": "A", "scaled_err": 0.5 + 0.01 * s},
                         {"series_id": f"s{s}", "origin": o, "h": h, "model": "B", "scaled_err": 1.0 + 0.01 * s}]
    out = paired_comparison(pd.DataFrame(rows), "A", "B")
    assert out["mean_diff"] == pytest.approx(-0.5) and out["series_better"] == 6 and out["ci_high"] < 0


# ------------------------------------------------------------------ no leakage
class Probe(Forecaster):
    """Records what the evaluation hands to a model, and forecasts a constant."""
    name = "probe"
    seen = []

    def _fit(self):
        pass

    def _predict(self, future):
        Probe.seen.append((self.history["date"].max(), future["date"].min(), "units" in future.columns, len(self.history)))
        return pd.DataFrame({"mean": np.ones(len(future)), "lo": np.nan, "hi": np.nan})


def test_backtest_never_shows_the_future(data):
    panel, _ = data
    Probe.seen = []
    res = backtest(panel, model_factory=lambda: [Probe()], initial=48, horizon=12, step=12)
    assert Probe.seen
    for last_train, first_test, has_units, n_train in Probe.seen:
        assert last_train < first_test and not has_units
    assert sorted({n for *_, n in Probe.seen}) == [48, 60, 72, 84]
    assert len(res) == 4 * 4 * 12


# ------------------------------------------------------------------ models
def test_dynamic_regression_outputs(data):
    panel, _ = data
    d = panel[panel["series_id"] == "cat_02"].reset_index(drop=True)
    fut = planned_future(d, promo=True)
    for use in (True, False):
        fc = DynamicRegression(use_marketing=use).fit(d).predict(fut)
        assert len(fc) == 12 and (fc["mean"] > 0).all()
        assert ((fc["lo"] < fc["mean"]) & (fc["mean"] < fc["hi"])).all()


def test_effects_are_recovered(data):
    panel, truth = data
    est = estimate_effects(panel)
    rec = recovery_summary(est, truth)
    assert rec.loc["promo_lift_log", "mean_abs_error"] < 0.06
    assert rec.loc["price_elasticity", "corr"] > 0.8
    assert (est["price_elasticity"] < 0).all()


def test_scenario_uplift(data):
    panel, _ = data
    d = panel[panel["series_id"] == "cat_02"].reset_index(drop=True)
    m = DynamicRegression().fit(d)
    none, plan = planned_future(d), planned_future(d, promo=True)
    same = scenario_uplift(m, none, none, n_draws=200)
    assert same["uplift_units"] == pytest.approx(0, abs=1e-6) and same["ci_low"] == pytest.approx(0, abs=1e-6)
    up = scenario_uplift(m, plan, none, n_draws=500)
    assert up["uplift_units"] > 0 and up["ci_low"] < up["uplift_units"] < up["ci_high"]
    assert up["pct_ci_low"] < up["uplift_pct"] < up["pct_ci_high"]
    assert up["pct_ci_high"] - up["pct_ci_low"] < (up["ci_high"] - up["ci_low"]) / up["baseline_units"] * 100   # level uncertainty removed
    # profit: with a unit cost above the discounted price every extra unit loses money
    loss = scenario_uplift(m, plan, none, n_draws=200, unit_cost=none["price"].iloc[0] * 2)
    assert loss["profit_uplift"] < 0 < loss["uplift_units"]
    gain = scenario_uplift(m, plan, none, n_draws=200, unit_cost=none["price"].iloc[0] * 0.3)
    assert gain["profit_uplift"] > 0


def test_placebo_shuffle_keeps_marginals_breaks_link(data):
    panel, _ = data
    sh = shuffle_marketing(panel, seed=1)
    for sid, g in panel.groupby("series_id"):
        s = sh[sh["series_id"] == sid]
        assert sorted(s["promo"]) == sorted(g["promo"]) and np.allclose(sorted(s["price"]), sorted(g["price"]))
        assert (s["units"].to_numpy() == g["units"].to_numpy()).all()
    real = np.mean([np.corrcoef(g["promo"], np.log(g["units"]))[0, 1] for _, g in panel.groupby("series_id")])
    fake = np.mean([np.corrcoef(g["promo"], np.log(g["units"]))[0, 1] for _, g in sh.groupby("series_id")])
    assert real > 0.15 and abs(fake) < real


def test_marketing_information_helps_end_to_end(data):
    panel, _ = data
    models = lambda: [DynamicRegression(use_marketing=False), DynamicRegression(use_marketing=True)]
    res = backtest(panel, model_factory=models, initial=60, horizon=12, step=12)
    out = paired_comparison(res, "Dynamic regression + marketing", "Dynamic regression (calendar only)")
    assert out["mean_diff"] < 0 and out["series_better"] >= 3
