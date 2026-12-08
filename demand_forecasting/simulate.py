"""Synthetic monthly panel of product-category sales with planted structure.

Each category has its own trend, seasonal pattern, price elasticity, promotion lift and advertising
effect, plus AR(1) noise. One category suffers a demand shock. The planted parameters are returned
so estimates can be checked against the truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import adstock

TRUE_DECAY = 0.5
AD_SCALE = 100.0


def simulate_panel(n_series: int = 10, n_months: int = 108, seed: int = 21, start: str = "2015-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_months, freq="MS")
    t = np.arange(n_months)
    month = dates.month.to_numpy()
    rows, truth = [], []
    for s in range(n_series):
        sid = f"cat_{s + 1:02d}"
        base = rng.uniform(7.2, 8.6)                      # log units
        growth = rng.uniform(-0.001, 0.006)
        amp1, amp2 = rng.uniform(0.04, 0.18), rng.uniform(0.0, 0.05)
        ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
        season = amp1 * np.sin(2 * np.pi * month / 12 + ph1) + amp2 * np.sin(4 * np.pi * month / 12 + ph2)
        elasticity = -rng.uniform(0.8, 2.2)
        lift = rng.uniform(0.08, 0.25)                    # log lift of a promotion month
        ad_eff = rng.uniform(0.03, 0.10)
        # planned marketing inputs (known in advance)
        lp = np.zeros(n_months)                           # list price moves around a level (mean-reverting)
        for i in range(1, n_months):
            lp[i] = 0.85 * lp[i - 1] + rng.normal(0, 0.035)
        list_price = 10 * np.exp(lp)
        promo = (rng.random(n_months) < np.where(np.isin(month, [3, 6, 11, 12]), 0.45, 0.12)).astype(float)
        price = list_price * np.where(promo == 1, rng.uniform(0.80, 0.95, n_months), 1.0)   # variable discount depth
        ad_spend = rng.lognormal(np.log(100), 0.45, n_months) * (1 + 0.3 * np.isin(month, [10, 11, 12]))
        ads = adstock(ad_spend, TRUE_DECAY)
        rel_price = np.log(price / 10)
        e = np.zeros(n_months)
        for i in range(1, n_months):
            e[i] = 0.5 * e[i - 1] + rng.normal(0, 0.045)
        log_y = (base + growth * t + season + elasticity * rel_price + lift * promo
                 + ad_eff * np.log1p(ads / AD_SCALE) + e)
        shock = s == 3
        if shock:                                         # a supply disruption: sharp drop, slow recovery
            k0 = int(0.62 * n_months)
            drop = -0.35 * np.exp(-np.arange(n_months - k0) / 5.0)
            log_y[k0:] += drop
        units = np.round(np.exp(log_y)).astype(int)
        rows.append(pd.DataFrame({"series_id": sid, "date": dates, "units": units, "price": price.round(3),
                                  "promo": promo.astype(int), "ad_spend": ad_spend.round(1)}))
        truth.append({"series_id": sid, "price_elasticity": elasticity, "promo_lift_log": lift,
                      "ad_effect": ad_eff, "ad_decay": TRUE_DECAY, "growth_per_month": growth,
                      "has_shock": shock})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(truth)
