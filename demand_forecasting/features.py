"""Feature construction shared by the models: calendar terms, advertising adstock, seasonal lags."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def adstock(spend, decay: float) -> np.ndarray:
    """Geometric carry-over of advertising: a_t = spend_t + decay * a_{t-1}."""
    spend = np.asarray(spend, dtype=float)
    out = np.zeros_like(spend)
    carry = 0.0
    for i, s in enumerate(spend):
        carry = s + decay * carry
        out[i] = carry
    return out


def month_dummies(dates) -> pd.DataFrame:
    """Eleven month indicators (January is the reference level)."""
    m = pd.DatetimeIndex(dates).month
    return pd.DataFrame({f"m{k:02d}": (m == k).astype(float) for k in range(2, 13)})


def marketing_features(df: pd.DataFrame, decay: float, ad_scale: float) -> pd.DataFrame:
    """log relative price, promotion flag and log(1 + adstock / scale). ``df`` holds the whole path
    (history followed by the planned future), so the adstock carries over across the forecast origin."""
    ads = adstock(df["ad_spend"].to_numpy(), decay)
    return pd.DataFrame({"log_price": np.log(df["price"].to_numpy()),
                         "promo": df["promo"].to_numpy(dtype=float),
                         "log_adstock": np.log1p(ads / ad_scale)})


def seasonal_lag_features(log_y: pd.Series, dates) -> pd.DataFrame:
    """Value 12 months earlier and the mean of months 12..23 earlier. Both are known at the origin
    for every horizon up to 12 months, so they can be used without recursive forecasting."""
    dates = pd.DatetimeIndex(dates)
    lag12 = [log_y.get(d - pd.DateOffset(months=12), np.nan) for d in dates]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # early dates have no history to average
        win = [np.nanmean([log_y.get(d - pd.DateOffset(months=k), np.nan) for k in range(12, 24)]) for d in dates]
    return pd.DataFrame({"lag12": lag12, "lag12_23_mean": win})
