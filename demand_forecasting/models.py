"""Forecasting models behind one interface.

Every model is fitted on a history frame with columns ``date, units, price, promo, ad_spend`` and asked
for a forecast over a ``future`` frame that carries the *planned* price, promotion and advertising
(known in advance, so legitimate inputs). ``predict`` returns ``mean, lo, hi`` (lo/hi are NaN for models
without a prediction interval). Models work on log units, so seasonality is multiplicative and forecasts
cannot go negative.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .features import marketing_features, month_dummies, seasonal_lag_features

ALPHA = 0.20          # 80% prediction intervals
DECAY_GRID = (0.2, 0.4, 0.6, 0.8)


def _frame(mean, lo=None, hi=None, index=None):
    n = len(mean)
    return pd.DataFrame({"mean": np.asarray(mean, float),
                         "lo": np.full(n, np.nan) if lo is None else np.asarray(lo, float),
                         "hi": np.full(n, np.nan) if hi is None else np.asarray(hi, float)}, index=index)


class Forecaster:
    name = "base"
    has_interval = False

    def fit(self, history: pd.DataFrame):
        self.history = history.reset_index(drop=True)
        self.log_y = pd.Series(np.log(self.history["units"].to_numpy(float)), index=pd.DatetimeIndex(self.history["date"]))
        self._fit()
        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        out = self._predict(future.reset_index(drop=True))
        out.index = future.index
        return out


class SeasonalNaive(Forecaster):
    """Same month last year. The benchmark every other model has to beat."""
    name = "Seasonal naive"

    def _fit(self):
        pass

    def _predict(self, future):
        # horizon <= 12: the same month a year earlier is always inside the history
        vals = [self.log_y.get(d - pd.DateOffset(months=12), np.nan) for d in pd.DatetimeIndex(future["date"])]
        return _frame(np.exp(vals))


class ETS(Forecaster):
    """Exponential smoothing: additive error, damped additive trend, additive seasonality on log units."""
    name = "ETS (damped)"
    has_interval = True

    def _fit(self):
        y = self.log_y.copy()
        y.index = pd.DatetimeIndex(y.index, freq="MS")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                                seasonal_periods=12).fit(disp=False)

    def _predict(self, future):
        n = len(future)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = self.res.get_prediction(start=len(self.log_y), end=len(self.log_y) + n - 1).summary_frame(alpha=ALPHA)
        return _frame(np.exp(sf["mean"]), np.exp(sf["pi_lower"]), np.exp(sf["pi_upper"]))


class SARIMA(Forecaster):
    """The 'airline' seasonal ARIMA(1,1,1)(0,1,1)12 on log units."""
    name = "SARIMA"
    has_interval = True

    def _fit(self):
        y = self.log_y.copy()
        y.index = pd.DatetimeIndex(y.index, freq="MS")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)

    def _predict(self, future):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.res.get_forecast(len(future))
            ci = fc.conf_int(alpha=ALPHA)
        return _frame(np.exp(fc.predicted_mean), np.exp(ci.iloc[:, 0]), np.exp(ci.iloc[:, 1]))


class DynamicRegression(Forecaster):
    """Regression with AR(1) errors: trend + month effects (+ price, promotion, advertising adstock).

    With ``use_marketing=False`` only trend and seasonality are used, which isolates what the marketing
    variables add. The adstock decay is chosen on the training data by least squares over a small grid.
    """
    has_interval = True

    def __init__(self, use_marketing: bool = True):
        self.use_marketing = use_marketing
        self.name = "Dynamic regression + marketing" if use_marketing else "Dynamic regression (calendar only)"

    def _design(self, df, decay, n_hist=0):
        X = month_dummies(df["date"])
        X.insert(0, "trend_years", (np.arange(len(df), dtype=float) + n_hist) / 12.0)
        if self.use_marketing:
            X = pd.concat([X, marketing_features(df, decay, self.ad_scale)], axis=1)
        return X

    def _fit(self):
        h = self.history
        self.ad_scale = float(h["ad_spend"].mean())
        best, self.decay = np.inf, DECAY_GRID[0]
        grid = DECAY_GRID if self.use_marketing else (DECAY_GRID[0],)
        for dec in grid:
            X = sm.add_constant(self._design(h, dec).to_numpy(float))
            sse = float(sm.OLS(self.log_y.to_numpy(), X).fit().ssr)
            if sse < best:
                best, self.decay = sse, dec
        self.X_cols = list(self._design(h, self.decay).columns)
        X = self._design(h, self.decay)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(self.log_y.to_numpy(), exog=X.to_numpy(float), order=(1, 0, 0), trend="c").fit(disp=False)

    def _future_X(self, future):
        full = pd.concat([self.history[["date", "price", "promo", "ad_spend"]], future[["date", "price", "promo", "ad_spend"]]],
                         ignore_index=True)
        return self._design(full, self.decay).iloc[len(self.history):]

    def _predict(self, future):
        Xf = self._future_X(future)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.res.get_forecast(len(future), exog=Xf.to_numpy(float))
            ci = fc.conf_int(alpha=ALPHA)
        return _frame(np.exp(fc.predicted_mean), np.exp(ci[:, 0]), np.exp(ci[:, 1]))

    def coefficients(self) -> pd.Series:
        """Coefficient estimates by name (``const``, regressors, ``ar.L1``, ``sigma2``)."""
        names = ["const"] + self.X_cols + ["ar.L1", "sigma2"]
        return pd.Series(np.asarray(self.res.params), index=names)


class BoostedTrees(Forecaster):
    """Gradient boosting on features known at the origin: trend, month, marketing and seasonal lags (<= 12 months ahead)."""
    name = "Gradient boosting"

    def _make(self, df, decay=0.5):
        X = pd.DataFrame({"trend": np.arange(len(df), dtype=float), "month": pd.DatetimeIndex(df["date"]).month.to_numpy()})
        X = pd.concat([X, marketing_features(df, decay, self.ad_scale)], axis=1)
        return X

    def _fit(self):
        h = self.history
        self.ad_scale = float(h["ad_spend"].mean())
        X = pd.concat([self._make(h), seasonal_lag_features(self.log_y, h["date"])], axis=1)
        ok = X["lag12"].notna()
        self.model = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                                               random_state=0).fit(X[ok], self.log_y.to_numpy()[ok.to_numpy()])

    def _predict(self, future):
        full = pd.concat([self.history[["date", "price", "promo", "ad_spend"]], future[["date", "price", "promo", "ad_spend"]]],
                         ignore_index=True)
        X = self._make(full).iloc[len(self.history):].reset_index(drop=True)
        X = pd.concat([X, seasonal_lag_features(self.log_y, future["date"]).reset_index(drop=True)], axis=1)
        return _frame(np.exp(self.model.predict(X)))


def default_models():
    return [SeasonalNaive(), ETS(), SARIMA(), DynamicRegression(use_marketing=False), DynamicRegression(use_marketing=True),
            BoostedTrees()]
