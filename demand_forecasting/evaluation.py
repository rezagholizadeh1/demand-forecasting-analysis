"""Out-of-sample evaluation: rolling-origin backtests, accuracy metrics, Diebold-Mariano tests, interval coverage."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .models import ALPHA, default_models


# ------------------------------------------------------------------ metrics
def mase_scale(train_units, season: int = 12) -> float:
    """In-sample mean absolute error of the seasonal naive forecast (the denominator of MASE)."""
    y = np.asarray(train_units, float)
    return float(np.mean(np.abs(y[season:] - y[:-season])))


def smape(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(2 * np.abs(a - f) / (np.abs(a) + np.abs(f))))


def winkler(actual, lo, hi, alpha: float = ALPHA) -> float:
    """Interval score: width plus a penalty (2/alpha times the miss) when the actual falls outside."""
    a, lo, hi = (np.asarray(x, float) for x in (actual, lo, hi))
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - a, 0) + (2 / alpha) * np.maximum(a - hi, 0)))


# ------------------------------------------------------------------ rolling origin
def rolling_origins(n: int, initial: int, horizon: int, step: int):
    """Forecast origins: the training window is rows [0, origin), the test window [origin, origin + horizon)."""
    return list(range(initial, n - horizon + 1, step))


def backtest(panel: pd.DataFrame, model_factory=default_models, initial: int = 48, horizon: int = 12, step: int = 6,
             n_jobs: int = 1) -> pd.DataFrame:
    """Rolling-origin evaluation for every series and model.

    Models are re-fitted from scratch at each origin using only data before it. The future frame given to
    ``predict`` carries the planned price, promotion and advertising for the test window but never the actual units.
    Returns one row per (series, origin, model, horizon step).
    """
    jobs = []
    for sid, d in panel.groupby("series_id", sort=True):
        d = d.sort_values("date").reset_index(drop=True)
        for o in rolling_origins(len(d), initial, horizon, step):
            jobs.append((sid, d, o))

    def run(sid, d, o):
        train, test = d.iloc[:o], d.iloc[o:o + horizon]
        future = test.drop(columns=["units"])
        scale = mase_scale(train["units"])
        out = []
        for m in model_factory():
            fc = m.fit(train).predict(future)
            out.append(pd.DataFrame({"series_id": sid, "origin": o, "model": m.name, "h": np.arange(1, len(test) + 1),
                                     "date": test["date"].to_numpy(), "actual": test["units"].to_numpy(),
                                     "forecast": fc["mean"].to_numpy(), "lo": fc["lo"].to_numpy(), "hi": fc["hi"].to_numpy(),
                                     "scale": scale}))
        return pd.concat(out)

    parts = Parallel(n_jobs=n_jobs)(delayed(run)(*j) for j in jobs)
    res = pd.concat(parts, ignore_index=True)
    res["abs_err"] = (res["forecast"] - res["actual"]).abs()
    res["scaled_err"] = res["abs_err"] / res["scale"]
    return res


# ------------------------------------------------------------------ summaries
def accuracy_table(res: pd.DataFrame) -> pd.DataFrame:
    """Per model: MASE, MAE, RMSE, sMAPE, bias, and 80% interval coverage / Winkler score where intervals exist."""
    rows = []
    for name, g in res.groupby("model", sort=False):
        has_int = g["lo"].notna().all()
        rows.append({"model": name,
                     "MASE": g["scaled_err"].mean(),
                     "MAE": g["abs_err"].mean(),
                     "RMSE": float(np.sqrt(((g["forecast"] - g["actual"]) ** 2).mean())),
                     "sMAPE": smape(g["actual"], g["forecast"]),
                     "bias_%": float(((g["forecast"] - g["actual"]) / g["actual"]).mean() * 100),
                     "coverage_80": float(((g["actual"] >= g["lo"]) & (g["actual"] <= g["hi"])).mean()) if has_int else np.nan,
                     "winkler_80": winkler(g["actual"], g["lo"], g["hi"]) if has_int else np.nan})
    return pd.DataFrame(rows).set_index("model").sort_values("MASE")


def accuracy_by_horizon(res: pd.DataFrame) -> pd.DataFrame:
    return res.pivot_table(index="h", columns="model", values="scaled_err", aggfunc="mean")


def paired_comparison(res: pd.DataFrame, model: str, baseline: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean difference in MASE (model - baseline) over all series/origins, with a series-level cluster bootstrap.

    Windows from the same series overlap and share a data-generating process, so they are not independent;
    resampling whole series respects that. Negative = the model is more accurate.
    """
    d = (res[res["model"] == model].set_index(["series_id", "origin", "h"])["scaled_err"]
         - res[res["model"] == baseline].set_index(["series_id", "origin", "h"])["scaled_err"])
    per_series = d.groupby("series_id").mean()
    rng = np.random.default_rng(seed)
    boots = [per_series.iloc[rng.integers(0, len(per_series), len(per_series))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"model": model, "baseline": baseline, "mean_diff": float(per_series.mean()), "ci_low": float(lo),
            "ci_high": float(hi), "series_better": int((per_series < 0).sum()), "n_series": int(len(per_series))}


def diebold_mariano(actual, f1, f2, h: int = 1, power: int = 1):
    """Diebold-Mariano test of equal accuracy with the Harvey-Leybourne-Newbold small-sample correction.

    Loss is |e|**power. The long-run variance uses Bartlett weights (1 - k/h) on the first h-1 autocovariances, which
    keeps it positive; the plain truncated sum of the original test can turn negative in short samples.
    Returns (statistic, two-sided p-value); a negative statistic means forecast 1 is better.
    """
    a, f1, f2 = (np.asarray(x, float) for x in (actual, f1, f2))
    d = np.abs(a - f1) ** power - np.abs(a - f2) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))
