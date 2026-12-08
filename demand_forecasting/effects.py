"""Marketing-effect estimation from the dynamic regression, and scenario (incremental units) analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import DynamicRegression

COEF = {"price_elasticity": "log_price", "promo_lift_log": "promo", "ad_effect": "log_adstock"}


def estimate_effects(panel: pd.DataFrame) -> pd.DataFrame:
    """Fit the regression with AR(1) errors to each series and return the marketing coefficients with 95% CIs.

    ``price_elasticity``: % change in units for a 1% price change (log-log coefficient).
    ``promo_lift_log``: extra log-units in a promotion month on top of the price effect (x100 = approx. % lift).
    ``ad_effect``: coefficient on log(1 + adstock / mean spend).
    """
    rows = []
    for sid, d in panel.groupby("series_id", sort=True):
        m = DynamicRegression(use_marketing=True).fit(d.sort_values("date"))
        names = ["const"] + m.X_cols + ["ar.L1", "sigma2"]
        est = pd.Series(np.asarray(m.res.params), index=names)
        ci = pd.DataFrame(np.asarray(m.res.conf_int()), index=names, columns=["lo", "hi"])
        row = {"series_id": sid, "ad_decay": m.decay}
        for out, col in COEF.items():
            row[out] = est[col]
            row[out + "_lo"], row[out + "_hi"] = ci.loc[col, "lo"], ci.loc[col, "hi"]
        rows.append(row)
    return pd.DataFrame(rows)


def recovery_summary(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Compare estimates with the planted truth: correlation, mean error, and share of 95% CIs containing the truth."""
    m = estimates.merge(truth, on="series_id", suffixes=("", "_true"))
    rows = []
    for out in COEF:
        est, tru = m[out], m[out + "_true"] if out + "_true" in m else m[out]
        covered = ((m[out + "_lo"] <= tru) & (tru <= m[out + "_hi"])).mean()
        rows.append({"effect": out, "corr": float(np.corrcoef(est, tru)[0, 1]), "mean_error": float((est - tru).mean()),
                     "mean_abs_error": float((est - tru).abs().mean()), "ci_coverage": float(covered)})
    return pd.DataFrame(rows).set_index("effect")


def scenario_uplift(model: DynamicRegression, plan: pd.DataFrame, baseline: pd.DataFrame, n_draws: int = 4000, seed: int = 0,
                    unit_cost: float | None = None) -> dict:
    """Extra units (and optionally extra gross profit) over the planning horizon from ``plan`` relative to ``baseline``.

    Both are future frames carrying planned price, promotion and advertising. Point forecasts come from the fitted model.
    Uncertainty reflects *coefficient* uncertainty only: draws of the regression coefficients from their estimated sampling
    distribution shift each scenario's log forecast by ``X (beta_draw - beta_hat)`` (the AR error path is common to both
    scenarios). It does not include the forecast error of future noise, nor uncertainty about the adstock decay.
    ``unit_cost`` (per unit, same currency as price) adds gross-profit results: sum of units x (price - unit_cost).
    The interval for units includes uncertainty about the overall sales *level* (trend and seasonal coefficients scale both
    scenarios together); ``pct_ci_*`` is the interval for the uplift as a share of the same draw's baseline, so it isolates
    uncertainty about the promotion effect itself. The raw draws are returned (``draws_uplift``, ``draws_baseline``,
    ``draws_profit``) so portfolio totals can be summed draw by draw.
    """
    Xp, Xb = model._future_X(plan).to_numpy(float), model._future_X(baseline).to_numpy(float)
    f_plan = model.res.get_forecast(len(plan), exog=Xp).predicted_mean
    f_base = model.res.get_forecast(len(baseline), exog=Xb).predicted_mean
    k = Xp.shape[1]
    idx = list(range(1, 1 + k))                   # exog coefficients sit after the intercept in the parameter vector
    cov = np.asarray(model.res.cov_params())[np.ix_(idx, idx)]
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.zeros(k), cov, n_draws)
    U_plan = np.exp(f_plan[None, :] + draws @ Xp.T)
    U_base = np.exp(f_base[None, :] + draws @ Xb.T)
    up = U_plan.sum(1) - U_base.sum(1)
    pct = up / U_base.sum(1) * 100
    point = float(np.exp(f_plan).sum() - np.exp(f_base).sum())
    out = {"baseline_units": float(np.exp(f_base).sum()), "plan_units": float(np.exp(f_plan).sum()), "uplift_units": point,
           "uplift_pct": point / float(np.exp(f_base).sum()) * 100, "ci_low": float(np.percentile(up, 2.5)),
           "ci_high": float(np.percentile(up, 97.5)), "pct_ci_low": float(np.percentile(pct, 2.5)),
           "pct_ci_high": float(np.percentile(pct, 97.5)), "draws_uplift": up, "draws_baseline": U_base.sum(1)}
    if unit_cost is not None:
        mp, mb = plan["price"].to_numpy(float) - unit_cost, baseline["price"].to_numpy(float) - unit_cost
        prof = U_plan @ mp - U_base @ mb
        pt = float(np.exp(f_plan) @ mp - np.exp(f_base) @ mb)
        out.update({"profit_uplift": pt, "profit_ci_low": float(np.percentile(prof, 2.5)),
                    "profit_ci_high": float(np.percentile(prof, 97.5)), "draws_profit": prof})
    return out


def shuffle_marketing(panel: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Placebo: permute price, promotion and spend across months within each series (same marginals, no link to sales)."""
    rng = np.random.default_rng(seed)
    out = panel.copy()
    for sid, idx in panel.groupby("series_id").groups.items():
        perm = rng.permutation(len(idx))
        for col in ("price", "promo", "ad_spend"):
            out.loc[idx, col] = panel.loc[idx, col].to_numpy()[perm]
    return out
