"""Plot helpers for the notebooks (matplotlib / seaborn only)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {"primary": "#2F5D8A", "accent": "#D1603D", "grey": "#8A8F98", "light": "#DCE3EA", "green": "#4C8C6B"}
MODEL_COLORS = {"Seasonal naive": "#8A8F98", "ETS (damped)": "#9C7BB5", "SARIMA": "#C9A227",
                "Dynamic regression (calendar only)": "#7FA7C9", "Dynamic regression + marketing": "#2F5D8A",
                "Gradient boosting": "#D1603D"}


def style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 12})


def panel_overview(panel: pd.DataFrame, ncols: int = 5):
    ids = sorted(panel["series_id"].unique())
    nrows = int(np.ceil(len(ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.3 * nrows), sharex=True, squeeze=False)
    for ax, sid in zip(axes.ravel(), ids):
        d = panel[panel["series_id"] == sid]
        ax.plot(d["date"], d["units"], color=PALETTE["primary"], lw=1.2)
        p = d[d["promo"] == 1]
        ax.scatter(p["date"], p["units"], color=PALETTE["accent"], s=9, zorder=3)
        ax.set_title(sid, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(ids):]:
        ax.axis("off")
    fig.suptitle("Monthly units by category (orange = promotion month)", y=1.0, fontweight="bold")
    fig.tight_layout()
    return fig


def origins_schematic(n: int, initial: int, horizon: int, step: int):
    origins = list(range(initial, n - horizon + 1, step))
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(origins) + 1.4))
    for i, o in enumerate(origins):
        ax.barh(i, o, color=PALETTE["light"], height=0.6)
        ax.barh(i, horizon, left=o, color=PALETTE["accent"], height=0.6)
    ax.set_yticks(range(len(origins)), [f"origin {o}" for o in origins])
    ax.invert_yaxis()
    ax.set_xlabel("month index (grey = training window, orange = test window)")
    ax.grid(False)
    fig.tight_layout()
    return fig


def accuracy_by_horizon_plot(tab: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name in tab.columns:
        ax.plot(tab.index, tab[name], marker="o", ms=3.5, lw=2 if "marketing" in name else 1.4,
                color=MODEL_COLORS.get(name), label=name)
    ax.set_xlabel("forecast horizon (months)")
    ax.set_ylabel("MASE (1 = seasonal-naive in-sample error)")
    ax.set_xticks(range(1, int(tab.index.max()) + 1))
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Accuracy by forecast horizon")
    fig.tight_layout()
    return fig


def paired_forest(rows: pd.DataFrame, title: str):
    d = rows.sort_values("mean_diff", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.6))
    y = np.arange(len(d))
    cols = [PALETTE["green"] if h < 0 else PALETTE["accent"] for h in d["ci_high"]]
    ax.hlines(y, d["ci_low"], d["ci_high"], color=cols, lw=3)
    ax.scatter(d["mean_diff"], y, color="black", zorder=3, s=22)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [f"{m}   ({b}/{n} series better)" for m, b, n in zip(d["model"], d["series_better"], d["n_series"])], fontsize=9)
    ax.set_xlabel("change in MASE vs. baseline (negative = more accurate); 95% series-bootstrap CI")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def forecast_panel(history: pd.DataFrame, test: pd.DataFrame, forecasts: dict, title: str):
    """History tail, actual test values, and each model's forecast (with 80% band where available)."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    h = history.iloc[-30:]
    ax.plot(h["date"], h["units"], color="black", lw=1.4, label="history")
    ax.plot(test["date"], test["units"], color="black", lw=1.4, ls="--", label="actual")
    for name, fc in forecasts.items():
        c = MODEL_COLORS.get(name)
        ax.plot(test["date"], fc["mean"], color=c, lw=2, label=name)
        if fc["lo"].notna().all():
            ax.fill_between(test["date"], fc["lo"], fc["hi"], color=c, alpha=0.15)
    ax.set_title(title)
    ax.set_ylabel("units")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def placebo_plot(tab: pd.DataFrame):
    """tab: rows = scenario ('real marketing inputs', 'shuffled'), columns = model, values = MASE."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    tab.plot.bar(ax=ax, color=[MODEL_COLORS.get(c) for c in tab.columns], rot=0, width=0.7)
    ax.set_ylabel("MASE")
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Placebo test: do the marketing inputs help only when they are real?")
    fig.tight_layout()
    return fig


def recovery_plot(estimates: pd.DataFrame, truth: pd.DataFrame):
    m = estimates.merge(truth, on="series_id", suffixes=("", "_true"))
    spec = [("price_elasticity", "Price elasticity"), ("promo_lift_log", "Promotion lift (log units)"), ("ad_effect", "Advertising effect")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))
    for ax, (col, lab) in zip(axes, spec):
        t, e = m[col + "_true"], m[col]
        ax.errorbar(t, e, yerr=[e - m[col + "_lo"], m[col + "_hi"] - e], fmt="o", color=PALETTE["primary"], ecolor=PALETTE["light"],
                    capsize=2, ms=5)
        lim = [min(t.min(), e.min()) - 0.1 * abs(t.min()), max(t.max(), e.max()) + 0.1 * abs(t.max())]
        ax.plot(lim, lim, color=PALETTE["accent"], lw=1.3)
        ax.set_xlabel("planted value")
        ax.set_ylabel("estimate (95% CI)")
        ax.set_title(lab)
    fig.tight_layout()
    return fig


def scenario_plot(rows: pd.DataFrame):
    """Uplift in % of the no-promotion baseline with 95% intervals (coefficient uncertainty only)."""
    d = rows.sort_values("uplift_pct").reset_index(drop=True)
    lo, hi = d["pct_ci_low"], d["pct_ci_high"]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.barh(y, d["uplift_pct"], color=PALETTE["primary"], height=0.6, alpha=0.9)
    ax.hlines(y, lo, hi, color="black", lw=1.4)
    ax.set_yticks(y, d["series_id"])
    ax.set_xlabel("extra units vs. no promotions, % of baseline (12 months); bars = 95% interval")
    ax.set_title("Incremental volume of the planned promotion calendar")
    fig.tight_layout()
    return fig
