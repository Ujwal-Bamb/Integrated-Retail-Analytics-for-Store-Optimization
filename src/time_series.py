"""Time-series analysis: weekly, monthly, yearly, seasonal, and holiday patterns."""

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from src.config import OUTPUTS_DIR, VIZ_DIR


def run_time_series_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze chain-level weekly, monthly, yearly, and seasonal patterns."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    weekly = (
        df.groupby("Date", as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )
    weekly["Year"] = weekly["Date"].dt.year
    weekly["Month"] = weekly["Date"].dt.month
    weekly["WeekOfYear"] = weekly["Date"].dt.isocalendar().week.astype(int)

    monthly = (
        weekly.groupby(["Year", "Month"], as_index=False)["Weekly_Sales"]
        .agg(Total_Sales="sum", Avg_Weekly_Sales="mean", Weeks="count")
    )
    monthly.to_csv(OUTPUTS_DIR / "time_series_monthly.csv", index=False)

    yearly = (
        weekly.groupby("Year", as_index=False)["Weekly_Sales"]
        .agg(Total_Sales="sum", Avg_Weekly_Sales="mean", Weeks="count")
    )

    # Seasonal decomposition (52-week period on chain weekly series)
    ts_series = weekly.set_index("Date")["Weekly_Sales"]
    decomp = seasonal_decompose(ts_series, model="additive", period=52, extrapolate_trend="period")

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(decomp.observed.index, decomp.observed.values / 1e6, color="#1f77b4")
    axes[0].set_ylabel("Observed ($M)")
    axes[0].set_title("Chain-Wide Weekly Sales Seasonal Decomposition (52-Week Period)")
    axes[1].plot(decomp.trend.index, decomp.trend.values / 1e6, color="#ff7f0e")
    axes[1].set_ylabel("Trend ($M)")
    axes[2].plot(decomp.seasonal.index, decomp.seasonal.values / 1e6, color="#2ca02c")
    axes[2].set_ylabel("Seasonal ($M)")
    axes[3].plot(decomp.resid.index, decomp.resid.values / 1e6, color="#d62728")
    axes[3].set_ylabel("Residual ($M)")
    axes[3].set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "time_series_decomposition.png", dpi=150)
    plt.close(fig)

    # Monthly pattern across years
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for yr, grp in monthly.groupby("Year"):
        ax.plot(grp["Month"], grp["Avg_Weekly_Sales"] / 1e6, marker="o", label=str(yr))
    ax.set_title("Average Chain Weekly Sales by Month and Year")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Weekly Sales ($ Millions)")
    ax.set_xticks(range(1, 13))
    ax.legend(title="Year")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "time_series_monthly_yearly.png", dpi=150)
    plt.close(fig)

    peak_week = weekly.loc[weekly["Weekly_Sales"].idxmax()]
    low_week = weekly.loc[weekly["Weekly_Sales"].idxmin()]
    peak_month = monthly.groupby("Month")["Avg_Weekly_Sales"].mean().idxmax()
    low_month = monthly.groupby("Month")["Avg_Weekly_Sales"].mean().idxmin()

    summary = {
        "total_weeks": int(len(weekly)),
        "peak_week_date": str(peak_week["Date"].date()),
        "peak_week_sales": float(peak_week["Weekly_Sales"]),
        "lowest_week_date": str(low_week["Date"].date()),
        "lowest_week_sales": float(low_week["Weekly_Sales"]),
        "peak_avg_month": int(peak_month),
        "lowest_avg_month": int(low_month),
        "yearly_summary": yearly.to_dict(orient="records"),
        "seasonal_amplitude_dollars": float(decomp.seasonal.max() - decomp.seasonal.min()),
    }

    with open(OUTPUTS_DIR / "time_series_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
