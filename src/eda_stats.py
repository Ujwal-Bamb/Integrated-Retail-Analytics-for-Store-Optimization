"""Exploratory data analysis summaries, visualizations, and statistical hypothesis tests."""

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import OUTPUTS_DIR, VIZ_DIR

sns.set_theme(style="whitegrid", palette="viridis")


def compute_eda_summaries(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core descriptive statistics and grouped summaries."""
    store_week = (
        df.groupby(["Store", "Date", "Type", "Size", "IsHoliday", "Holiday_Name"], as_index=False)[
            "Weekly_Sales"
        ].sum()
    )
    store_summary = (
        store_week.groupby(["Store", "Type", "Size"], as_index=False)["Weekly_Sales"]
        .agg(["sum", "mean", "median", "std"])
        .reset_index()
        .rename(columns={"sum": "Total_Sales", "mean": "Avg_Weekly_Sales", "median": "Median_Weekly_Sales", "std": "Std_Weekly_Sales"})
    )
    type_summary = (
        store_week.groupby("Type", as_index=False)["Weekly_Sales"]
        .agg(["count", "mean", "median", "std", "sum"])
        .reset_index()
    )
    dept_summary = (
        df.groupby("Dept", as_index=False)["Weekly_Sales"]
        .agg(["count", "mean", "median", "sum"])
        .reset_index()
        .sort_values("sum", ascending=False)
    )
    holiday_summary = (
        store_week.groupby("Holiday_Name", as_index=False)["Weekly_Sales"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    summaries = {
        "total_records": int(len(df)),
        "total_stores": int(df["Store"].nunique()),
        "total_departments": int(df["Dept"].nunique()),
        "date_min": str(df["Date"].min().date()),
        "date_max": str(df["Date"].max().date()),
        "total_revenue": float(df["Weekly_Sales"].sum()),
        "mean_dept_weekly_sales": float(df["Weekly_Sales"].mean()),
        "median_dept_weekly_sales": float(df["Weekly_Sales"].median()),
        "mean_store_weekly_sales": float(store_week["Weekly_Sales"].mean()),
        "top_5_stores": store_summary.sort_values("Total_Sales", ascending=False)
        .head(5)[["Store", "Type", "Size", "Total_Sales", "Avg_Weekly_Sales"]]
        .to_dict(orient="records"),
        "bottom_5_stores": store_summary.sort_values("Total_Sales", ascending=True)
        .head(5)[["Store", "Type", "Size", "Total_Sales", "Avg_Weekly_Sales"]]
        .to_dict(orient="records"),
        "store_type_summary": type_summary.to_dict(orient="records"),
        "top_10_depts": dept_summary.head(10).to_dict(orient="records"),
        "holiday_summary": holiday_summary.to_dict(orient="records"),
    }
    return summaries


def run_hypothesis_tests(df: pd.DataFrame) -> Dict[str, Any]:
    """Run three formal statistical hypothesis tests on the retail dataset."""
    store_week = (
        df.groupby(["Store", "Date", "Type", "Size", "IsHoliday"], as_index=False)["Weekly_Sales"]
        .sum()
    )

    # H1: Holiday weeks vs Non-Holiday weeks (Store-week level)
    hol = store_week.loc[store_week["IsHoliday"] == 1, "Weekly_Sales"]
    non_hol = store_week.loc[store_week["IsHoliday"] == 0, "Weekly_Sales"]
    u_stat_1, p_val_u_1 = stats.mannwhitneyu(hol, non_hol, alternative="two-sided")
    t_stat_1, p_val_t_1 = stats.ttest_ind(hol, non_hol, equal_var=False)

    # H2: Store Types A, B, C have different weekly sales distributions
    grp_a = store_week.loc[store_week["Type"] == "A", "Weekly_Sales"]
    grp_b = store_week.loc[store_week["Type"] == "B", "Weekly_Sales"]
    grp_c = store_week.loc[store_week["Type"] == "C", "Weekly_Sales"]
    h_stat_2, p_val_kw_2 = stats.kruskal(grp_a, grp_b, grp_c)
    f_stat_2, p_val_anova_2 = stats.f_oneway(grp_a, grp_b, grp_c)

    # H3: Store Size is correlated with Average Store Weekly Sales
    store_agg = store_week.groupby(["Store", "Size"], as_index=False)["Weekly_Sales"].mean()
    pearson_r, p_val_pearson = stats.pearsonr(store_agg["Size"], store_agg["Weekly_Sales"])
    spearman_r, p_val_spearman = stats.spearmanr(store_agg["Size"], store_agg["Weekly_Sales"])

    results = {
        "hypothesis_1_holiday_vs_nonholiday": {
            "null_hypothesis": "Store weekly sales have the same distribution in holiday and non-holiday weeks.",
            "alt_hypothesis": "Store weekly sales differ between holiday and non-holiday weeks.",
            "holiday_mean": float(hol.mean()),
            "holiday_median": float(hol.median()),
            "non_holiday_mean": float(non_hol.mean()),
            "non_holiday_median": float(non_hol.median()),
            "mann_whitney_u": float(u_stat_1),
            "mann_whitney_p": float(p_val_u_1),
            "welch_t_stat": float(t_stat_1),
            "welch_t_p": float(p_val_t_1),
            "reject_null_at_0_05": bool(p_val_u_1 < 0.05),
        },
        "hypothesis_2_store_type_sales": {
            "null_hypothesis": "Store Types A, B, and C have the same weekly sales distribution.",
            "alt_hypothesis": "At least one Store Type differs in weekly sales distribution.",
            "mean_A": float(grp_a.mean()),
            "mean_B": float(grp_b.mean()),
            "mean_C": float(grp_c.mean()),
            "kruskal_h_stat": float(h_stat_2),
            "kruskal_p": float(p_val_kw_2),
            "anova_f_stat": float(f_stat_2),
            "anova_p": float(p_val_anova_2),
            "reject_null_at_0_05": bool(p_val_kw_2 < 0.05),
        },
        "hypothesis_3_size_vs_sales": {
            "null_hypothesis": "There is no correlation between store size and average weekly sales.",
            "alt_hypothesis": "Store size is significantly correlated with average weekly sales.",
            "pearson_r": float(pearson_r),
            "pearson_p": float(p_val_pearson),
            "spearman_rho": float(spearman_r),
            "spearman_p": float(p_val_spearman),
            "reject_null_at_0_05": bool(p_val_spearman < 0.05),
        },
    }
    return results


def generate_eda_charts(df: pd.DataFrame) -> None:
    """Save core EDA visualizations to the visualizations directory."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    store_week = (
        df.groupby(["Store", "Date", "Type", "Size", "IsHoliday", "Holiday_Name"], as_index=False)[
            "Weekly_Sales"
        ].sum()
    )

    # 1. Chain-wide weekly sales over time
    chain_ts = store_week.groupby("Date", as_index=False)["Weekly_Sales"].sum()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(chain_ts["Date"], chain_ts["Weekly_Sales"] / 1e6, color="#1f77b4", linewidth=2)
    hol_pts = store_week[store_week["IsHoliday"] == 1].groupby("Date", as_index=False)["Weekly_Sales"].sum()
    ax.scatter(hol_pts["Date"], hol_pts["Weekly_Sales"] / 1e6, color="#d62728", zorder=5, label="Holiday Week")
    ax.set_title("Total Chain Weekly Sales Over Time (2010–2012)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales ($ Millions)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "eda_chain_weekly_sales.png", dpi=150)
    plt.close(fig)

    # 2. Store Type distribution & Size vs Avg Sales
    store_agg = store_week.groupby(["Store", "Type", "Size"], as_index=False)["Weekly_Sales"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=store_week, x="Type", y="Weekly_Sales", order=["A", "B", "C"], ax=axes[0])
    axes[0].set_title("Store Weekly Sales by Store Type")
    axes[0].set_ylabel("Weekly Sales ($)")
    sns.scatterplot(data=store_agg, x="Size", y="Weekly_Sales", hue="Type", hue_order=["A", "B", "C"], s=70, ax=axes[1])
    axes[1].set_title("Store Size vs. Average Weekly Sales")
    axes[1].set_ylabel("Avg Weekly Sales ($)")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "eda_store_types_and_size.png", dpi=150)
    plt.close(fig)

    # 3. Top 15 Departments by Total Sales
    top_depts = (
        df.groupby("Dept", as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values("Weekly_Sales", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=top_depts, x="Dept", y=top_depts["Weekly_Sales"] / 1e6, order=top_depts["Dept"], ax=ax, color="#2ca02c")
    ax.set_title("Top 15 Departments by Total Sales")
    ax.set_xlabel("Department ID")
    ax.set_ylabel("Total Sales ($ Millions)")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "eda_top_departments.png", dpi=150)
    plt.close(fig)

    # 4. Holiday vs Non-Holiday average store weekly sales
    hol_agg = store_week.groupby("Holiday_Name", as_index=False)["Weekly_Sales"].mean().sort_values("Weekly_Sales", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=hol_agg, x="Holiday_Name", y="Weekly_Sales", hue="Holiday_Name", legend=False, ax=ax, palette="Set2")
    ax.set_title("Average Store Weekly Sales by Holiday Period")
    ax.set_xlabel("Period")
    ax.set_ylabel("Mean Store Weekly Sales ($)")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "eda_holiday_comparison.png", dpi=150)
    plt.close(fig)


def run_eda_and_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Execute EDA summaries, hypothesis tests, and save artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = compute_eda_summaries(df)
    hyp_tests = run_hypothesis_tests(df)
    generate_eda_charts(df)

    with open(OUTPUTS_DIR / "eda_summaries.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    with open(OUTPUTS_DIR / "hypothesis_tests.json", "w", encoding="utf-8") as f:
        json.dump(hyp_tests, f, indent=2)

    return {"summaries": summaries, "hypothesis_tests": hyp_tests}
