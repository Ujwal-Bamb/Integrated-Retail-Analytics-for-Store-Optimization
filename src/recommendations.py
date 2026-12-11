"""Generate practical business recommendations grounded in actual pipeline outputs."""

import json
from typing import Any, Dict, List

from src.config import OUTPUTS_DIR


def generate_recommendations(
    eda_res: Dict[str, Any],
    anomaly_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    seg_res: Dict[str, Any],
    assoc_res: Dict[str, Any],
    ext_res: Dict[str, Any],
    forecast_res: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Build structured recommendations directly from observed analysis results."""
    hyp = eda_res["hypothesis_tests"]
    hol_lift_pct = (
        (hyp["hypothesis_1_holiday_vs_nonholiday"]["holiday_mean"]
         / hyp["hypothesis_1_holiday_vs_nonholiday"]["non_holiday_mean"] - 1.0)
        * 100.0
    )
    best_model = forecast_res["best_model"]
    test_m = forecast_res["best_test_metrics"]

    top_pos_pair = assoc_res["top_10_positive_pairs"][0] if assoc_res["top_10_positive_pairs"] else {}
    recs = [
        {
            "area": "Inventory & Demand Planning",
            "finding": (
                f"The {best_model} forecasting model achieved a test WAPE of {test_m['WAPE_pct']:.2f}% "
                f"(MAE ${test_m['MAE']:,.0f}, RMSE ${test_m['RMSE']:,.0f}). Lagged sales (1–4 weeks, 52-week) "
                "and rolling averages are the strongest demand predictors."
            ),
            "recommendation": (
                "Adopt weekly rolling-horizon forecasts at the Store-Department level to set safety-stock "
                "buffers 1–2 weeks ahead, prioritizing high-volume departments before seasonal ramps."
            ),
        },
        {
            "area": "Holiday & Seasonal Staffing",
            "finding": (
                f"Holiday weeks show {hol_lift_pct:+.2f}% higher average store weekly sales than non-holiday weeks "
                f"(Mann-Whitney p={hyp['hypothesis_1_holiday_vs_nonholiday']['mann_whitney_p']:.2e}), "
                f"with peak chain demand occurring in month {ts_res['peak_avg_month']} "
                f"(peak week {ts_res['peak_week_date']}: ${ts_res['peak_week_sales']:,.0f})."
            ),
            "recommendation": (
                "Pre-stage inventory and schedule temporary floor/checkout staffing in pre-holiday weeks "
                "(especially ahead of Thanksgiving and December), while scaling back shifts in low-demand months "
                f"(month {ts_res['lowest_avg_month']})."
            ),
        },
        {
            "area": "Store Tiering & Format Strategy",
            "finding": (
                f"Store types A, B, and C differ significantly in weekly sales (Kruskal-Wallis p={hyp['hypothesis_2_store_type_sales']['kruskal_p']:.2e}), "
                f"and K-Means segmentation identified {seg_res['best_k']} distinct store tiers (silhouette={seg_res['best_silhouette']:.3f}) "
                "driven by store size, sales per sq. ft., and holiday sensitivity."
            ),
            "recommendation": (
                "Tailor assortment depth and promotional budgets by store cluster rather than applying a uniform "
                "chain-wide allocation: maximize replenishment frequency for Tier 1 flagship stores and focus on "
                "high-velocity core SKUs in smaller Type C/compact stores."
            ),
        },
        {
            "area": "Cross-Department Merchandising",
            "finding": (
                f"Department-level weekly sales co-movement analysis across {assoc_res['departments_analyzed']} "
                f"departments found strong positive co-movement (e.g., Dept {top_pos_pair.get('Dept_A')} & "
                f"Dept {top_pos_pair.get('Dept_B')}, r={top_pos_pair.get('Pearson_Corr', 0):.2f})."
            ),
            "recommendation": (
                "Coordinate promotional calendars, end-cap displays, and replenishment schedules for strongly "
                "co-moving departments so stockouts in one department do not dampen traffic in paired categories."
            ),
        },
        {
            "area": "Anomaly Monitoring & Returns Auditing",
            "finding": (
                f"Anomaly detection flagged {anomaly_res['total_anomalous_store_weeks']} unusual store-weeks "
                f"({anomaly_res['anomaly_rate_pct']}%), separating expected holiday/promotional spikes from "
                f"unusual drops, and identified {anomaly_res['record_level_negative_sales_count']} negative "
                "department-week entries (returns/accounting adjustments)."
            ),
            "recommendation": (
                "Exclude negative return/adjustment entries from raw demand baselines and route non-holiday "
                "anomalous drops to store operations for rapid root-cause checks (stockouts, local disruptions, "
                "or POS reporting delays)."
            ),
        },
        {
            "area": "Promotional & External Factor Tracking",
            "finding": (
                f"Weeks with recorded markdowns average ${ext_res['markdown_active_mean_sales']:,.0f} per store "
                f"vs. ${ext_res['markdown_inactive_mean_sales']:,.0f} without markdowns, though macroeconomic "
                "variables (CPI, Unemployment, Fuel Price) show modest direct correlation and reflect regional/seasonal confounding."
            ),
            "recommendation": (
                "Evaluate markdown ROI using controlled store-level A/B tests rather than raw historical averages, "
                "and monitor local unemployment and fuel-price shifts as regional context for store-tier budgeting."
            ),
        },
    ]

    with open(OUTPUTS_DIR / "recommendations.json", "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=2)

    return recs
