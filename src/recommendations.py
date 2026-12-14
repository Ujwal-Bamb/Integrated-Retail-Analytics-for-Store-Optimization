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


def build_filtered_recommendations(
    filtered_sw,
    filtered_anom,
    filtered_seg,
    filtered_preds,
) -> List[Dict[str, str]]:
    """
    Generate context-aware findings and recommendations from the currently
    filtered dashboard data without retraining models or fabricating metrics.
    """
    if filtered_sw is None or len(filtered_sw) == 0:
        return []

    recs: List[Dict[str, str]] = []
    n_stores = int(filtered_sw["Store"].nunique())
    n_weeks = int(filtered_sw["Date"].nunique())
    avg_sw = float(filtered_sw["Weekly_Sales"].mean())
    total_sales = float(filtered_sw["Weekly_Sales"].sum())

    # 1. Inventory & Demand Planning
    if filtered_preds is not None and len(filtered_preds) > 0:
        denom = float(filtered_preds["Weekly_Sales"].abs().sum())
        wape_str = (
            f"{100.0 * float(filtered_preds['Abs_Error'].sum()) / denom:.2f}%"
            if denom > 0
            else "N/A"
        )
        evidence = (
            f"Filtered selection: {n_stores} store(s), {n_weeks} week(s), "
            f"avg store-week sales ${avg_sw:,.0f} (total ${total_sales / 1e6:,.2f}M); "
            f"test-period WAPE on selection: {wape_str}."
        )
    else:
        evidence = (
            f"Filtered selection: {n_stores} store(s), {n_weeks} week(s), "
            f"avg store-week sales ${avg_sw:,.0f} (total ${total_sales / 1e6:,.2f}M)."
        )
    recs.append(
        {
            "area": "Inventory & Demand Planning (Current Selection)",
            "finding": f"Selected stores average ${avg_sw:,.0f} per store-week across {n_weeks} week(s).",
            "evidence": evidence,
            "recommendation": (
                "Align weekly replenishment quantities to each selected store's recent rolling demand "
                "and prioritize safety-stock buffers for high-volume departments."
            ),
        }
    )

    # 2. Holiday & Seasonal Staffing
    hol = filtered_sw.loc[filtered_sw["IsHoliday"] == 1, "Weekly_Sales"]
    non_hol = filtered_sw.loc[filtered_sw["IsHoliday"] == 0, "Weekly_Sales"]
    if len(hol) > 0 and len(non_hol) > 0 and float(non_hol.mean()) > 0:
        lift_pct = (float(hol.mean()) / float(non_hol.mean()) - 1.0) * 100.0
        recs.append(
            {
                "area": "Holiday & Seasonal Staffing (Current Selection)",
                "finding": (
                    f"Holiday weeks in this selection average ${float(hol.mean()):,.0f} vs. "
                    f"${float(non_hol.mean()):,.0f} in non-holiday weeks ({lift_pct:+.2f}%)."
                ),
                "evidence": f"{len(hol)} holiday store-week(s) vs. {len(non_hol)} non-holiday store-week(s).",
                "recommendation": (
                    "Scale temporary staffing and pre-stage seasonal inventory ahead of holiday peaks "
                    if lift_pct > 2.0
                    else "Maintain steady baseline staffing, as selected stores show minimal holiday sales lift."
                ),
            }
        )

    # 3. Store Tiering & Format Strategy
    if filtered_seg is not None and len(filtered_seg) > 0:
        top_seg = filtered_seg["Segment_Name"].value_counts().idxmax()
        avg_sqft = float(filtered_seg["Sales_Per_SqFt"].mean())
        recs.append(
            {
                "area": "Store Tiering & Format Strategy (Current Selection)",
                "finding": (
                    f"Dominant segment in selection: {top_seg} "
                    f"(mean sales density ${avg_sqft:.2f}/sq. ft.)."
                ),
                "evidence": f"{len(filtered_seg)} store(s) represented in segmentation profile.",
                "recommendation": (
                    "Tailor assortment depth and promotional budgets to the selected tier's space productivity "
                    "rather than using uniform chain-wide allocations."
                ),
            }
        )

    # 4. Anomaly Monitoring
    if filtered_anom is not None and len(filtered_anom) > 0:
        flagged = filtered_anom[filtered_anom["Is_Anomaly"]]
        anom_rate = 100.0 * len(flagged) / len(filtered_anom)
        drops = int((flagged["Anomaly_Category"] == "Unusual Sales Drop").sum())
        recs.append(
            {
                "area": "Anomaly Monitoring (Current Selection)",
                "finding": (
                    f"{len(flagged)} anomalous store-week(s) flagged ({anom_rate:.2f}% of selection), "
                    f"including {drops} unusual sales drop(s)."
                ),
                "evidence": f"Evaluated {len(filtered_anom)} store-week(s) in current filter.",
                "recommendation": (
                    "Investigate flagged unusual drops for stockouts or POS reporting issues, while treating "
                    "holiday spikes as expected seasonal demand."
                ),
            }
        )

    # 5. Promotional & Markdown Tracking
    md_on = filtered_sw.loc[filtered_sw["Has_MarkDown"] == 1, "Weekly_Sales"]
    md_off = filtered_sw.loc[filtered_sw["Has_MarkDown"] == 0, "Weekly_Sales"]
    if len(md_on) > 0 and len(md_off) > 0:
        recs.append(
            {
                "area": "Promotional & Markdown Tracking (Current Selection)",
                "finding": (
                    f"Markdown-active weeks average ${float(md_on.mean()):,.0f} vs. "
                    f"${float(md_off.mean()):,.0f} without recorded markdowns."
                ),
                "evidence": f"{len(md_on)} markdown-active vs. {len(md_off)} inactive store-week(s).",
                "recommendation": (
                    "Use controlled store-level A/B tests to isolate true markdown ROI from seasonal timing."
                ),
            }
        )

    return recs
