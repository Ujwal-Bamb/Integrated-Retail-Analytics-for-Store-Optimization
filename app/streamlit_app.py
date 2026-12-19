"""Streamlit Dashboard for Integrated Retail Analytics & Demand Forecasting."""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, OUTPUTS_DIR, VIZ_DIR
from src.recommendations import build_filtered_recommendations

# ---------------------------------------------------------------------------
# Page Config & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Integrated Retail Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(16, 185, 129, 0.05));
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.85;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
    }
    .filter-badge {
        display: inline-block;
        background: rgba(59, 130, 246, 0.12);
        color: #2563eb;
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_white"
COLOR_PALETTE = px.colors.qualitative.Set2
TYPE_COLORS = {"A": "#1d4ed8", "B": "#ea580c", "C": "#059669"}


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_json(name: str):
    with open(OUTPUTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(name: str, parse_dates=None):
    return pd.read_csv(OUTPUTS_DIR / name, parse_dates=parse_dates)


@st.cache_resource
def load_forecast_model():
    model = joblib.load(MODELS_DIR / "best_forecast_model.joblib")
    with open(MODELS_DIR / "forecast_model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def format_currency(val: float) -> str:
    if abs(val) >= 1e9:
        return f"${val / 1e9:.2f}B"
    if abs(val) >= 1e6:
        return f"${val / 1e6:.2f}M"
    return f"${val:,.0f}"


def to_holiday_label(val) -> str:
    if isinstance(val, str):
        return "Holiday Week" if val.strip().lower() in {"true", "1", "yes", "holiday"} else "Regular Week"
    return "Holiday Week" if bool(val) else "Regular Week"


def render_filter_badges(sel_types, active_stores, total_stores, d_start, d_end, holiday_only=False):
    store_label = (
        f"All {total_stores} Stores"
        if len(active_stores) == total_stores
        else f"{len(active_stores)} Store(s)"
    )
    type_label = ", ".join(sel_types) if sel_types else "None"
    hol_badge = '<span class="filter-badge">Holidays Only</span>' if holiday_only else ""
    st.markdown(
        f"""
        <div style="margin-bottom: 0.75rem;">
            <span class="filter-badge">Types: {type_label}</span>
            <span class="filter-badge">{store_label}</span>
            <span class="filter-badge">From {d_start.date()} → To {d_end.date()}</span>
            {hol_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    # -----------------------------------------------------------------------
    # Sidebar Navigation
    # -----------------------------------------------------------------------
    st.sidebar.markdown("## 📊 Retail Analytics")
    st.sidebar.caption("Store Optimization & Demand Forecasting")

    page = st.sidebar.radio(
        "Navigate",
        [
            "1. Executive Dashboard",
            "2. Sales Trends and EDA",
            "3. Anomaly Detection",
            "4. Store Segmentation",
            "5. Department Associations",
            "6. Demand Forecasting",
            "7. External Factors",
            "8. Business Recommendations",
        ],
    )

    eda_sum = load_json("eda_summaries.json")
    hyp_tests = load_json("hypothesis_tests.json")
    anom_sum = load_json("anomaly_summary.json")
    _ = load_json("time_series_summary.json")
    seg_sum = load_json("segmentation_summary.json")
    assoc_sum = load_json("associations_summary.json")
    ext_sum = load_json("external_factors.json")
    recs = load_json("recommendations.json")
    _, model_meta = load_forecast_model()

    sw_ext = load_csv("store_week_external.csv", parse_dates=["Date"])
    sw_anom = load_csv("store_week_anomalies.csv", parse_dates=["Date"])
    store_seg = load_csv("store_segments.csv")
    preds_df = load_csv("forecast_predictions.csv", parse_dates=["Date"])
    comp_df = load_csv("model_comparison.csv")
    fi_df = load_csv("feature_importance.csv")

    # -----------------------------------------------------------------------
    # Global Sidebar Filters (Separate From / To Date Inputs)
    # -----------------------------------------------------------------------
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")

    store_types = sorted(sw_ext["Type"].unique().tolist())
    sel_types = st.sidebar.multiselect("Store Type", store_types, default=store_types)

    avail_stores = sorted(sw_ext[sw_ext["Type"].isin(sel_types)]["Store"].unique().tolist())
    sel_stores = st.sidebar.multiselect("Store ID (empty = all)", avail_stores, default=[])
    active_stores = sel_stores if sel_stores else avail_stores

    min_d = sw_ext["Date"].min().date()
    max_d = sw_ext["Date"].max().date()

    if "date_from" not in st.session_state:
        st.session_state.date_from = min_d
    if "date_to" not in st.session_state:
        st.session_state.date_to = max_d

    st.sidebar.markdown("**Date Range**")
    preset = st.sidebar.selectbox(
        "Quick Preset",
        ["Custom", "Full Dataset", "First 6 Months", "Last 6 Months", "Last 12 Months"],
        index=0,
        label_visibility="collapsed",
    )
    if preset == "Full Dataset":
        st.session_state.date_from = min_d
        st.session_state.date_to = max_d
    elif preset == "First 6 Months":
        st.session_state.date_from = min_d
        st.session_state.date_to = min(max_d, (pd.Timestamp(min_d) + pd.DateOffset(months=6)).date())
    elif preset == "Last 6 Months":
        st.session_state.date_to = max_d
        st.session_state.date_from = max(min_d, (pd.Timestamp(max_d) - pd.DateOffset(months=6)).date())
    elif preset == "Last 12 Months":
        st.session_state.date_to = max_d
        st.session_state.date_from = max(min_d, (pd.Timestamp(max_d) - pd.DateOffset(months=12)).date())

    d_col1, d_col2 = st.sidebar.columns(2)
    with d_col1:
        picked_from = st.date_input(
            "From",
            value=max(min_d, min(st.session_state.date_from, max_d)),
            min_value=min_d,
            max_value=max_d,
            key="date_from_input",
        )
    with d_col2:
        picked_to = st.date_input(
            "To",
            value=max(min_d, min(st.session_state.date_to, max_d)),
            min_value=min_d,
            max_value=max_d,
            key="date_to_input",
        )

    if picked_from > picked_to:
        st.sidebar.warning("From date was after To date; adjusted automatically.")
        picked_to = picked_from

    st.session_state.date_from = picked_from
    st.session_state.date_to = picked_to

    if st.sidebar.button("↺ Reset Date Range", use_container_width=True):
        st.session_state.date_from = min_d
        st.session_state.date_to = max_d
        st.rerun()

    d_start = pd.Timestamp(st.session_state.date_from)
    d_end = pd.Timestamp(st.session_state.date_to)

    holiday_only = False
    if "IsHoliday" in sw_ext.columns:
        holiday_only = st.sidebar.toggle("Holiday Weeks Only", value=False)

    filtered_sw = sw_ext[
        (sw_ext["Store"].isin(active_stores))
        & (sw_ext["Date"] >= d_start)
        & (sw_ext["Date"] <= d_end)
    ].copy()
    if holiday_only and "IsHoliday" in filtered_sw.columns:
        filtered_sw = filtered_sw[filtered_sw["IsHoliday"].map(to_holiday_label) == "Holiday Week"]

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Model:** {model_meta['best_model']}\n\n"
        f"**Coverage:** {min_d} to {max_d}\n\n"
        f"**Rows in View:** {len(filtered_sw):,} store-weeks"
    )

    if filtered_sw.empty:
        st.warning("No data matches your current filter selection. Reset the date range or adjust sidebar filters.")
        return

    # -----------------------------------------------------------------------
    # 1. Executive Dashboard
    # -----------------------------------------------------------------------
    if page == "1. Executive Dashboard":
        st.title("Integrated Retail Analytics — Executive Dashboard")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filtered Total Sales", format_currency(filtered_sw["Weekly_Sales"].sum()))
        c2.metric("Avg Store-Week Sales", format_currency(filtered_sw["Weekly_Sales"].mean()))
        c3.metric("Best Forecast Model", model_meta["best_model"])
        c4.metric("Test WAPE", f"{model_meta['best_test_metrics']['WAPE_pct']:.2f}%")

        st.markdown("")
        col_main, col_side = st.columns([2.2, 1])

        with col_main:
            rolling_win = st.slider("Moving Average Window (Weeks)", 1, 12, 4, key="exec_ma")
            chain_ts = filtered_sw.groupby("Date", as_index=False)["Weekly_Sales"].sum().sort_values("Date")
            chain_ts["Rolling"] = chain_ts["Weekly_Sales"].rolling(rolling_win, min_periods=1).mean()

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=chain_ts["Date"], y=chain_ts["Weekly_Sales"],
                    mode="lines", name="Weekly Sales",
                    line=dict(color="#2563eb", width=2),
                    fill="tozeroy", fillcolor="rgba(37, 99, 235, 0.08)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=chain_ts["Date"], y=chain_ts["Rolling"],
                    mode="lines", name=f"{rolling_win}-Week Avg",
                    line=dict(color="#f59e0b", width=2.5, dash="dash"),
                )
            )
            fig.update_layout(
                title="Filtered Chain Weekly Sales Trend",
                xaxis_title="Date", yaxis_title="Weekly Sales ($)",
                template=PLOTLY_TEMPLATE, hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=380,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_side:
            type_share = filtered_sw.groupby("Type", as_index=False)["Weekly_Sales"].sum()
            fig_pie = px.pie(
                type_share, values="Weekly_Sales", names="Type", hole=0.55,
                title="Sales Share by Store Type",
                color="Type", color_discrete_map=TYPE_COLORS,
                template=PLOTLY_TEMPLATE,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(height=425, showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Top 5 Stores (Overall)")
            st.dataframe(pd.DataFrame(eda_sum["top_5_stores"]), use_container_width=True, hide_index=True)
        with col_r:
            st.subheader("Top 5 Departments (Overall)")
            st.dataframe(pd.DataFrame(eda_sum["top_10_depts"]).head(5), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # 2. Sales Trends and EDA
    # -----------------------------------------------------------------------
    elif page == "2. Sales Trends and EDA":
        st.title("Sales Trends, Seasonality & Hypothesis Testing")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)

        tab1, tab2, tab3 = st.tabs(["📈 Interactive Trends", "🖼️ Static EDA Figures", "🧪 Hypothesis Tests"])

        with tab1:
            c_opt1, c_opt2 = st.columns([1, 2])
            with c_opt1:
                smooth = st.toggle("4-Week Rolling Smoothing", value=False)
            with c_opt2:
                agg_mode = st.radio("Aggregation", ["Weekly", "Monthly"], horizontal=True)

            by_type = filtered_sw.groupby(["Date", "Type"], as_index=False)["Weekly_Sales"].sum().sort_values("Date")
            if agg_mode == "Monthly":
                by_type["Date"] = by_type["Date"].dt.to_period("M").dt.to_timestamp()
                by_type = by_type.groupby(["Date", "Type"], as_index=False)["Weekly_Sales"].sum()
            if smooth:
                by_type["Weekly_Sales"] = by_type.groupby("Type")["Weekly_Sales"].transform(
                    lambda s: s.rolling(4, min_periods=1).mean()
                )

            fig1 = px.line(
                by_type, x="Date", y="Weekly_Sales", color="Type",
                title=f"{agg_mode} Sales by Store Type" + (" (Smoothed)" if smooth else ""),
                labels={"Weekly_Sales": "Sales ($)"},
                color_discrete_map=TYPE_COLORS,
                template=PLOTLY_TEMPLATE,
            )
            fig1.update_layout(hovermode="x unified", height=400)
            st.plotly_chart(fig1, use_container_width=True)

            col_h1, col_h2 = st.columns([1.25, 1])
            with col_h1:
                if "IsHoliday" in filtered_sw.columns:
                    hol_src = filtered_sw.copy()
                    hol_src["Period_Type"] = hol_src["IsHoliday"].map(to_holiday_label)
                    hol_df = hol_src.groupby(["Type", "Period_Type"], as_index=False)["Weekly_Sales"].mean()
                    fig_hol = px.bar(
                        hol_df,
                        x="Type",
                        y="Weekly_Sales",
                        color="Period_Type",
                        barmode="group",
                        category_orders={"Period_Type": ["Regular Week", "Holiday Week"]},
                        color_discrete_map={
                            "Regular Week": "#64748b",
                            "Holiday Week": "#ef4444",
                        },
                        title="Average Store-Week Sales: Holiday vs. Regular Weeks",
                        labels={"Weekly_Sales": "Avg Weekly Sales ($)", "Period_Type": "Week Type"},
                        template=PLOTLY_TEMPLATE,
                        height=380,
                    )
                    fig_hol.update_traces(hovertemplate="%{x} — %{fullData.name}: $%{y:,.0f}<extra></extra>")
                    st.plotly_chart(fig_hol, use_container_width=True)
            with col_h2:
                hm_src = filtered_sw.copy()
                hm_src["Year"] = hm_src["Date"].dt.year
                hm_src["Month"] = hm_src["Date"].dt.month
                hm_piv = hm_src.pivot_table(index="Year", columns="Month", values="Weekly_Sales", aggfunc="mean")
                fig_hm = px.imshow(
                    hm_piv,
                    text_auto=".2s",
                    aspect="auto",
                    color_continuous_scale="Blues",
                    title="Seasonality Heatmap (Avg Store-Week Sales)",
                    labels={"x": "Month", "y": "Year", "color": "Avg Sales ($)"},
                    template=PLOTLY_TEMPLATE,
                    height=380,
                )
                st.plotly_chart(fig_hm, use_container_width=True)

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.image(str(VIZ_DIR / "eda_holiday_comparison.png"), caption="Average Store Weekly Sales by Holiday", use_container_width=True)
            with c2:
                st.image(str(VIZ_DIR / "time_series_monthly_yearly.png"), caption="Monthly & Yearly Sales Pattern", use_container_width=True)

        with tab3:
            st.subheader("Statistical Hypothesis Tests")
            for key, res in hyp_tests.items():
                title = key.replace("_", " ").title()
                p_val = res.get("p_value")
                badge = ""
                if isinstance(p_val, (int, float)):
                    badge = " — Significant (p < 0.05)" if p_val < 0.05 else " — Not Significant"
                with st.expander(f"{title}{badge}", expanded=True):
                    st.markdown(f"**Null Hypothesis:** {res['null_hypothesis']}")
                    if "alt_hypothesis" in res:
                        st.markdown(f"**Alternative Hypothesis:** {res['alt_hypothesis']}")
                    scalar_items = {
                        k: v for k, v in res.items()
                        if k not in ("null_hypothesis", "alt_hypothesis") and not isinstance(v, (dict, list))
                    }
                    if scalar_items:
                        st.dataframe(pd.DataFrame([scalar_items]), use_container_width=True, hide_index=True)
                    nested_items = {
                        k: v for k, v in res.items()
                        if k not in ("null_hypothesis", "alt_hypothesis") and isinstance(v, (dict, list))
                    }
                    if nested_items:
                        st.json(nested_items)

    # -----------------------------------------------------------------------
    # 3. Anomaly Detection
    # -----------------------------------------------------------------------
    elif page == "3. Anomaly Detection":
        st.title("Anomaly Detection & Data Error Separation")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)

        c1, c2, c3 = st.columns(3)
        c1.metric("Anomalous Store-Weeks", f"{anom_sum['total_anomalous_store_weeks']} ({anom_sum['anomaly_rate_pct']}%)")
        c2.metric("Negative Sales Records (Returns/Adj)", f"{anom_sum['record_level_negative_sales_count']:,}")
        c3.metric("Zero Sales Records", f"{anom_sum['record_level_zero_sales_count']:,}")

        anom_filtered = sw_anom[
            (sw_anom["Store"].isin(active_stores))
            & (sw_anom["Date"] >= d_start)
            & (sw_anom["Date"] <= d_end)
        ]

        f1, f2 = st.columns([2, 1])
        with f1:
            cats = sorted(anom_filtered["Anomaly_Category"].unique().tolist())
            sel_cats = st.multiselect("Anomaly Category", cats, default=cats)
        with f2:
            min_z = st.slider("Min |Robust Z-Score| for Table", 0.0, 10.0, 0.0, 0.5)

        plot_df = anom_filtered[anom_filtered["Anomaly_Category"].isin(sel_cats)]

        col_sc, col_bar = st.columns([2.1, 1])
        with col_sc:
            fig = px.scatter(
                plot_df, x="Date", y="Weekly_Sales", color="Anomaly_Category",
                hover_data=["Store", "Holiday_Name", "Store_Robust_Z"],
                title="Store-Week Anomaly Classification",
                color_discrete_sequence=COLOR_PALETTE,
                template=PLOTLY_TEMPLATE,
                height=420,
            )
            fig.update_traces(marker=dict(size=6, opacity=0.82, line=dict(width=0.4, color="#0f172a")))
            st.plotly_chart(fig, use_container_width=True)
        with col_bar:
            cat_counts = plot_df["Anomaly_Category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig_c = px.bar(
                cat_counts, x="Count", y="Category", orientation="h",
                title="Count by Category",
                color="Category", color_discrete_sequence=COLOR_PALETTE,
                template=PLOTLY_TEMPLATE, height=420,
            )
            fig_c.update_layout(showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)

        flagged = plot_df[
            (plot_df["Is_Anomaly"]) & (plot_df["Store_Robust_Z"].abs() >= min_z)
        ].sort_values("Store_Robust_Z", key=abs, ascending=False)

        h1, h2 = st.columns([3, 1])
        with h1:
            st.subheader(f"Flagged Anomalous Store-Weeks ({len(flagged):,})")
        with h2:
            st.download_button(
                "⬇️ Download CSV",
                data=flagged.to_csv(index=False).encode("utf-8"),
                file_name="flagged_anomalies.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(
            flagged[["Store", "Date", "Type", "Weekly_Sales", "Store_Robust_Z", "Holiday_Name", "Anomaly_Category"]],
            use_container_width=True,
            hide_index=True,
        )

    # -----------------------------------------------------------------------
    # 4. Store Segmentation
    # -----------------------------------------------------------------------
    elif page == "4. Store Segmentation":
        st.title("Store Segmentation (K-Means Clustering)")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)

        c1, c2 = st.columns(2)
        c1.metric("Optimal Clusters (k)", f"k = {seg_sum['best_k']}")
        c2.metric("Best Silhouette Score", f"{seg_sum['best_silhouette']:.3f}")

        seg_filtered = store_seg[store_seg["Store"].isin(active_stores)]
        col_a, col_b = st.columns([1.6, 1])
        with col_a:
            fig = px.scatter(
                seg_filtered, x="Size", y="Avg_Weekly_Sales", color="Segment_Name", symbol="Type",
                size="Sales_Per_SqFt", hover_data=["Store", "Holiday_Lift_Ratio", "CV_Sales"],
                title="Store Clusters: Size vs. Average Weekly Sales",
                color_discrete_sequence=COLOR_PALETTE,
                template=PLOTLY_TEMPLATE,
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            fig_box = px.box(
                seg_filtered, x="Segment_Name", y="Avg_Weekly_Sales", color="Segment_Name",
                title="Sales Distribution by Segment",
                color_discrete_sequence=COLOR_PALETTE,
                template=PLOTLY_TEMPLATE,
                height=420,
            )
            fig_box.update_layout(showlegend=False, xaxis_title="")
            st.plotly_chart(fig_box, use_container_width=True)

        st.subheader("Cluster Profiles")
        st.dataframe(pd.DataFrame(seg_sum["cluster_profiles"]), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # 5. Department Associations
    # -----------------------------------------------------------------------
    elif page == "5. Department Associations":
        st.title("Department-Level Sales Co-Movement")
        st.info(assoc_sum["methodology_note"])

        corr_mat = pd.read_csv(OUTPUTS_DIR / "dept_corr_matrix.csv", index_col=0)
        fig = px.imshow(
            corr_mat, color_continuous_scale="RdBu_r", zmin=-0.5, zmax=1.0,
            title="Top 20 Departments — Weekly Sales Pearson Correlation",
            template=PLOTLY_TEMPLATE,
            height=540,
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top 10 Positively Co-Moving Pairs")
            st.dataframe(pd.DataFrame(assoc_sum["top_10_positive_pairs"]), use_container_width=True, hide_index=True)
        with c2:
            st.subheader("Top 10 Negatively Co-Moving Pairs")
            st.dataframe(pd.DataFrame(assoc_sum["top_10_negative_pairs"]), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # 6. Demand Forecasting
    # -----------------------------------------------------------------------
    elif page == "6. Demand Forecasting":
        st.title("Weekly Demand Forecasting")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)
        st.caption(
            f"Chronological Split — Train: {model_meta['split_info']['train_start']} to {model_meta['split_info']['train_end']} | "
            f"Val: {model_meta['split_info']['val_start']} to {model_meta['split_info']['val_end']} | "
            f"Test: {model_meta['split_info']['test_start']} to {model_meta['split_info']['test_end']}"
        )

        depts = sorted(preds_df["Dept"].unique().tolist())
        sel_depts = st.multiselect("Filter Department(s) (empty = all)", depts, default=[])
        p_filt = preds_df[preds_df["Store"].isin(active_stores)].copy()
        if sel_depts:
            p_filt = p_filt[p_filt["Dept"].isin(sel_depts)]

        if not p_filt.empty:
            abs_err = (p_filt["Weekly_Sales"] - p_filt["Predicted_Sales"]).abs()
            filt_mae = abs_err.mean()
            filt_rmse = np.sqrt(((p_filt["Weekly_Sales"] - p_filt["Predicted_Sales"]) ** 2).mean())
            denom = p_filt["Weekly_Sales"].abs().sum()
            filt_wape = (abs_err.sum() / denom * 100) if denom > 0 else 0.0

            k1, k2, k3 = st.columns(3)
            k1.metric("Filtered Test MAE", format_currency(filt_mae))
            k2.metric("Filtered Test RMSE", format_currency(filt_rmse))
            k3.metric("Filtered Test WAPE", f"{filt_wape:.2f}%")

        agg_pred = p_filt.groupby("Date", as_index=False)[["Weekly_Sales", "Predicted_Sales"]].sum().sort_values("Date")
        agg_pred["Residual"] = agg_pred["Weekly_Sales"] - agg_pred["Predicted_Sales"]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=agg_pred["Date"], y=agg_pred["Weekly_Sales"],
                mode="lines+markers", name="Actual",
                line=dict(color="#2563eb", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=agg_pred["Date"], y=agg_pred["Predicted_Sales"],
                mode="lines+markers", name=f"Predicted ({model_meta['best_model']})",
                line=dict(color="#10b981", width=2.5, dash="dash"),
            )
        )
        fig.update_layout(
            title="Test Set: Actual vs. Predicted Weekly Sales (Filtered)",
            xaxis_title="Date", yaxis_title="Weekly Sales ($)",
            template=PLOTLY_TEMPLATE, hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=410,
        )
        st.plotly_chart(fig, use_container_width=True)

        tab_comp, tab_fi, tab_res = st.tabs(["🏆 Model Comparison", "📌 Feature Importance", "📉 Residuals & Export"])
        with tab_comp:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        with tab_fi:
            top_n = st.slider("Top N Features", 5, min(30, len(fi_df)), 15)
            fig_fi = px.bar(
                fi_df.head(top_n).iloc[::-1], x="Importance", y="Feature", orientation="h",
                title=f"Top {top_n} Feature Importances ({model_meta['best_model']})",
                color="Importance", color_continuous_scale="Blues",
                template=PLOTLY_TEMPLATE, height=440,
            )
            fig_fi.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)
        with tab_res:
            fig_res = px.bar(
                agg_pred, x="Date", y="Residual",
                title="Aggregated Test Residuals (Actual − Predicted)",
                template=PLOTLY_TEMPLATE,
                color=agg_pred["Residual"] >= 0,
                color_discrete_map={True: "#10b981", False: "#ef4444"},
            )
            fig_res.update_layout(showlegend=False)
            st.plotly_chart(fig_res, use_container_width=True)
            st.download_button(
                "⬇️ Download Filtered Predictions (CSV)",
                data=p_filt.to_csv(index=False).encode("utf-8"),
                file_name="filtered_forecast_predictions.csv",
                mime="text/csv",
            )

    # -----------------------------------------------------------------------
    # 7. External Factors
    # -----------------------------------------------------------------------
    elif page == "7. External Factors":
        st.title("External Factors & Promotional Markdowns")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)
        st.warning(ext_sum["causation_disclaimer"])

        corr_df = pd.DataFrame(ext_sum["factor_correlations"])
        tab_sc, tab_corr = st.tabs(["🔍 Factor Scatter Explorer", "📊 Correlation Summary"])

        with tab_sc:
            c_f1, c_f2, c_f3 = st.columns([1.8, 1, 1.2])
            with c_f1:
                factor = st.selectbox(
                    "Select External Factor to Inspect",
                    ["CPI", "Unemployment", "Fuel_Price", "Temperature", "Total_MarkDown"],
                )
            with c_f2:
                sample_frac = st.slider("Plot Sample %", 10, 100, 30, 10)
            with c_f3:
                chart_mode = st.radio("View", ["Scatter", "Density", "OLS Trend"], horizontal=True)

            plot_sw = filtered_sw.dropna(subset=[factor, "Weekly_Sales"])
            if sample_frac < 100 and len(plot_sw) > 0:
                plot_sw = plot_sw.sample(frac=sample_frac / 100.0, random_state=42)

            if chart_mode == "Density":
                fig = px.density_heatmap(
                    plot_sw, x=factor, y="Weekly_Sales", facet_col="Type",
                    nbinsx=30, nbinsy=25, color_continuous_scale="Viridis",
                    title=f"Sales Density vs. {factor} by Store Type",
                    template=PLOTLY_TEMPLATE, height=450,
                )
            else:
                pt_opacity = 0.85 if sample_frac <= 20 else (0.65 if sample_frac <= 50 else 0.45)
                scatter_kwargs = dict(
                    data_frame=plot_sw, x=factor, y="Weekly_Sales", color="Type",
                    opacity=pt_opacity,
                    title=f"Store Weekly Sales vs. {factor}",
                    color_discrete_map=TYPE_COLORS,
                    template=PLOTLY_TEMPLATE, height=450,
                )
                if chart_mode == "OLS Trend":
                    try:
                        fig = px.scatter(**scatter_kwargs, trendline="ols")
                    except Exception:
                        st.caption("Install `statsmodels` for OLS trendlines; showing scatter.")
                        fig = px.scatter(**scatter_kwargs)
                else:
                    fig = px.scatter(**scatter_kwargs)
                fig.update_traces(marker=dict(size=6, line=dict(width=0.45, color="#0f172a")))

            st.plotly_chart(fig, use_container_width=True)

        with tab_corr:
            st.dataframe(corr_df, use_container_width=True, hide_index=True)
            if not corr_df.empty and {"Factor", "Correlation"}.issubset(corr_df.columns):
                fig_corr = px.bar(
                    corr_df, x="Factor", y="Correlation",
                    color="Correlation", color_continuous_scale="RdBu", color_continuous_midpoint=0,
                    title="Correlation with Weekly Sales", template=PLOTLY_TEMPLATE, height=340,
                )
                st.plotly_chart(fig_corr, use_container_width=True)

    # -----------------------------------------------------------------------
    # 8. Business Recommendations
    # -----------------------------------------------------------------------
    elif page == "8. Business Recommendations":
        st.title("Actionable Business Recommendations")
        render_filter_badges(sel_types, active_stores, eda_sum["total_stores"], d_start, d_end, holiday_only)

        tab_dyn, tab_all = st.tabs(["🎯 For Current Selection", "🌐 Chain-Wide (Full Dataset)"])

        with tab_dyn:
            filtered_anom = sw_anom[
                (sw_anom["Store"].isin(active_stores))
                & (sw_anom["Date"] >= d_start)
                & (sw_anom["Date"] <= d_end)
            ]
            filtered_seg = store_seg[store_seg["Store"].isin(active_stores)]
            filtered_preds = preds_df[
                (preds_df["Store"].isin(active_stores))
                & (preds_df["Date"] >= d_start)
                & (preds_df["Date"] <= d_end)
            ]

            dyn_recs = build_filtered_recommendations(
                filtered_sw, filtered_anom, filtered_seg, filtered_preds
            )
            if not dyn_recs:
                st.info(
                    "No records match the current Store Type, Store ID, and Date Range filters. "
                    "Adjust the sidebar filters to generate selection-specific recommendations."
                )
            else:
                st.download_button(
                    "⬇️ Export Filtered Recommendations (JSON)",
                    data=json.dumps(dyn_recs, indent=2).encode("utf-8"),
                    file_name="filtered_recommendations.json",
                    mime="application/json",
                )
                for rec in dyn_recs:
                    with st.container(border=True):
                        st.subheader(rec["area"])
                        st.markdown(f"**Observed Finding:** {rec['finding']}")
                        st.markdown(f"**Supporting Evidence:** {rec['evidence']}")
                        st.markdown(f"**Recommended Action:** {rec['recommendation']}")

        with tab_all:
            st.caption(
                "Derived from the full 45-store, 143-week dataset and full-dataset test evaluation."
            )
            for rec in recs:
                with st.container(border=True):
                    st.subheader(rec["area"])
                    st.markdown(f"**Observed Finding:** {rec['finding']}")
                    st.markdown(f"**Recommended Action:** {rec['recommendation']}")


if __name__ == "__main__":
    main()