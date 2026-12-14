"""Streamlit Dashboard for Integrated Retail Analytics & Demand Forecasting."""

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, OUTPUTS_DIR, VIZ_DIR
from src.recommendations import build_filtered_recommendations

st.set_page_config(
    page_title="Integrated Retail Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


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


def main():
    st.sidebar.title("Retail Analytics Capstone")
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
    ts_sum = load_json("time_series_summary.json")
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

    # Global sidebar filters
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")
    store_types = sorted(sw_ext["Type"].unique().tolist())
    sel_types = st.sidebar.multiselect("Store Type", store_types, default=store_types)

    avail_stores = sorted(sw_ext[sw_ext["Type"].isin(sel_types)]["Store"].unique().tolist())
    sel_stores = st.sidebar.multiselect(
        "Store ID (leave empty for all)", avail_stores, default=[]
    )
    active_stores = sel_stores if sel_stores else avail_stores

    min_d, max_d = sw_ext["Date"].min().date(), sw_ext["Date"].max().date()
    date_range = st.sidebar.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        d_start, d_end = pd.Timestamp(min_d), pd.Timestamp(max_d)

    filtered_sw = sw_ext[
        (sw_ext["Store"].isin(active_stores))
        & (sw_ext["Date"] >= d_start)
        & (sw_ext["Date"] <= d_end)
    ]

    # 1. Executive Dashboard
    if page == "1. Executive Dashboard":
        st.title("Integrated Retail Analytics — Executive Dashboard")
        st.caption(
            f"Dataset Coverage: {eda_sum['date_min']} to {eda_sum['date_max']} | "
            f"{eda_sum['total_stores']} Stores | {eda_sum['total_departments']} Departments"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filtered Total Sales", f"${filtered_sw['Weekly_Sales'].sum() / 1e9:.2f}B")
        c2.metric("Avg Store-Week Sales", f"${filtered_sw['Weekly_Sales'].mean():,.0f}")
        c3.metric("Best Forecast Model", model_meta["best_model"])
        c4.metric("Test WAPE", f"{model_meta['best_test_metrics']['WAPE_pct']:.2f}%")

        chain_ts = filtered_sw.groupby("Date", as_index=False)["Weekly_Sales"].sum()
        fig = px.line(
            chain_ts, x="Date", y="Weekly_Sales",
            title="Filtered Chain Weekly Sales Trend",
            labels={"Weekly_Sales": "Weekly Sales ($)"},
        )
        st.plotly_chart(fig, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Top 5 Stores (Overall)")
            st.dataframe(pd.DataFrame(eda_sum["top_5_stores"]), use_container_width=True)
        with col_r:
            st.subheader("Top 5 Departments (Overall)")
            st.dataframe(pd.DataFrame(eda_sum["top_10_depts"]).head(5), use_container_width=True)

    # 2. Sales Trends and EDA
    elif page == "2. Sales Trends and EDA":
        st.title("Sales Trends, Seasonality & Hypothesis Testing")
        by_type = filtered_sw.groupby(["Date", "Type"], as_index=False)["Weekly_Sales"].sum()
        fig1 = px.line(by_type, x="Date", y="Weekly_Sales", color="Type", title="Weekly Sales by Store Type")
        st.plotly_chart(fig1, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.image(str(VIZ_DIR / "eda_holiday_comparison.png"), caption="Average Store Weekly Sales by Holiday")
        with c2:
            st.image(str(VIZ_DIR / "time_series_monthly_yearly.png"), caption="Monthly & Yearly Sales Pattern")

        st.subheader("Statistical Hypothesis Tests")
        for key, res in hyp_tests.items():
            with st.expander(key.replace("_", " ").title(), expanded=True):
                st.write(f"**Null Hypothesis:** {res['null_hypothesis']}")
                st.json({k: v for k, v in res.items() if k not in ("null_hypothesis", "alt_hypothesis")})

    # 3. Anomaly Detection
    elif page == "3. Anomaly Detection":
        st.title("Anomaly Detection & Data Error Separation")
        c1, c2, c3 = st.columns(3)
        c1.metric("Anomalous Store-Weeks", f"{anom_sum['total_anomalous_store_weeks']} ({anom_sum['anomaly_rate_pct']}%)")
        c2.metric("Negative Sales Records (Returns/Adj)", f"{anom_sum['record_level_negative_sales_count']:,}")
        c3.metric("Zero Sales Records", f"{anom_sum['record_level_zero_sales_count']:,}")

        anom_filtered = sw_anom[
            (sw_anom["Store"].isin(active_stores))
            & (sw_anom["Date"] >= d_start)
            & (sw_anom["Date"] <= d_end)
        ]
        cats = sorted(anom_filtered["Anomaly_Category"].unique().tolist())
        sel_cats = st.multiselect("Anomaly Category", cats, default=cats)
        plot_df = anom_filtered[anom_filtered["Anomaly_Category"].isin(sel_cats)]

        fig = px.scatter(
            plot_df, x="Date", y="Weekly_Sales", color="Anomaly_Category",
            hover_data=["Store", "Holiday_Name", "Store_Robust_Z"],
            title="Store-Week Anomaly Classification",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Flagged Anomalous Store-Weeks")
        flagged = plot_df[plot_df["Is_Anomaly"]].sort_values("Store_Robust_Z", key=abs, ascending=False)
        st.dataframe(
            flagged[["Store", "Date", "Type", "Weekly_Sales", "Store_Robust_Z", "Holiday_Name", "Anomaly_Category"]],
            use_container_width=True,
        )

    # 4. Store Segmentation
    elif page == "4. Store Segmentation":
        st.title("Store Segmentation (K-Means Clustering)")
        st.metric("Optimal Clusters (k) / Silhouette Score", f"k = {seg_sum['best_k']}  |  {seg_sum['best_silhouette']:.3f}")

        seg_filtered = store_seg[store_seg["Store"].isin(active_stores)]
        fig = px.scatter(
            seg_filtered, x="Size", y="Avg_Weekly_Sales", color="Segment_Name", symbol="Type",
            size="Sales_Per_SqFt", hover_data=["Store", "Holiday_Lift_Ratio", "CV_Sales"],
            title="Store Clusters: Size vs. Average Weekly Sales",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Cluster Profiles")
        st.dataframe(pd.DataFrame(seg_sum["cluster_profiles"]), use_container_width=True)

    # 5. Department Associations
    elif page == "5. Department Associations":
        st.title("Department-Level Sales Co-Movement")
        st.info(assoc_sum["methodology_note"])
        corr_mat = pd.read_csv(OUTPUTS_DIR / "dept_corr_matrix.csv", index_col=0)
        fig = px.imshow(
            corr_mat, color_continuous_scale="RdBu_r", zmin=-0.5, zmax=1.0,
            title="Top 20 Departments — Weekly Sales Pearson Correlation",
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top 10 Positively Co-Moving Pairs")
            st.dataframe(pd.DataFrame(assoc_sum["top_10_positive_pairs"]), use_container_width=True)
        with c2:
            st.subheader("Top 10 Negatively Co-Moving Pairs")
            st.dataframe(pd.DataFrame(assoc_sum["top_10_negative_pairs"]), use_container_width=True)

    # 6. Demand Forecasting
    elif page == "6. Demand Forecasting":
        st.title("Weekly Demand Forecasting")
        st.caption(
            f"Chronological Split — Train: {model_meta['split_info']['train_start']} to {model_meta['split_info']['train_end']} | "
            f"Val: {model_meta['split_info']['val_start']} to {model_meta['split_info']['val_end']} | "
            f"Test: {model_meta['split_info']['test_start']} to {model_meta['split_info']['test_end']}"
        )

        st.subheader("Model Comparison (Validation & Test)")
        st.dataframe(comp_df, use_container_width=True)

        depts = sorted(preds_df["Dept"].unique().tolist())
        sel_depts = st.multiselect("Filter Department(s) (empty = all)", depts, default=[])
        p_filt = preds_df[preds_df["Store"].isin(active_stores)]
        if sel_depts:
            p_filt = p_filt[p_filt["Dept"].isin(sel_depts)]

        agg_pred = p_filt.groupby("Date", as_index=False)[["Weekly_Sales", "Predicted_Sales"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=agg_pred["Date"], y=agg_pred["Weekly_Sales"], mode="lines+markers", name="Actual"))
        fig.add_trace(go.Scatter(x=agg_pred["Date"], y=agg_pred["Predicted_Sales"], mode="lines+markers", name=f"Predicted ({model_meta['best_model']})", line=dict(dash="dash")))
        fig.update_layout(title="Test Set: Actual vs. Predicted Weekly Sales (Filtered)", xaxis_title="Date", yaxis_title="Weekly Sales ($)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader(f"Top 15 Feature Importances ({model_meta['best_model']})")
        fig_fi = px.bar(fi_df.head(15).iloc[::-1], x="Importance", y="Feature", orientation="h")
        st.plotly_chart(fig_fi, use_container_width=True)

    # 7. External Factors
    elif page == "7. External Factors":
        st.title("External Factors & Promotional Markdowns")
        st.warning(ext_sum["causation_disclaimer"])

        corr_df = pd.DataFrame(ext_sum["factor_correlations"])
        st.dataframe(corr_df, use_container_width=True)

        factor = st.selectbox("Select External Factor to Inspect", ["CPI", "Unemployment", "Fuel_Price", "Temperature", "Total_MarkDown"])
        fig = px.scatter(
            filtered_sw, x=factor, y="Weekly_Sales", color="Type", opacity=0.45,
            title=f"Store Weekly Sales vs. {factor}",
        )
        st.plotly_chart(fig, use_container_width=True)

    # 8. Business Recommendations
    elif page == "8. Business Recommendations":
        st.title("Actionable Business Recommendations")

        st.header("A. Recommendations for Current Selection")
        st.caption(
            f"Active Filters — Store Types: {', '.join(sel_types) if sel_types else 'None'} | "
            f"Stores: {len(active_stores)} selected | "
            f"Date Range: {d_start.date()} to {d_end.date()}"
        )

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
            for rec in dyn_recs:
                with st.container(border=True):
                    st.subheader(rec["area"])
                    st.markdown(f"**Observed Finding:** {rec['finding']}")
                    st.markdown(f"**Supporting Evidence:** {rec['evidence']}")
                    st.markdown(f"**Recommended Action:** {rec['recommendation']}")

        st.divider()
        st.header("B. Overall Chain-Wide Recommendations (Full Dataset)")
        st.caption(
            "These six recommendations are derived from the full 45-store, 143-week dataset "
            "and full-dataset test evaluation."
        )
        for rec in recs:
            with st.container(border=True):
                st.subheader(rec["area"])
                st.markdown(f"**Observed Finding:** {rec['finding']}")
                st.markdown(f"**Recommended Action:** {rec['recommendation']}")


if __name__ == "__main__":
    main()
