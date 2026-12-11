"""Anomaly detection separating genuine demand spikes from returns/data adjustments."""

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUTS_DIR, RANDOM_STATE, VIZ_DIR


def detect_anomalies(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect store-week anomalies using Isolation Forest and robust Z-scores."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # Record-level accounting/data flags
    neg_records = df[df["Weekly_Sales"] < 0]
    zero_records = df[df["Weekly_Sales"] == 0]

    # Store-week aggregation
    sw = (
        df.groupby(["Store", "Date", "Type", "Size", "IsHoliday", "Holiday_Name"], as_index=False)
        .agg(
            Weekly_Sales=("Weekly_Sales", "sum"),
            Total_MarkDown=("Total_MarkDown", "first"),
            Has_MarkDown=("Has_MarkDown", "first"),
            Dept_Count=("Dept", "nunique"),
        )
        .sort_values(["Store", "Date"])
        .reset_index(drop=True)
    )
    sw["Sales_Per_SqFt"] = sw["Weekly_Sales"] / sw["Size"]

    # Per-store robust Z-score (Median & MAD)
    def robust_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = np.median(np.abs(s - med))
        scale = 1.4826 * mad if mad > 0 else s.std()
        return (s - med) / (scale if scale > 0 else 1.0)

    sw["Store_Robust_Z"] = sw.groupby("Store")["Weekly_Sales"].transform(robust_z)

    # Isolation Forest on store-normalized metrics
    iso_features = sw[["Sales_Per_SqFt", "Store_Robust_Z", "Total_MarkDown", "IsHoliday"]].fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(iso_features)

    iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE)
    sw["Iso_Pred"] = iso.fit_predict(X_scaled)
    sw["Iso_Score"] = iso.decision_function(X_scaled)
    sw["Is_Anomaly"] = (sw["Iso_Pred"] == -1) | (sw["Store_Robust_Z"].abs() >= 3.5)

    def classify_anomaly(row: pd.Series) -> str:
        if not row["Is_Anomaly"]:
            return "Normal"
        if row["Store_Robust_Z"] < -2.5:
            return "Unusual Sales Drop"
        if row["IsHoliday"] == 1 or row["Holiday_Name"] in ("Thanksgiving", "Christmas"):
            return "Expected Holiday Spike"
        if row["Has_MarkDown"] == 1 and row["Total_MarkDown"] > 0:
            return "Promotional / Markdown Spike"
        return "Unusual High-Demand Week"

    sw["Anomaly_Category"] = sw.apply(classify_anomaly, axis=1)

    anomalies_df = sw[sw["Is_Anomaly"]].copy().sort_values("Store_Robust_Z", key=abs, ascending=False)
    anomalies_df.to_csv(OUTPUTS_DIR / "anomalies.csv", index=False)

    # Save full store-week anomaly table for Streamlit interactive filtering
    sw.to_csv(OUTPUTS_DIR / "store_week_anomalies.csv", index=False)

    category_counts = anomalies_df["Anomaly_Category"].value_counts().to_dict()
    summary = {
        "total_store_weeks": int(len(sw)),
        "total_anomalous_store_weeks": int(len(anomalies_df)),
        "anomaly_rate_pct": round(100.0 * len(anomalies_df) / len(sw), 2),
        "category_breakdown": {str(k): int(v) for k, v in category_counts.items()},
        "record_level_negative_sales_count": int(len(neg_records)),
        "record_level_negative_sales_min": float(neg_records["Weekly_Sales"].min()) if len(neg_records) else 0.0,
        "record_level_zero_sales_count": int(len(zero_records)),
        "top_5_positive_anomalies": anomalies_df.sort_values("Store_Robust_Z", ascending=False)
        .head(5)[["Store", "Date", "Weekly_Sales", "Store_Robust_Z", "Holiday_Name", "Anomaly_Category"]]
        .assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
        "top_5_negative_anomalies": anomalies_df.sort_values("Store_Robust_Z", ascending=True)
        .head(5)[["Store", "Date", "Weekly_Sales", "Store_Robust_Z", "Holiday_Name", "Anomaly_Category"]]
        .assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
    }

    with open(OUTPUTS_DIR / "anomaly_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Visualization: Chain-level & Store-week scatter of Robust Z vs Sales
    fig, ax = plt.subplots(figsize=(11, 5))
    normal = sw[~sw["Is_Anomaly"]]
    anom = sw[sw["Is_Anomaly"]]
    ax.scatter(normal["Date"], normal["Weekly_Sales"] / 1e6, alpha=0.25, s=12, color="#4c72b0", label="Normal Store-Week")
    for cat, color in [
        ("Expected Holiday Spike", "#d62728"),
        ("Promotional / Markdown Spike", "#ff7f0e"),
        ("Unusual High-Demand Week", "#9467bd"),
        ("Unusual Sales Drop", "#17becf"),
    ]:
        sub = anom[anom["Anomaly_Category"] == cat]
        if len(sub):
            ax.scatter(sub["Date"], sub["Weekly_Sales"] / 1e6, s=35, color=color, label=cat, alpha=0.85)
    ax.set_title("Store-Week Sales Anomaly Detection (Isolation Forest + Robust Z-Score)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Store Weekly Sales ($ Millions)")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "anomaly_detection.png", dpi=150)
    plt.close(fig)

    return summary
