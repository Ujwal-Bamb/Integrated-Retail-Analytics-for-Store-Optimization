"""Store segmentation using K-Means clustering and silhouette evaluation."""

import json
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, VIZ_DIR


def run_store_segmentation(df: pd.DataFrame) -> Dict[str, Any]:
    """Cluster the 45 stores using sales performance and store characteristics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    sw = df.groupby(["Store", "Date", "Type", "Size", "IsHoliday"], as_index=False)["Weekly_Sales"].sum()

    store_stats = (
        sw.groupby(["Store", "Type", "Size"], as_index=False)["Weekly_Sales"]
        .agg(
            Total_Sales="sum",
            Avg_Weekly_Sales="mean",
            Std_Weekly_Sales="std",
        )
    )
    store_stats["CV_Sales"] = store_stats["Std_Weekly_Sales"] / store_stats["Avg_Weekly_Sales"]
    store_stats["Sales_Per_SqFt"] = store_stats["Avg_Weekly_Sales"] / store_stats["Size"]

    hol_mean = sw[sw["IsHoliday"] == 1].groupby("Store")["Weekly_Sales"].mean()
    non_hol_mean = sw[sw["IsHoliday"] == 0].groupby("Store")["Weekly_Sales"].mean()
    holiday_lift = (hol_mean / non_hol_mean).rename("Holiday_Lift_Ratio").reset_index()

    dept_counts = df.groupby("Store")["Dept"].nunique().rename("Active_Depts").reset_index()

    store_df = store_stats.merge(holiday_lift, on="Store", how="left").merge(dept_counts, on="Store", how="left")

    cluster_cols = [
        "Size",
        "Avg_Weekly_Sales",
        "Sales_Per_SqFt",
        "CV_Sales",
        "Holiday_Lift_Ratio",
        "Active_Depts",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(store_df[cluster_cols])

    k_scores = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_scores.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})

    best_k_entry = max(k_scores, key=lambda d: d["silhouette"])
    best_k = best_k_entry["k"]

    final_km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
    store_df["Cluster"] = final_km.fit_predict(X_scaled)

    # Order clusters by Avg_Weekly_Sales descending for readable segment names
    cluster_order = (
        store_df.groupby("Cluster")["Avg_Weekly_Sales"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rank_map = {old_c: new_idx for new_idx, old_c in enumerate(cluster_order)}
    store_df["Cluster"] = store_df["Cluster"].map(rank_map)

    segment_names = {
        0: "Tier 1: High-Volume Flagship Stores",
        1: "Tier 2: Mid-Size Steady Performers",
        2: "Tier 3: Compact / Neighborhood Stores",
        3: "Tier 4: Specialized / Niche Stores",
    }
    store_df["Segment_Name"] = store_df["Cluster"].map(
        lambda c: segment_names.get(c, f"Segment {c + 1}")
    )

    store_df.to_csv(OUTPUTS_DIR / "store_segments.csv", index=False)
    joblib.dump(final_km, MODELS_DIR / "store_kmeans.joblib")
    joblib.dump(scaler, MODELS_DIR / "store_scaler.joblib")

    cluster_profiles = (
        store_df.groupby(["Cluster", "Segment_Name"], as_index=False)
        .agg(
            Store_Count=("Store", "count"),
            Avg_Size=("Size", "mean"),
            Avg_Weekly_Sales=("Avg_Weekly_Sales", "mean"),
            Avg_Sales_Per_SqFt=("Sales_Per_SqFt", "mean"),
            Avg_Holiday_Lift=("Holiday_Lift_Ratio", "mean"),
            Avg_CV=("CV_Sales", "mean"),
            Types=("Type", lambda s: {str(k): int(v) for k, v in s.value_counts().items()}),
        )
    )

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ks = [d["k"] for d in k_scores]
    sils = [d["silhouette"] for d in k_scores]
    axes[0].plot(ks, sils, marker="o", color="#1f77b4", linewidth=2)
    axes[0].axvline(best_k, color="#d62728", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("Silhouette Score by Number of Clusters (k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend()

    sns.scatterplot(
        data=store_df,
        x="Size",
        y="Avg_Weekly_Sales",
        hue="Segment_Name",
        style="Type",
        s=90,
        ax=axes[1],
    )
    axes[1].set_title("Store Segments: Size vs. Average Weekly Sales")
    axes[1].set_ylabel("Avg Weekly Sales ($)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "store_segmentation.png", dpi=150)
    plt.close(fig)

    summary = {
        "best_k": int(best_k),
        "best_silhouette": float(best_k_entry["silhouette"]),
        "k_evaluation": k_scores,
        "cluster_profiles": cluster_profiles.to_dict(orient="records"),
    }
    with open(OUTPUTS_DIR / "segmentation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
