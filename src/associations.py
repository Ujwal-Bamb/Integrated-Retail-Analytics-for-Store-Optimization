"""Department-level weekly sales co-movement and correlation analysis."""

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import OUTPUTS_DIR, VIZ_DIR


def run_department_associations(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze department-level weekly sales co-movement across store-weeks.
    Note: Transaction/basket data is unavailable, so this measures aggregate
    department sales correlation rather than customer-level market-basket rules.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # Pivot (Store, Date) x Dept
    piv = df.pivot_table(index=["Store", "Date"], columns="Dept", values="Weekly_Sales", aggfunc="sum")

    # Keep departments with at least 50% non-null store-weeks
    min_obs = int(0.5 * len(piv))
    valid_depts = piv.columns[piv.notnull().sum() >= min_obs]
    piv_valid = piv[valid_depts]

    corr_mat = piv_valid.corr(method="pearson")
    corr_mat.index.name = "Dept_A"
    corr_mat.columns.name = "Dept_B"

    # Extract unique pairs (upper triangle)
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    pairs = (
        corr_mat.where(mask)
        .stack()
        .reset_index(name="Pearson_Corr")
    )
    pairs["Dept_A"] = pairs["Dept_A"].astype(int)
    pairs["Dept_B"] = pairs["Dept_B"].astype(int)
    pairs = pairs.sort_values("Pearson_Corr", ascending=False).reset_index(drop=True)

    top_pos = pairs.head(20).copy()
    top_neg = pairs.tail(15).sort_values("Pearson_Corr", ascending=True).copy()
    combined_pairs = pd.concat([top_pos, top_neg], ignore_index=True)
    combined_pairs.to_csv(OUTPUTS_DIR / "dept_correlations.csv", index=False)

    # Top 20 departments by total sales for heatmap
    top20_depts = (
        df.groupby("Dept")["Weekly_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
        .index.tolist()
    )
    top20_valid = [d for d in top20_depts if d in corr_mat.columns]
    top20_corr = corr_mat.loc[top20_valid, top20_valid]
    top20_corr.to_csv(OUTPUTS_DIR / "dept_corr_matrix.csv")

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        top20_corr,
        cmap="coolwarm",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        annot=False,
        square=True,
        ax=ax,
    )
    ax.set_title("Department Weekly Sales Co-Movement Heatmap (Top 20 Departments)")
    ax.set_xlabel("Department ID")
    ax.set_ylabel("Department ID")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "dept_associations_heatmap.png", dpi=150)
    plt.close(fig)

    summary = {
        "methodology_note": (
            "Individual transaction or basket data is not present in this dataset. "
            "Associations reflect Pearson correlation of weekly sales across store-weeks, "
            "not customer-level market-basket co-occurrence."
        ),
        "departments_analyzed": int(len(valid_depts)),
        "total_pairs_evaluated": int(len(pairs)),
        "top_10_positive_pairs": top_pos.head(10).to_dict(orient="records"),
        "top_10_negative_pairs": top_neg.head(10).to_dict(orient="records"),
    }
    with open(OUTPUTS_DIR / "associations_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
