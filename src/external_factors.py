"""External factors analysis (CPI, Unemployment, Fuel_Price, Temperature, MarkDowns)."""

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import ECONOMIC_COLS, MARKDOWN_COLS, OUTPUTS_DIR, VIZ_DIR


def run_external_factors_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze correlations and patterns between Weekly_Sales and external variables."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    sw = (
        df.groupby(
            ["Store", "Date", "Type", "Size", "IsHoliday"] + ECONOMIC_COLS + MARKDOWN_COLS + ["Total_MarkDown", "Has_MarkDown"],
            as_index=False,
        )["Weekly_Sales"]
        .sum()
    )
    sw.to_csv(OUTPUTS_DIR / "store_week_external.csv", index=False)

    factors = ECONOMIC_COLS + MARKDOWN_COLS + ["Total_MarkDown", "Size"]
    corr_rows = []
    for col in factors:
        valid = sw[[col, "Weekly_Sales"]].dropna()
        pr, pp = stats.pearsonr(valid[col], valid["Weekly_Sales"])
        sr, sp = stats.spearmanr(valid[col], valid["Weekly_Sales"])
        corr_rows.append(
            {
                "factor": col,
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
            }
        )

    # Markdown active vs inactive comparison (only for weeks >= Nov 2011 or overall)
    md_active = sw.loc[sw["Has_MarkDown"] == 1, "Weekly_Sales"]
    md_inactive = sw.loc[sw["Has_MarkDown"] == 0, "Weekly_Sales"]
    u_md, p_md = stats.mannwhitneyu(md_active, md_inactive, alternative="two-sided")

    # Correlation heatmap
    corr_cols = ["Weekly_Sales", "Size"] + ECONOMIC_COLS + ["Total_MarkDown", "IsHoliday"]
    corr_mat = sw[corr_cols].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Spearman Correlation: Store Weekly Sales vs. External & Store Factors")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "external_factors_corr.png", dpi=150)
    plt.close(fig)

    summary = {
        "causation_disclaimer": (
            "Observed correlations indicate statistical association, not causal impact. "
            "Macroeconomic variables vary across regions and time, and markdowns are "
            "often scheduled during peak seasonal periods."
        ),
        "factor_correlations": corr_rows,
        "markdown_active_mean_sales": float(md_active.mean()),
        "markdown_inactive_mean_sales": float(md_inactive.mean()),
        "markdown_mann_whitney_p": float(p_md),
    }

    with open(OUTPUTS_DIR / "external_factors.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
