"""Data loading, schema validation, merging, and cleaning for retail datasets."""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_FILENAME,
    HOLIDAY_MAP,
    MARKDOWN_COLS,
    PROCESSED_DIR,
    SALES_FILENAME,
    STORES_FILENAME,
    ensure_project_dirs,
    resolve_raw_data_dir,
)


def load_raw_datasets(raw_dir: Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three raw retail CSV files."""
    data_dir = raw_dir or resolve_raw_data_dir()
    sales = pd.read_csv(data_dir / SALES_FILENAME)
    features = pd.read_csv(data_dir / FEATURES_FILENAME)
    stores = pd.read_csv(data_dir / STORES_FILENAME)
    return sales, features, stores


def validate_and_parse(
    sales: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Validate schemas, parse dates, check duplicates and missing values."""
    expected_sales = {"Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"}
    expected_features = {
        "Store", "Date", "Temperature", "Fuel_Price",
        "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
        "CPI", "Unemployment", "IsHoliday",
    }
    expected_stores = {"Store", "Type", "Size"}

    assert expected_sales.issubset(sales.columns), "Sales schema mismatch"
    assert expected_features.issubset(features.columns), "Features schema mismatch"
    assert expected_stores.issubset(stores.columns), "Stores schema mismatch"

    sales = sales.copy()
    features = features.copy()
    stores = stores.copy()

    sales["Date"] = pd.to_datetime(sales["Date"], format="%d/%m/%Y")
    features["Date"] = pd.to_datetime(features["Date"], format="%d/%m/%Y")

    audit: Dict[str, Any] = {
        "sales_shape": list(sales.shape),
        "features_shape": list(features.shape),
        "stores_shape": list(stores.shape),
        "sales_date_min": str(sales["Date"].min().date()),
        "sales_date_max": str(sales["Date"].max().date()),
        "sales_unique_dates": int(sales["Date"].nunique()),
        "features_date_min": str(features["Date"].min().date()),
        "features_date_max": str(features["Date"].max().date()),
        "features_unique_dates": int(features["Date"].nunique()),
        "sales_exact_duplicates": int(sales.duplicated().sum()),
        "sales_key_duplicates": int(sales.duplicated(subset=["Store", "Dept", "Date"]).sum()),
        "features_key_duplicates": int(features.duplicated(subset=["Store", "Date"]).sum()),
        "stores_key_duplicates": int(stores.duplicated(subset=["Store"]).sum()),
        "negative_weekly_sales_count": int((sales["Weekly_Sales"] < 0).sum()),
        "zero_weekly_sales_count": int((sales["Weekly_Sales"] == 0).sum()),
        "features_missing_before_merge": features.isnull().sum().to_dict(),
    }
    return sales, features, stores, audit


def merge_and_clean(
    sales: pd.DataFrame,
    features: pd.DataFrame,
    stores: pd.DataFrame,
    audit: Dict[str, Any] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge sales, features, and stores, and handle missing values cleanly."""
    merged = sales.merge(features, on=["Store", "Date"], how="left", suffixes=("", "_feat"))
    holiday_mismatch = int((merged["IsHoliday"] != merged["IsHoliday_feat"]).sum())
    merged = merged.drop(columns=["IsHoliday_feat"])
    merged = merged.merge(stores, on="Store", how="left")

    missing_after_merge = merged.isnull().sum().to_dict()

    # Flag whether any promotional markdown was recorded for that store-week
    merged["Has_MarkDown"] = merged[MARKDOWN_COLS].notnull().any(axis=1).astype(int)
    # Missing markdowns correspond to weeks before Nov 2011 or inactive promotions -> 0.0
    for col in MARKDOWN_COLS:
        merged[col] = merged[col].fillna(0.0)

    # Safeguard for economic columns (0 nulls expected in sales date range)
    merged = merged.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    for col in ["CPI", "Unemployment", "Temperature", "Fuel_Price"]:
        if merged[col].isnull().any():
            merged[col] = merged.groupby("Store")[col].ffill().bfill()

    merged["Total_MarkDown"] = merged[MARKDOWN_COLS].sum(axis=1)
    merged["Is_Return_Or_Adjustment"] = (merged["Weekly_Sales"] < 0).astype(int)

    date_str = merged["Date"].dt.strftime("%Y-%m-%d")
    merged["Holiday_Name"] = date_str.map(HOLIDAY_MAP).fillna("Non-Holiday")
    merged["IsHoliday"] = merged["IsHoliday"].astype(int)

    if audit is None:
        audit = {}
    audit.update(
        {
            "merged_shape": list(merged.shape),
            "holiday_mismatch_on_merge": holiday_mismatch,
            "missing_after_merge_before_imputation": {
                k: int(v) for k, v in missing_after_merge.items() if v > 0
            },
            "missing_after_cleaning": int(merged.isnull().sum().sum()),
            "negative_markdown_rows": int((merged[MARKDOWN_COLS] < 0).any(axis=1).sum()),
        }
    )
    return merged, audit


def prepare_data(save_processed: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full data loading, validation, merging, and cleaning pipeline."""
    ensure_project_dirs()
    sales, features, stores = load_raw_datasets()
    sales, features, stores, audit = validate_and_parse(sales, features, stores)
    merged, audit = merge_and_clean(sales, features, stores, audit)

    if save_processed:
        out_path = PROCESSED_DIR / "merged_retail_data.parquet"
        merged.to_parquet(out_path, index=False)
        audit["processed_file"] = str(out_path)

    return merged, audit
