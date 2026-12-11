"""Feature engineering module with strict chronological leakage prevention."""

from typing import List, Tuple

import numpy as np
import pandas as pd


def add_calendar_and_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, cyclical seasonality, and holiday indicator features."""
    out = df.copy()
    out["Year"] = out["Date"].dt.year
    out["Month"] = out["Date"].dt.month
    out["WeekOfYear"] = out["Date"].dt.isocalendar().week.astype(int)
    out["Quarter"] = out["Date"].dt.quarter
    out["DayOfYear"] = out["Date"].dt.dayofyear

    # Cyclical encoding for week and month
    out["Week_Sin"] = np.sin(2 * np.pi * out["WeekOfYear"] / 52.0)
    out["Week_Cos"] = np.cos(2 * np.pi * out["WeekOfYear"] / 52.0)
    out["Month_Sin"] = np.sin(2 * np.pi * out["Month"] / 12.0)
    out["Month_Cos"] = np.cos(2 * np.pi * out["Month"] / 12.0)

    # Specific holiday indicators
    out["Is_SuperBowl"] = (out["Holiday_Name"] == "Super Bowl").astype(int)
    out["Is_LaborDay"] = (out["Holiday_Name"] == "Labor Day").astype(int)
    out["Is_Thanksgiving"] = (out["Holiday_Name"] == "Thanksgiving").astype(int)
    out["Is_Christmas"] = (out["Holiday_Name"] == "Christmas").astype(int)

    # Pre-holiday week indicator (1 week before a holiday week in the dataset)
    holiday_dates = set(out.loc[out["IsHoliday"] == 1, "Date"].unique())
    pre_holiday_dates = {d - pd.Timedelta(days=7) for d in holiday_dates}
    out["Is_PreHoliday"] = out["Date"].isin(pre_holiday_dates).astype(int)

    return out


def add_store_and_markdown_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode store type and add transformed size and markdown features."""
    out = df.copy()
    type_map = {"A": 3, "B": 2, "C": 1}
    out["Type_Code"] = out["Type"].map(type_map).fillna(0).astype(int)
    out["Is_Type_A"] = (out["Type"] == "A").astype(int)
    out["Is_Type_B"] = (out["Type"] == "B").astype(int)
    out["Is_Type_C"] = (out["Type"] == "C").astype(int)
    out["Log_Size"] = np.log1p(out["Size"].clip(lower=0))
    out["Log_Total_MarkDown"] = np.log1p(out["Total_MarkDown"].clip(lower=0))
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create strictly causal lag and rolling features per (Store, Dept).
    All rolling windows are shifted by 1 week so current/future sales never leak.
    """
    out = df.sort_values(["Store", "Dept", "Date"]).copy()
    grp = out.groupby(["Store", "Dept"])["Weekly_Sales"]

    out["Lag_1"] = grp.shift(1)
    out["Lag_2"] = grp.shift(2)
    out["Lag_4"] = grp.shift(4)
    out["Lag_52"] = grp.shift(52)

    shifted = grp.shift(1)
    out["Roll_Mean_4"] = shifted.groupby([out["Store"], out["Dept"]]).transform(
        lambda s: s.rolling(window=4, min_periods=1).mean()
    )
    out["Roll_Std_4"] = shifted.groupby([out["Store"], out["Dept"]]).transform(
        lambda s: s.rolling(window=4, min_periods=1).std()
    ).fillna(0.0)
    out["Roll_Mean_12"] = shifted.groupby([out["Store"], out["Dept"]]).transform(
        lambda s: s.rolling(window=12, min_periods=1).mean()
    )
    out["Roll_Mean_52"] = shifted.groupby([out["Store"], out["Dept"]]).transform(
        lambda s: s.rolling(window=52, min_periods=1).mean()
    )
    return out


def build_feature_table(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Apply all feature engineering steps and return (df, feature_cols)."""
    feat_df = add_calendar_and_holiday_features(df)
    feat_df = add_store_and_markdown_features(feat_df)
    feat_df = add_lag_and_rolling_features(feat_df)

    feature_cols = [
        "Store", "Dept", "Size", "Log_Size", "Type_Code",
        "Is_Type_A", "Is_Type_B", "Is_Type_C",
        "Year", "Month", "WeekOfYear", "Quarter", "DayOfYear",
        "Week_Sin", "Week_Cos", "Month_Sin", "Month_Cos",
        "IsHoliday", "Is_PreHoliday",
        "Is_SuperBowl", "Is_LaborDay", "Is_Thanksgiving", "Is_Christmas",
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
        "Total_MarkDown", "Has_MarkDown", "Log_Total_MarkDown",
        "Lag_1", "Lag_2", "Lag_4", "Lag_52",
        "Roll_Mean_4", "Roll_Std_4", "Roll_Mean_12", "Roll_Mean_52",
    ]
    return feat_df, feature_cols
