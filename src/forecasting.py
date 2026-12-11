"""Chronological weekly demand forecasting with leakage-free validation and model comparison."""

import json
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, VIZ_DIR
from src.features import build_feature_table


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), sMAPE (%), and R2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.sum(np.abs(y_true))
    wape = float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0
    smape_denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    valid = smape_denom > 1e-6
    smape = float(100.0 * np.mean(np.abs(y_true[valid] - y_pred[valid]) / smape_denom[valid])) if valid.any() else 0.0
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "WAPE_pct": wape, "sMAPE_pct": smape, "R2": r2}


def chronological_split(
    df: pd.DataFrame, val_weeks: int = 20, test_weeks: int = 20
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Split dataset chronologically by unique weekly dates."""
    unique_dates = np.sort(df["Date"].unique())
    n_dates = len(unique_dates)
    train_end_idx = n_dates - val_weeks - test_weeks
    val_end_idx = n_dates - test_weeks

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[train_end_idx:val_end_idx])
    test_dates = set(unique_dates[val_end_idx:])

    train_df = df[df["Date"].isin(train_dates)].copy()
    val_df = df[df["Date"].isin(val_dates)].copy()
    test_df = df[df["Date"].isin(test_dates)].copy()

    split_info = {
        "train_start": str(pd.Timestamp(unique_dates[0]).date()),
        "train_end": str(pd.Timestamp(unique_dates[train_end_idx - 1]).date()),
        "val_start": str(pd.Timestamp(unique_dates[train_end_idx]).date()),
        "val_end": str(pd.Timestamp(unique_dates[val_end_idx - 1]).date()),
        "test_start": str(pd.Timestamp(unique_dates[val_end_idx]).date()),
        "test_end": str(pd.Timestamp(unique_dates[-1]).date()),
        "train_weeks": int(train_end_idx),
        "val_weeks": int(val_weeks),
        "test_weeks": int(test_weeks),
    }
    return train_df, val_df, test_df, split_info


def impute_lags_from_train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lag_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Fill missing lag/rolling values using statistics computed strictly on train_df
    to prevent any data leakage from validation or test periods.
    """
    global_mean = float(train_df["Weekly_Sales"].mean())
    store_mean = train_df.groupby("Store")["Weekly_Sales"].mean()
    sd_mean = train_df.groupby(["Store", "Dept"])["Weekly_Sales"].mean()

    def _apply(part: pd.DataFrame) -> pd.DataFrame:
        out = part.copy()
        sd_lookup = out.set_index(["Store", "Dept"]).index.map(sd_mean).to_numpy(dtype=float)
        s_lookup = out["Store"].map(store_mean).to_numpy(dtype=float)
        fallback = np.where(np.isnan(sd_lookup), np.where(np.isnan(s_lookup), global_mean, s_lookup), sd_lookup)
        out["Train_SD_Mean"] = fallback
        out["Train_Store_Mean"] = np.where(np.isnan(s_lookup), global_mean, s_lookup)
        for col in lag_cols:
            out[col] = out[col].fillna(out["Train_SD_Mean"])
        return out

    return _apply(train_df), _apply(val_df), _apply(test_df), ["Train_SD_Mean", "Train_Store_Mean"]


def run_forecasting(df: pd.DataFrame) -> Dict[str, Any]:
    """Train, tune, compare, and evaluate demand forecasting models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    feat_df, base_feature_cols = build_feature_table(df)
    train_df, val_df, test_df, split_info = chronological_split(feat_df, val_weeks=20, test_weeks=20)

    lag_cols = ["Lag_1", "Lag_2", "Lag_4", "Lag_52", "Roll_Mean_4", "Roll_Std_4", "Roll_Mean_12", "Roll_Mean_52"]
    train_df, val_df, test_df, extra_cols = impute_lags_from_train(train_df, val_df, test_df, lag_cols)
    feature_cols = base_feature_cols + extra_cols

    X_train, y_train = train_df[feature_cols], train_df["Weekly_Sales"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["Weekly_Sales"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["Weekly_Sales"].to_numpy()

    results_rows = []

    # 1. Baseline: Lag-1 Naive
    val_base_pred = val_df["Lag_1"].to_numpy()
    test_base_pred = test_df["Lag_1"].to_numpy()
    results_rows.append({"Model": "Baseline (Lag-1 Naive)", "Split": "Validation", **compute_metrics(y_val, val_base_pred)})
    results_rows.append({"Model": "Baseline (Lag-1 Naive)", "Split": "Test", **compute_metrics(y_test, test_base_pred)})

    # 2. Ridge Regression (tuned alpha on validation)
    best_ridge, best_ridge_rmse, best_alpha = None, float("inf"), 1.0
    for alpha in [1.0, 10.0, 100.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha, random_state=RANDOM_STATE))])
        pipe.fit(X_train, y_train)
        pred_v = pipe.predict(X_val)
        rmse_v = compute_metrics(y_val, pred_v)["RMSE"]
        if rmse_v < best_ridge_rmse:
            best_ridge_rmse = rmse_v
            best_ridge = pipe
            best_alpha = alpha

    results_rows.append({"Model": f"Ridge Regression (alpha={best_alpha})", "Split": "Validation", **compute_metrics(y_val, best_ridge.predict(X_val))})
    results_rows.append({"Model": f"Ridge Regression (alpha={best_alpha})", "Split": "Test", **compute_metrics(y_test, best_ridge.predict(X_test))})

    # 3. Random Forest Regressor (tuned on validation)
    best_rf, best_rf_rmse, best_rf_cfg = None, float("inf"), {}
    for cfg in [
        {"n_estimators": 80, "max_depth": 14, "min_samples_leaf": 5},
        {"n_estimators": 120, "max_depth": 18, "min_samples_leaf": 3},
    ]:
        rf = RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE, **cfg)
        rf.fit(X_train, y_train)
        rmse_v = compute_metrics(y_val, rf.predict(X_val))["RMSE"]
        if rmse_v < best_rf_rmse:
            best_rf_rmse = rmse_v
            best_rf = rf
            best_rf_cfg = cfg

    results_rows.append({"Model": "Random Forest", "Split": "Validation", **compute_metrics(y_val, best_rf.predict(X_val))})
    results_rows.append({"Model": "Random Forest", "Split": "Test", **compute_metrics(y_test, best_rf.predict(X_test))})

    # 4. LightGBM Regressor (tuned on validation)
    best_lgb, best_lgb_rmse, best_lgb_cfg = None, float("inf"), {}
    for cfg in [
        {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 127, "subsample": 0.8, "colsample_bytree": 0.8},
    ]:
        lgb = LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **cfg)
        lgb.fit(X_train, y_train)
        rmse_v = compute_metrics(y_val, lgb.predict(X_val))["RMSE"]
        if rmse_v < best_lgb_rmse:
            best_lgb_rmse = rmse_v
            best_lgb = lgb
            best_lgb_cfg = cfg

    results_rows.append({"Model": "LightGBM", "Split": "Validation", **compute_metrics(y_val, best_lgb.predict(X_val))})
    results_rows.append({"Model": "LightGBM", "Split": "Test", **compute_metrics(y_test, best_lgb.predict(X_test))})

    # 5. XGBoost Regressor (tuned on validation)
    best_xgb, best_xgb_rmse, best_xgb_cfg = None, float("inf"), {}
    for cfg in [
        {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 8, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 10, "subsample": 0.8, "colsample_bytree": 0.8},
    ]:
        xgb = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist", **cfg)
        xgb.fit(X_train, y_train)
        rmse_v = compute_metrics(y_val, xgb.predict(X_val))["RMSE"]
        if rmse_v < best_xgb_rmse:
            best_xgb_rmse = rmse_v
            best_xgb = xgb
            best_xgb_cfg = cfg

    results_rows.append({"Model": "XGBoost", "Split": "Validation", **compute_metrics(y_val, best_xgb.predict(X_val))})
    results_rows.append({"Model": "XGBoost", "Split": "Test", **compute_metrics(y_test, best_xgb.predict(X_test))})

    comp_df = pd.DataFrame(results_rows)
    comp_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    # Select best model by Validation RMSE
    candidates = {
        f"Ridge Regression (alpha={best_alpha})": (best_ridge, best_ridge_rmse),
        "Random Forest": (best_rf, best_rf_rmse),
        "LightGBM": (best_lgb, best_lgb_rmse),
        "XGBoost": (best_xgb, best_xgb_rmse),
    }
    best_model_name = min(candidates.keys(), key=lambda m: candidates[m][1])
    best_model = candidates[best_model_name][0]

    # Save best model & metadata
    joblib.dump(best_model, MODELS_DIR / "best_forecast_model.joblib")

    test_preds = best_model.predict(X_test)
    pred_out = test_df[["Store", "Dept", "Date", "Type", "IsHoliday", "Holiday_Name", "Weekly_Sales"]].copy()
    pred_out["Predicted_Sales"] = test_preds
    pred_out["Residual"] = pred_out["Weekly_Sales"] - pred_out["Predicted_Sales"]
    pred_out["Abs_Error"] = pred_out["Residual"].abs()
    pred_out.to_csv(OUTPUTS_DIR / "forecast_predictions.csv", index=False)

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.named_steps["ridge"].coef_)

    fi_df = pd.DataFrame({"Feature": feature_cols, "Importance": importances}).sort_values(
        "Importance", ascending=False
    )
    fi_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    # Charts
    test_comp = comp_df[comp_df["Split"] == "Test"].sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(test_comp["Model"], test_comp["RMSE"], color="#1f77b4")
    ax.set_title("Test Set Model Comparison (RMSE — Lower is Better)")
    ax.set_xlabel("RMSE ($)")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "forecast_model_comparison.png", dpi=150)
    plt.close(fig)

    # Chain-level actual vs predicted on Test split
    chain_test = (
        pred_out.groupby("Date", as_index=False)[["Weekly_Sales", "Predicted_Sales"]]
        .sum()
        .sort_values("Date")
    )
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(chain_test["Date"], chain_test["Weekly_Sales"] / 1e6, marker="o", label="Actual Chain Sales", linewidth=2)
    ax.plot(chain_test["Date"], chain_test["Predicted_Sales"] / 1e6, marker="s", linestyle="--", label=f"Predicted ({best_model_name})", linewidth=2)
    ax.set_title(f"Test Set Chain Weekly Sales: Actual vs. {best_model_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales ($ Millions)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "forecast_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    # Top 15 Feature Importance
    top15_fi = fi_df.head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top15_fi["Feature"], top15_fi["Importance"], color="#2ca02c")
    ax.set_title(f"Top 15 Feature Importances ({best_model_name})")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "forecast_feature_importance.png", dpi=150)
    plt.close(fig)

    test_metrics = comp_df[(comp_df["Split"] == "Test") & (comp_df["Model"] == best_model_name)].iloc[0].to_dict()
    meta = {
        "best_model": best_model_name,
        "feature_cols": feature_cols,
        "split_info": split_info,
        "best_test_metrics": test_metrics,
        "tuned_configs": {
            "ridge_alpha": best_alpha,
            "random_forest": best_rf_cfg,
            "lightgbm": best_lgb_cfg,
            "xgboost": best_xgb_cfg,
        },
    }
    with open(MODELS_DIR / "forecast_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta
