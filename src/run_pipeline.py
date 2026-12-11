"""End-to-end pipeline runner for Integrated Retail Analytics."""

import json
import time

from src.anomaly_detection import detect_anomalies
from src.associations import run_department_associations
from src.config import OUTPUTS_DIR
from src.data_prep import prepare_data
from src.eda_stats import run_eda_and_stats
from src.external_factors import run_external_factors_analysis
from src.forecasting import run_forecasting
from src.recommendations import generate_recommendations
from src.segmentation import run_store_segmentation
from src.time_series import run_time_series_analysis


def main() -> None:
    t0 = time.time()
    print("[1/8] Preparing and cleaning datasets...")
    df, audit = prepare_data(save_processed=True)
    with open(OUTPUTS_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("[2/8] Running EDA and hypothesis tests...")
    eda_res = run_eda_and_stats(df)

    print("[3/8] Running anomaly detection...")
    anomaly_res = detect_anomalies(df)

    print("[4/8] Running time-series analysis...")
    ts_res = run_time_series_analysis(df)

    print("[5/8] Running store segmentation...")
    seg_res = run_store_segmentation(df)

    print("[6/8] Running department association analysis...")
    assoc_res = run_department_associations(df)

    print("[7/8] Running external factors analysis...")
    ext_res = run_external_factors_analysis(df)

    print("[8/8] Training and evaluating demand forecasting models...")
    forecast_res = run_forecasting(df)

    generate_recommendations(
        eda_res, anomaly_res, ts_res, seg_res, assoc_res, ext_res, forecast_res
    )

    elapsed = time.time() - t0
    print(f"Pipeline completed in {elapsed:.1f}s.")
    print(f"Best forecasting model: {forecast_res['best_model']}")
    print("Test metrics:", forecast_res["best_test_metrics"])


if __name__ == "__main__":
    main()
