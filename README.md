# Integrated Retail Analytics for Store Optimization and Demand Forecasting

End-to-end retail analytics, store segmentation, anomaly detection, and weekly demand forecasting capstone project built on multi-store weekly sales, promotional markdown, and macroeconomic datasets.

## Project Structure

```
├── app/
│   └── streamlit_app.py              # 8-page interactive Streamlit dashboard
├── data/
│   ├── raw/                          # Optional raw CSV location
│   └── processed/                    # Cleaned merged parquet dataset (git-ignored)
├── documentation/
│   └── methodology.md                # Data dictionary and leakage-prevention notes
├── models/
│   ├── best_forecast_model.joblib    # Saved best demand forecasting model (XGBoost)
│   ├── forecast_model_meta.json      # Split dates, features, and test metrics
│   ├── store_kmeans.joblib           # Saved K-Means store segmentation model
│   └── store_scaler.joblib           # Saved StandardScaler for store clustering
├── notebooks/
│   └── Integrated_Retail_Analytics_Capstone.ipynb  # Executable Colab/Jupyter notebook
├── outputs/                          # Pipeline summaries, predictions, and metrics
├── src/                              # Modular Python analytics & forecasting pipeline
│   ├── config.py
│   ├── data_prep.py
│   ├── features.py
│   ├── eda_stats.py
│   ├── anomaly_detection.py
│   ├── time_series.py
│   ├── segmentation.py
│   ├── associations.py
│   ├── external_factors.py
│   ├── forecasting.py
│   ├── recommendations.py
│   └── run_pipeline.py
├── visualizations/                   # Saved high-resolution analysis charts
├── requirements.txt
└── README.md
```

## Key Verified Results

- **Dataset Scope:** 421,570 weekly records across 45 stores and 81 departments (`2010-02-05` to `2012-10-26`).
- **Hypothesis Testing:**
  - Holiday weeks vs. non-holiday weeks: Mann-Whitney U `p = 0.0259` (reject null at α = 0.05).
  - Store Types (A, B, C): Kruskal-Wallis `p < 0.001` (significant differences across store formats).
  - Store Size vs. Average Weekly Sales: Spearman `ρ = 0.8452` (`p < 0.001`).
- **Anomaly Detection:** Flagged 313 anomalous store-weeks (4.86% of 6,435 store-weeks), separating expected holiday/promotional spikes from unusual drops and 1,285 negative return/adjustment entries.
- **Store Segmentation:** K-Means clustering identified `k = 2` distinct store tiers (silhouette score `0.477`).
- **Demand Forecasting (Chronological Test Split: `2012-06-15` to `2012-10-26`):**
  - **XGBoost (Best on Validation RMSE):** Test MAE `$1,199.42`, RMSE `$2,547.01`, WAPE `7.62%`, R² `0.9865`.
  - **Random Forest:** Test MAE `$1,200.23`, RMSE `$2,539.91`, WAPE `7.62%`, R² `0.9866`.
  - **LightGBM:** Test MAE `$1,215.61`, RMSE `$2,594.84`, WAPE `7.72%`, R² `0.9860`.
  - **Ridge Regression (alpha=100.0):** Test MAE `$1,639.01`, RMSE `$2,987.89`, WAPE `10.41%`, R² `0.9815`.
  - **Baseline (Lag-1 Naive):** Test MAE `$1,526.45`, RMSE `$3,433.26`, WAPE `9.69%`, R² `0.9755`.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline
Place the three CSV files (`sales data-set.csv`, `Features data set.csv`, `stores data-set.csv`) in `Retail Datsets/` or `data/raw/`, then run:
```bash
python -m src.run_pipeline
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 4. Run the Notebook (Local or Google Colab)
Open `notebooks/Integrated_Retail_Analytics_Capstone.ipynb` in Jupyter or Google Colab. The dataset loader cell automatically checks local folders and includes commented Google Drive / `files.upload()` instructions for Colab.
