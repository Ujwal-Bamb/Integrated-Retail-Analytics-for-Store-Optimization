# Integrated Retail Analytics for Store Optimization and Demand Forecasting

End-to-end retail analytics, store segmentation, anomaly detection, and weekly demand forecasting capstone project built on multi-store weekly sales, promotional markdown, and macroeconomic datasets.

## Live Demo & Notebook

- **Live Streamlit Dashboard:** https://integrated-retail-analytics-for-store-optimization.streamlit.app/
- **Google Colab Notebook:** https://colab.research.google.com/drive/1HdKD3Y0IJ5ecOfsnkdDYbH6lMfEkpzAW?usp=sharing
- **GitHub Repository:** https://github.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization

The Colab notebook downloads all three datasets directly from this GitHub repository, so it runs without manual file uploads or Google Drive mounting.

---

## Project Screenshots

### Notebook & Pipeline Visualizations

| Chain Weekly Sales | Model Comparison (Test RMSE) |
| :---: | :---: |
| ![Chain Weekly Sales](visualizations/eda_chain_weekly_sales.png) | ![Model Comparison](visualizations/forecast_model_comparison.png) |

| Actual vs. Predicted (XGBoost) | Store Segmentation (K-Means) |
| :---: | :---: |
| ![Actual vs Predicted](visualizations/forecast_actual_vs_pred.png) | ![Store Segmentation](visualizations/store_segmentation.png) |

| Anomaly Detection | Department Co-Movement |
| :---: | :---: |
| ![Anomaly Detection](visualizations/anomaly_detection.png) | ![Department Associations](visualizations/dept_associations_heatmap.png) |

### Streamlit Dashboard Screenshots

*Pending manual capture in `visualizations/screenshots/` (not yet committed):*
1. Executive Dashboard
2. Sales Trends and EDA
3. Anomaly Detection
4. Store Segmentation
5. Department Associations
6. Demand Forecasting
7. External Factors
8. Business Recommendations

---

## Project Overview & Objectives

Retail chains experience strong weekly demand swings driven by store format, seasonality, major holidays, promotional markdowns, and local economic conditions. This project builds a complete, leakage-free analytics and forecasting pipeline to:

1. Clean, validate, and merge store, sales, and external feature datasets.
2. Uncover demand drivers through Exploratory Data Analysis (EDA), 52-week time-series decomposition, and statistical hypothesis testing.
3. Detect unusual store-weeks using Isolation Forest and robust Z-scores, separating expected holiday/promotional surges from unexpected drops and negative return adjustments.
4. Segment the 45 stores into actionable operational tiers using K-Means clustering.
5. Measure department-level weekly sales co-movement (explicitly noting that transaction-level basket data is unavailable).
6. Build and compare chronological, leakage-free weekly demand forecasting models and deliver an interactive 8-page Streamlit dashboard.

---

## Datasets & GitHub Raw URLs

All three original datasets are stored in the [`data/`](data/) directory with their original contents and column names preserved:

| Dataset File | Shape | Description | Raw GitHub URL |
| --- | --- | --- | --- |
| [`data/sales data-set.csv`](data/sales%20data-set.csv) | 421,570 x 5 | Weekly department-level sales (`Store`, `Dept`, `Date`, `Weekly_Sales`, `IsHoliday`) from `2010-02-05` to `2012-10-26` | https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/sales%20data-set.csv |
| [`data/Features data set.csv`](data/Features%20data%20set.csv) | 8,190 x 12 | Store-week `Temperature`, `Fuel_Price`, `MarkDown1`–`MarkDown5`, `CPI`, `Unemployment`, `IsHoliday` | https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/Features%20data%20set.csv |
| [`data/stores data-set.csv`](data/stores%20data-set.csv) | 45 x 3 | Store metadata (`Store`, `Type` A/B/C, `Size` in sq. ft.) | https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/stores%20data-set.csv |

---

## Technologies & Libraries Used

- **Data Processing:** Python 3, Pandas, NumPy, PyArrow
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Statistics & Time Series:** SciPy, Statsmodels (`seasonal_decompose`)
- **Machine Learning & Forecasting:** Scikit-learn, LightGBM, XGBoost, Joblib
- **Dashboard & Notebook:** Streamlit, Jupyter / Google Colab

---

## Project Folder Structure

```
├── app/
│   └── streamlit_app.py              # 8-page interactive Streamlit dashboard
├── data/
│   ├── Features data set.csv         # Original features dataset
│   ├── sales data-set.csv            # Original weekly sales dataset
│   ├── stores data-set.csv           # Original store metadata dataset
│   └── processed/                    # Local cleaned parquet output (git-ignored)
├── documentation/
│   └── methodology.md                # Data dictionary and leakage-prevention notes
├── models/
│   ├── best_forecast_model.joblib    # Saved best forecasting model (XGBoost)
│   ├── forecast_model_meta.json      # Chronological split dates, features & metrics
│   ├── store_kmeans.joblib           # Saved K-Means store segmentation model
│   └── store_scaler.joblib           # Saved StandardScaler for store clustering
├── notebooks/
│   └── Integrated_Retail_Analytics_Capstone.ipynb  # Complete Colab/Jupyter notebook
├── outputs/                          # Pipeline summaries, predictions & metrics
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

---

## Data Preparation & Analysis Methodology

- **Data Preparation (`src/data_prep.py`):** Dates are parsed with `format="%d/%m/%Y"`. `sales` is left-joined with `features` on `['Store', 'Date']` (0 `IsHoliday` mismatches) and `stores` on `['Store']`. Missing `MarkDown1`–`MarkDown5` values (pre-Nov 2011 or inactive weeks) are flagged via `Has_MarkDown` and filled with `0.0`. `CPI` and `Unemployment` have 0 missing values in the sales date range.
- **Hypothesis Testing (`src/eda_stats.py`):**
  - Holiday vs. non-holiday store weekly sales: Mann-Whitney U `p = 0.0259` (reject null at α = 0.05).
  - Store Types A, B, C: Kruskal-Wallis `p < 0.001` (significant differences across formats).
  - Store Size vs. Average Weekly Sales: Spearman `ρ = 0.8452` (`p < 0.001`).
- **Anomaly Detection (`src/anomaly_detection.py`):** Combines `IsolationForest` (`contamination=0.03`) with per-store median/MAD robust Z-scores, flagging **313 anomalous store-weeks (4.86%)** across 6,435 store-weeks and separating 1,285 negative department-week return/adjustment entries.
- **Store Segmentation (`src/segmentation.py`):** Evaluates K-Means (`k=2..6`) on store size, average sales, sales per sq. ft., coefficient of variation, holiday lift ratio, and active department count; selects **`k = 2`** (silhouette score **`0.477`**).
- **Department Associations (`src/associations.py`):** Computes Pearson correlation of weekly sales across 69 departments with sufficient coverage. Because individual customer transaction/basket data is unavailable, results reflect aggregate department sales co-movement rather than customer-level market-basket rules.
- **Demand Forecasting (`src/forecasting.py`):** Uses a strict chronological split—**Train** (`2010-02-05` to `2012-01-20`), **Validation** (`2012-01-27` to `2012-06-08`), and **Test** (`2012-06-15` to `2012-10-26`)—with strictly causal `shift(1)` lag/rolling features and train-only lag imputation.

---

## Actual Model Evaluation Results (Test Set: `2012-06-15` to `2012-10-26`)

| Model | Validation RMSE | Test MAE | Test RMSE | Test WAPE (%) | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Selected Best)** | **$3,076.69** | **$1,199.42** | **$2,547.01** | **7.62%** | **0.9865** |
| Random Forest | $3,149.88 | $1,200.23 | $2,539.91 | 7.62% | 0.9866 |
| LightGBM | $3,084.14 | $1,215.61 | $2,594.84 | 7.72% | 0.9860 |
| Ridge Regression (`alpha=100.0`) | $3,805.81 | $1,639.01 | $2,987.89 | 10.41% | 0.9815 |
| Baseline (Lag-1 Naive) | $4,117.99 | $1,526.45 | $3,433.26 | 9.69% | 0.9755 |

---

## How to Run Locally

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization.git
cd Integrated-Retail-Analytics-for-Store-Optimization
pip install -r requirements.txt
```

### 2. Run the End-to-End Analytics & Forecasting Pipeline
The pipeline automatically reads the CSVs from `data/` and regenerates `outputs/`, `models/`, and `visualizations/`:
```bash
python -m src.run_pipeline
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```
The dashboard includes 8 interactive pages: **Executive Dashboard**, **Sales Trends and EDA**, **Anomaly Detection**, **Store Segmentation**, **Department Associations**, **Demand Forecasting**, **External Factors**, and **Business Recommendations**.

### 4. Open & Run the Notebook in Google Colab
1. Open [`notebooks/Integrated_Retail_Analytics_Capstone.ipynb`](notebooks/Integrated_Retail_Analytics_Capstone.ipynb) in Google Colab (via GitHub import or upload).
2. Run **Runtime -> Run all**. The dataset loading cell fetches all three CSVs directly from the raw GitHub URLs listed above—no manual CSV upload or Google Drive mount is required.

---

## Repository & Key File Links

- **GitHub Repository:** https://github.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization
- **Submission Notebook:** [`notebooks/Integrated_Retail_Analytics_Capstone.ipynb`](notebooks/Integrated_Retail_Analytics_Capstone.ipynb)
- **Streamlit Dashboard:** [`app/streamlit_app.py`](app/streamlit_app.py)
- **Pipeline Orchestrator:** [`src/run_pipeline.py`](src/run_pipeline.py)
- **Methodology & Data Dictionary:** [`documentation/methodology.md`](documentation/methodology.md)
