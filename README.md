# Integrated Retail Analytics for Store Optimization and Demand Forecasting

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20%26%20Clustering-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting-189FDD)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Forecasting-02569B)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://integrated-retail-analytics-for-store-optimization.streamlit.app/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)](https://drive.google.com/file/d/1ShSab67uGLJ0ez--B-lEm9e6jyy_IeZT/view?usp=drive_link)

An end-to-end retail analytics, store optimization, and weekly demand forecasting solution built on multi-store sales, promotional markdown, and macroeconomic data across **45 stores** and **81 departments**.

**Project Type:** `Supervised Machine Learning / Time-Series Forecasting / Unsupervised Learning (Clustering)`

---

## Live Demo & Notebook

| Resource | Link |
| --- | --- |
| **Live Streamlit Dashboard** | https://integrated-retail-analytics-for-store-optimization.streamlit.app/ |
| **Google Colab Notebook** | https://drive.google.com/file/d/1ShSab67uGLJ0ez--B-lEm9e6jyy_IeZT/view?usp=drive_link |
| **GitHub Repository** | https://github.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization |

---

## Project Overview & Business Problem

Multi-store retail chains experience strong weekly demand swings driven by store format, floor space, holiday calendars, promotional markdowns, and regional economic conditions. Without accurate **Weekly_Sales** forecasts and store-level diagnostics, planners risk stockouts during Thanksgiving and pre-Christmas peaks or excess inventory during slower post-holiday periods.

### Objectives & Key Capabilities
- **Data Integration & Auditing:** Validate schemas, parse `DD/MM/YYYY` dates, merge store/feature/sales tables, flag pre-November 2011 missing markdowns, and separate negative return/adjustment entries.
- **EDA & Statistical Testing:** Quantify store-format, store-size, and holiday effects using non-parametric hypothesis tests (Mann-Whitney U, Kruskal-Wallis H, Spearman rank correlation).
- **Anomaly Detection:** Flag unusual store-weeks using `IsolationForest` and per-store robust Z-scores, distinguishing expected holiday surges from operational drops.
- **Store Segmentation:** Group the 45 stores into actionable operational tiers using K-Means clustering.
- **Department Co-Movement:** Measure aggregate department-level weekly sales correlations across stores.
- **Leakage-Free Demand Forecasting:** Train and compare chronological forecasting models using strictly causal `shift(1)` lag and rolling features.
- **Interactive Decision Support:** Deliver an 8-page Streamlit dashboard with global Store Type, Store ID, and Date Range filters.

---

## End-to-End Project Workflow

```text
Data Collection (3 CSVs)
  ──▶ Data Cleaning & Integration (Date parsing, left joins, Has_MarkDown, return flags)
  ──▶ EDA & Statistical Analysis (15 charts, 52-week decomposition, 3 hypothesis tests)
  ──▶ Anomaly Detection (Isolation Forest + per-store robust Z-score)
  ──▶ Store Segmentation (K-Means clustering, silhouette evaluation)
  ──▶ Department Associations (Store-week Pearson correlation matrix)
  ──▶ External Factors (CPI, Unemployment, Fuel_Price, Temperature, MarkDown1–5)
  ──▶ Demand Forecasting (Chronological split, causal lags, XGBoost / RF / LightGBM / Ridge)
  ──▶ Business Recommendations (Chain-wide & filter-aware operational actions)
  ──▶ Streamlit Dashboard (8 interactive pages)
```

---

## Datasets & Raw GitHub Links

All three original datasets are stored in [`data/`](data/) with their original contents and column names preserved:

| Dataset File | Shape | Date Coverage | Description | Raw GitHub URL |
| --- | --- | --- | --- | --- |
| [`data/sales data-set.csv`](data/sales%20data-set.csv) | 421,570 × 5 | `2010-02-05` to `2012-10-26` | Weekly department sales (`Store`, `Dept`, `Date`, `Weekly_Sales`, `IsHoliday`) | [Raw CSV](https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/sales%20data-set.csv) |
| [`data/Features data set.csv`](data/Features%20data%20set.csv) | 8,190 × 12 | `2010-02-05` to `2013-07-26` | Store-week `Temperature`, `Fuel_Price`, `MarkDown1`–`MarkDown5`, `CPI`, `Unemployment`, `IsHoliday` | [Raw CSV](https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/Features%20data%20set.csv) |
| [`data/stores data-set.csv`](data/stores%20data-set.csv) | 45 × 3 | Static | Store metadata (`Store`, `Type` A/B/C, `Size` in sq. ft.) | [Raw CSV](https://raw.githubusercontent.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization/main/data/stores%20data-set.csv) |

---

## Methodology & Key Findings

### 1. EDA & Statistical Hypothesis Testing
- **Holiday vs. Non-Holiday Sales:** Store weekly sales are significantly higher during holiday weeks (Mann-Whitney U `p = 0.0259`, reject $H_0$ at $\alpha = 0.05$).
- **Store Format Differences:** Store Types **A**, **B**, and **C** differ significantly in weekly sales distributions (Kruskal-Wallis `p < 0.001`).
- **Store Size vs. Sales:** Floor area (**Size**) strongly correlates with average store weekly sales (Spearman $\rho = 0.8452$, `p < 0.001`).

### 2. Anomaly Detection
- Evaluated **6,435 store-weeks** using `IsolationForest` (`contamination=0.03`) and per-store median/MAD robust Z-scores.
- Flagged **313 anomalous store-weeks (4.86%)**, separating expected Thanksgiving and pre-Christmas surges from rare unexpected sales drops, alongside **1,285** negative department-week return/adjustment records.

### 3. Store Segmentation (K-Means Clustering)
- Clustered all **45 stores** on **Size**, average weekly sales, sales per sq. ft., coefficient of variation, holiday lift ratio, and active department count.
- **Optimal Clusters:** `k = 2` (silhouette score **~0.477**), separating high-volume Type A/B flagship stores from compact, high-sales-density stores.

### 4. Department-Level Association Analysis
- Computed Pearson correlations of weekly sales across **69 departments** with sufficient store-week coverage.
- **Limitation:** Because individual customer transaction or receipt-level basket data is unavailable, these results measure **aggregate department weekly sales co-movement**, not customer-level market-basket association rules.

### 5. External Factor Analysis
- Examined **Temperature**, **Fuel_Price**, **CPI**, **Unemployment**, and **MarkDown1–5** against **Weekly_Sales**.
- **Limitation:** Observed correlations reflect statistical association rather than causal impact, as macroeconomic indicators vary by region and markdowns often coincide with peak seasonal weeks.

### 6. Weekly Demand Forecasting & Evaluation
- **Chronological Split:** Train (`2010-02-05` to `2012-01-20`), Validation (`2012-01-27` to `2012-06-08`), and Test (`2012-06-15` to `2012-10-26`).
- **Leakage Prevention:** All lag (`Lag_1`, `Lag_2`, `Lag_4`, `Lag_52`) and rolling (`Roll_Mean_4`, `Roll_Std_4`, `Roll_Mean_12`, `Roll_Mean_52`) features use `shift(1)` per `(Store, Dept)`, with missing initial lags imputed using training-split-only means.
- **Selected Model (XGBoost):** Achieved **MAE `$1,198.40`**, **RMSE `$2,552.71`**, **WAPE `7.61%`**, and **R² `0.9865`** on the held-out Test set—a **25.65% RMSE improvement** over the Lag-1 Naive baseline.

---

## Interactive Dashboard Gallery

The 8-page Streamlit application ([`app/streamlit_app.py`](app/streamlit_app.py)) connects directly to the saved pipeline outputs and trained models with global **Store Type**, **Store ID**, and **Date Range** filters.

| 1. Executive Dashboard | 2. Sales Trends & EDA |
| :---: | :---: |
| ![Executive Dashboard](visualizations/screenshots/01_executive_dashboard.png) | ![Sales Trends and EDA](visualizations/screenshots/02_sales_trends_eda.png) |

| 3. Anomaly Detection | 4. Store Segmentation |
| :---: | :---: |
| ![Anomaly Detection](visualizations/screenshots/03_anomaly_detection.png) | ![Store Segmentation](visualizations/screenshots/04_store_segmentation.png) |

| 5. Department Associations | 6. Demand Forecasting |
| :---: | :---: |
| ![Department Associations](visualizations/screenshots/05_department_associations.png) | ![Demand Forecasting](visualizations/screenshots/06_demand_forecasting.png) |

| 7. External Factors | 8. Business Recommendations |
| :---: | :---: |
| ![External Factors](visualizations/screenshots/07_external_factors.png) | ![Business Recommendations](visualizations/screenshots/08_business_recommendations.png) |

### Key Analytical Visualizations

| Chain Weekly Sales (2010–2012) | Seasonal Decomposition (52-Week) |
| :---: | :---: |
| ![Chain Weekly Sales](visualizations/eda_chain_weekly_sales.png) | ![Seasonal Decomposition](visualizations/time_series_decomposition.png) |

---

## Repository Structure

```text
├── app/
│   └── streamlit_app.py                  # 8-page interactive Streamlit dashboard
├── data/
│   ├── Features data set.csv             # Original features dataset
│   ├── sales data-set.csv                # Original weekly sales dataset
│   ├── stores data-set.csv               # Original store metadata dataset
│   └── processed/                        # Cleaned parquet output (git-ignored)
├── documentation/
│   └── methodology.md                    # Data dictionary & leakage-prevention notes
├── models/
│   ├── best_forecast_model.joblib        # Saved XGBoost forecasting model
│   ├── forecast_model_meta.json          # Split dates, features & test metrics
│   ├── store_kmeans.joblib               # Saved K-Means store clustering model
│   └── store_scaler.joblib               # Saved StandardScaler for clustering
├── notebooks/
│   └── Integrated_Retail_Analytics_Capstone.ipynb  # Audited & validated Colab notebook
├── outputs/                              # Pipeline summaries, predictions & metrics
├── src/                                  # Modular analytics & forecasting pipeline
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
├── visualizations/
│   ├── screenshots/                      # 8 Streamlit dashboard screenshots
│   └── *.png                             # Pipeline & EDA charts
├── requirements.txt
└── README.md
```

---

## Running Locally & in Google Colab

### 1. Local Setup & Pipeline Execution
```bash
git clone https://github.com/Ujwal-Bamb/Integrated-Retail-Analytics-for-Store-Optimization.git
cd Integrated-Retail-Analytics-for-Store-Optimization
pip install -r requirements.txt
python -m src.run_pipeline
```

### 2. Launch the Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 3. Run in Google Colab
Open the [Google Colab Notebook](https://drive.google.com/file/d/1ShSab67uGLJ0ez--B-lEm9e6jyy_IeZT/view?usp=drive_link) and select **Runtime → Run all**. The notebook loads all three CSVs directly from this GitHub repository, requiring no manual uploads or Google Drive mounting.

---

## Limitations & Future Improvements

- **Forecast Horizon:** Current lag features (`Lag_1`) target 1-week-ahead operational forecasting; future work can extend to multi-horizon (4–12 week) quantile forecasts.
- **Transaction-Level Data:** Adding SKU-level POS receipt data would enable true customer market-basket association rules alongside department co-movement.
- **Causal Promotional Testing:** Controlled store-level A/B tests on **MarkDown1–5** would isolate true promotional lift from holiday seasonality.

## Conclusion

This project delivers a reproducible, leakage-free retail analytics and demand forecasting system—combining statistical hypothesis testing, anomaly detection, store segmentation, XGBoost forecasting (`7.61%` WAPE, `0.9865` R²), and an interactive Streamlit dashboard to support inventory, staffing, and merchandising decisions.
