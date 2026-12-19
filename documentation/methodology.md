
# Methodology & Data Dictionary

## 1. Datasets

The project integrates three Walmart historical datasets:

- `sales data-set.csv`: Weekly department-level sales (`Store`, `Dept`, `Date`, `Weekly_Sales`, `IsHoliday`).
- `Features data set.csv`: Store-week environmental, promotional markdown, and macroeconomic features (`Temperature`, `Fuel_Price`, `MarkDown1`–`MarkDown5`, `CPI`, `Unemployment`, `IsHoliday`).
- `stores data-set.csv`: Store metadata (`Store`, `Type`, `Size`).

The source data contains 45 stores and 81 departments. The sales table contains 421,570 department-week records, the features table contains 8,190 store-week records, and the store metadata table contains 45 records.

## 2. Data Preparation & Leakage Prevention

- Dates are parsed with `DD/MM/YYYY` (`format="%d/%m/%Y"`).
- `sales` is left-joined with `features` on `['Store', 'Date']` and `stores` on `['Store']`.
- Missing `MarkDown1`–`MarkDown5` values (primarily prior to November 2011) are flagged via `Has_MarkDown` and filled with `0.0`. The flag preserves information about whether markdown data was available; a filled zero is not interpreted as proof that no promotion occurred.
- The integrated data is checked for missing values, duplicates, date coverage, and consistency of holiday indicators.
- Negative weekly sales are retained and treated as possible returns or accounting adjustments rather than silently converted to positive sales.
- Chronological train, validation, and test splits are strictly ordered by `Date`.
- Lag (`Lag_1`, `Lag_2`, `Lag_4`, `Lag_52`) and rolling features (`Roll_Mean_4`, `Roll_Std_4`, `Roll_Mean_12`, `Roll_Mean_52`) are shifted by at least one week (`shift(1)`) within each `(Store, Dept)` series. Initial missing lag values are imputed using training-split-only means.
- No future target values are used to construct features for the same prediction week.

## 3. Exploratory Data Analysis & Statistical Tests

Exploratory analysis examines weekly sales over time, store types, store size, departments, and holiday periods. Aggregations are performed at appropriate levels (week, store, or department) to avoid treating every row as an independent customer transaction.

The notebook uses the following statistical tests and association measures:

- **Holiday vs. non-holiday sales:** Mann–Whitney U test; reported p-value = 0.0259.
- **Sales differences across store types A, B, and C:** Kruskal–Wallis test; reported p-value < 0.001.
- **Store size vs. average weekly sales:** Spearman rank correlation; reported ρ = 0.8452 and p-value = 2.82e-13.

These tests indicate statistical associations in the observed data. They do not establish that a holiday, store type, or store size causes a particular sales outcome.

## 4. Anomaly Detection

The anomaly analysis combines two complementary methods:

1. **Isolation Forest:** An unsupervised outlier-detection model used to flag unusual store-week sales patterns.
2. **Robust Z-score:** A robust statistical score based on the median and median absolute deviation (MAD), used to identify unusually high or low sales relative to a store's typical pattern.

The analysis evaluates 6,435 store-week observations and flags 313 observations (approximately 4.86%) as anomalous under the configured approach.

Flagged observations are treated as review candidates, not confirmed errors. Large seasonal or holiday-related increases (for example, around Thanksgiving and the pre-Christmas period) may be legitimate demand spikes. Operational users should investigate flagged weeks alongside the calendar, promotions, local events, and source records before taking action.

## 5. Store Segmentation

Store segmentation is an **unsupervised learning** task. The notebook constructs store-level behavioural and scale features, including:

- Store size (square feet)
- Average weekly sales
- Sales per square foot
- Sales variability (coefficient of variation)
- Holiday lift ratio
- Number of active departments

The features are standardized using `StandardScaler` before clustering so that variables with larger numeric scales do not dominate distance calculations. Candidate K-Means solutions for k values from 2 through 6 are evaluated; k = 2 is selected, with a reported silhouette score of approximately 0.477.

The resulting clusters provide a compact way to compare stores with different scale and sales characteristics. Cluster IDs are algorithmic labels, not quality grades or permanent business categories. Interpret each segment using its underlying feature profile, and re-evaluate the segmentation when new periods or stores are added.

## 6. Department-Level Association Analysis

The dataset does not contain customer-level receipts, basket IDs, or item-level purchase records. Therefore, this project does **not** perform conventional market basket analysis and does not calculate transaction-level association-rule metrics such as support, confidence, or lift.

Instead, the notebook performs **department-level sales association analysis** using aggregated weekly sales. Pearson correlations are calculated across aggregate weekly sales series for 69 departments with sufficient data coverage. The resulting relationships help identify departments whose sales move together over time.

These are time-series co-movement patterns, not evidence that customers purchased products from the departments in the same shopping basket. Correlation can also reflect common seasonality, promotions, or broader demand changes.

## 7. External-Factor Analysis

The notebook explores relationships between weekly sales and available external variables, including:

- Temperature
- Fuel price
- Consumer Price Index (CPI)
- Unemployment
- Markdown variables 1–5

Correlation analysis and visual comparisons are used to identify patterns worth further investigation. These results are descriptive associations and should not be interpreted as causal effects. The analysis is also constrained by the historical period, missing markdown availability, and the aggregate nature of the available data.

## 8. Weekly Demand Forecasting

Demand forecasting is formulated as supervised, one-week-ahead prediction at the `(Store, Dept)` level.

### 8.1 Chronological evaluation design

The data is split by date, without random shuffling:

| Split | Date range |
|---|---|
| Train | 2010-02-05 to 2012-01-20 |
| Validation | 2012-01-27 to 2012-06-08 |
| Test | 2012-06-15 to 2012-10-26 |

The validation period supports model selection, while the test period is held out for final comparison.

### 8.2 Features

The forecasting features include historical lagged sales, shifted rolling statistics, calendar information, store and department information, and available external features. All lag and rolling target-derived features are shifted by one week to prevent the current week's target from entering its own predictors.

### 8.3 Models compared

- Lag-1 naïve baseline
- Ridge Regression (α = 100)
- Random Forest
- LightGBM
- XGBoost

The evaluation follows a **rolling one-week-ahead** protocol: actual sales from earlier weeks, once observed, may be used to construct lag features for the next test week. This is not a fixed-origin multi-week forecast in which all future weeks are predicted at once without observing intervening actuals.

## 9. Model Evaluation & Selection

Models are compared using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Weighted Absolute Percentage Error (WAPE), and R-squared (R²). Lower MAE, RMSE, and WAPE indicate smaller errors; R² describes the proportion of target variance explained under the evaluation data.

The canonical notebook reports the following test-set results:

| Model | MAE | RMSE | WAPE | R² |
|---|---:|---:|---:|---:|
| XGBoost | $1,198.40 | $2,552.71 | 7.61% | 0.9865 |
| Random Forest | $1,210.08 | $2,555.31 | 7.68% | 0.9865 |
| LightGBM | $1,223.24 | $2,587.55 | 7.77% | 0.9861 |
| Ridge Regression (α = 100) | $1,639.01 | $2,987.89 | 10.41% | 0.9815 |
| Lag-1 naïve baseline | $1,526.45 | $3,433.26 | 9.69% | 0.9755 |

XGBoost is selected as the best-performing model in the canonical notebook based on the reported validation and test evaluation. Its test RMSE is approximately 25.65% lower than the Lag-1 baseline RMSE.

**Metric reconciliation note:** The repository's separately generated `outputs/model_comparison.csv` has previously been observed to contain slightly different XGBoost values (MAE $1,199.42, RMSE $2,547.01, WAPE 7.62%). These values are not mixed with the canonical notebook table above. The difference should be reconciled if the CSV is regenerated or used as the primary reporting source; the notebook figures are used here for consistency with the documented notebook results.

The saved model artifact is `models/best_forecast_model.joblib`, with model metadata in `models/forecast_model_meta.json`.

## 10. Business Interpretation & Responsible Use

- Use forecasts as planning estimates for replenishment and staffing, with human review for unusual events and high-impact decisions.
- Investigate anomaly flags rather than automatically treating them as data errors.
- Use store segments to guide comparative analysis and differentiated operational planning, not to label stores as inherently successful or unsuccessful.
- Treat department associations and external-factor relationships as exploratory evidence, not causal or customer-level findings.
- Monitor forecast errors over time and retrain or reassess models when demand patterns, store operations, or data definitions change.

## 11. Scope & Limitations

- The data is historical and covers the period represented by the supplied Walmart datasets; results may not generalize to current retail conditions or other retailers.
- There are no customer IDs, receipt IDs, baskets, or item-level transactions. Customer segmentation and conventional market basket association rules are outside the evidence available in these files.
- The anomaly methods identify statistical outliers; a flag does not prove fraud, operational failure, or incorrect source data.
- Store clustering depends on the selected features, scaling, and number of clusters.
- External-factor correlations do not establish causality.
- Forecast evaluation is rolling one-week-ahead and should not be presented as a fixed-origin long-horizon forecast.
- The metrics reported above are those in the canonical notebook; the separate model-comparison CSV discrepancy is documented explicitly.

## 12. Reproducibility & Key Project Artifacts

- Canonical notebook: `notebooks/Integrated_Retail_Analytics_Capstone.ipynb`
- Streamlit application: `app/streamlit_app.py`
- Forecast model: `models/best_forecast_model.joblib`
- Forecast metadata: `models/forecast_model_meta.json`
- Model comparison output: `outputs/model_comparison.csv`
- Visualizations: `visualizations/`

For the full analysis sequence, code, charts, and executed outputs, refer to the canonical notebook. This methodology file documents the analytical approach and interpretation boundaries; it does not replace the notebook as the executable record of the project.
