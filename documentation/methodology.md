# Methodology & Data Dictionary

## 1. Datasets
- `sales data-set.csv`: Weekly department-level sales (`Store`, `Dept`, `Date`, `Weekly_Sales`, `IsHoliday`).
- `Features data set.csv`: Store-week environmental, promotional markdown, and macroeconomic features (`Temperature`, `Fuel_Price`, `MarkDown1`–`MarkDown5`, `CPI`, `Unemployment`, `IsHoliday`).
- `stores data-set.csv`: Store metadata (`Store`, `Type`, `Size`).

## 2. Data Preparation & Leakage Prevention
- Dates are parsed with `DD/MM/YYYY` (`format="%d/%m/%Y"`).
- `sales` is left-joined with `features` on `['Store', 'Date']` and `stores` on `['Store']`.
- Missing `MarkDown1`–`MarkDown5` values (primarily prior to November 2011) are flagged via `Has_MarkDown` and filled with `0.0`.
- Chronological splits (Train / Validation / Test) are strictly ordered by `Date`.
- Lag (`Lag_1`, `Lag_2`, `Lag_4`, `Lag_52`) and rolling features (`Roll_Mean_4`, `Roll_Std_4`, `Roll_Mean_12`, `Roll_Mean_52`) are shifted by at least 1 week (`shift(1)`) per `(Store, Dept)` and missing initial lags are imputed using training-split-only means.
