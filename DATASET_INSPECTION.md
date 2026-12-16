# Dataset inspection

| Dataset | Rows | Columns |
|---|---:|---:|
| Supermarket | 92 | 10 |
| Cafeteria | 92 | 10 |
| E-commerce | 92 | 11 |
| Stocks | 92 | 11 |
| Households | 122 | 13 |

The supermarket source contains 2 exact duplicate rows and 2 missing values in `Marketing_Expenses`. The analysis reports missing values, removes exact duplicates, and does not silently impute missing data. Stock source columns use the `Bank_Stock_Close`, `Tech_Stock_Close`, and `Energy_Stock_Close` naming convention; the analysis script has been aligned to these headers.
