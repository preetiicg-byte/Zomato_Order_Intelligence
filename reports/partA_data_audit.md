# Part A - Data Foundation and Statistical Audit

All exploratory statistics and imputation values are learned from the imputed training set only.
The test set was not used for outlier fences, imputation, skewness, correlations, or hypothesis tests.

## Cleaning, Split, Outlier, and Imputation Audit

| Step | Operation | Rows before | Rows after | Missing selected cells | Rows removed |
| --- | --- | --- | --- | --- | --- |
| 0 | raw input |  | 12400 | 1245 |  |
| 1 | remove exact duplicates | 12400 | 12000 | 1200 | 400 |
| 2 | standardise strings | 12000 | 12000 | 1440 |  |
| 3 | correct data types | 12000 | 12000 | 1440 |  |
| 4 | remove impossible values | 12000 | 11960 | 1437 | 40 |
| 5 | outlier flags (training fences) | 9568 | 9568 | 1141 |  |
| 6 | impute from training values | 9568 | 9568 | 0 |  |

- Raw rows: 12400
- Cleaned rows: 11960
- Training rows: 9568
- Test rows: 2392
- Training outlier flags: 121
- Test outlier flags: 33
- Training IQR Q1: 406.000000
- Training IQR Q3: 1067.000000
- Training IQR: 661.000000
- Lower fence: -585.500000
- Upper fence: 2058.500000

## Training-only Imputation Values

| Column | Value |
| --- | --- |
| distance_km | 2.800000 |
| prep_time_min | 18.200000 |
| rider_load | 2.000000 |
| weather | clear |

- Train missing values after imputation: 0
- Test missing values after imputation: 0

## Merge Validation

- `_merge_restaurant` unmatched rows: 0
- `_merge_customer` unmatched rows: 0

## Pandas Aggregations

| City | Weather | Mean delivery_time_min | Order count | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 47.741525 | 1351 | 0.051073 |
| Bengaluru | heavy_rain | 61.074830 | 147 | 0.136054 |
| Bengaluru | rain | 54.008817 | 431 | 0.037123 |
| Delhi | clear | 47.859755 | 1307 | 0.037490 |
| Delhi | heavy_rain | 60.759184 | 147 | 0.149660 |
| Delhi | rain | 53.141397 | 401 | 0.024938 |
| Hyderabad | clear | 47.807649 | 1242 | 0.054750 |
| Hyderabad | heavy_rain | 62.972441 | 127 | 0.094488 |
| Hyderabad | rain | 52.826257 | 358 | 0.047486 |
| Mumbai | clear | 48.048481 | 1514 | 0.052840 |
| Mumbai | heavy_rain | 60.493443 | 183 | 0.120219 |
| Mumbai | rain | 53.768998 | 429 | 0.034965 |
| Pune | clear | 47.828877 | 1354 | 0.050960 |
| Pune | heavy_rain | 63.776433 | 157 | 0.114650 |
| Pune | rain | 53.797143 | 420 | 0.045238 |

### Delivery Time Above 60 Minutes by City

| City | Percentage |
| --- | --- |
| Bengaluru | 19.854847 |
| Mumbai | 20.790216 |
| Delhi | 19.730458 |
| Hyderabad | 19.050376 |
| Pune | 21.232522 |

## NumPy/Pandas Comparison

- Maximum absolute difference for per-city percentages: 0.000000000000
- Maximum absolute difference for the 5x3 mean matrix: 0.000000000000

## Exploratory Statistics

### Skewness

| Field | Before log1p | After log1p |
| --- | --- | --- |
| delivery_time_min | 0.619109 | -0.156492 |
| order_value_inr | 10.507337 | 0.667656 |

### Three Features Most Correlated with Delivery Time

| Feature | Correlation coefficient |
| --- | --- |
| distance_km | 0.71558225 |
| prep_time_min | 0.42561599 |
| rider_load | 0.20572686 |

### Data Quality

| Dimension | Concrete defect | Affected rows | Cleaning step |
| --- | --- | --- | --- |
| Accuracy | Impossible item counts and negative distances: 40 affected rows. | 40 | Cleaning step 4 |
| Completeness | Missing numeric/weather values: 1210 affected rows; text NA weather rows: 246. | 1210 | Cleaning step 2 |
| Consistency | Two timestamp formats, city spelling/case variants, and text-valued order values affect 1254 rows. | 1254 | Cleaning steps 2 and 3 |
| Timeliness | No timestamps outside the required window or in the future. | 0 | Cleaning step 3 |

## Hypothesis Tests

### Test 1: Clear versus Rain Delivery Time

- H0: Clear and rain weather have the same delivery-time distribution.
- H1: Clear and rain weather have different delivery-time distributions.
- Normality: clear Shapiro-Wilk W=0.979782, p=0.000002028521; rain Shapiro-Wilk W=0.963902, p=0.000000000976.
- Test: Mann-Whitney U test
- Test statistic: 89367.500000
- p-value: 0.000000000000
- Significance level: 0.05
- Decision: Reject H0: weather is associated with a statistically significant difference in delivery time.
- Justification: At least one sample did not look normal, so the Mann-Whitney U test was used.

### Test 2: Delivery Time Across Five Cities

- H0: Mean delivery time is equal across all five cities.
- H1: At least one city has a different mean delivery time.
- Test: Kruskal-Wallis test
- Test statistic: 2.116750
- p-value: 0.714295796459
- Significance level: 0.05
- Decision: Fail to reject H0: no significant city-level difference was detected.

### Test 3: Payment Mode and Cancellation Independence

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Test statistic: 149.073697
- Degrees of freedom: 3
- p-value: 0.000000000000
- Significance level: 0.05
- Decision: Reject H0: payment mode and cancellation are statistically associated.

#### Observed Frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1854 | 70 |
| cod | 1621 | 201 |
| upi | 4705 | 202 |
| wallet | 882 | 33 |

#### Expected Frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1822.250000 | 101.750000 |
| cod | 1725.644231 | 96.355769 |
| upi | 4647.495192 | 259.504808 |
| wallet | 866.610577 | 48.389423 |

- Business interpretation: A significant association does not prove that payment mode causes cancellation because the test identifies association, not causation.

### Test 4: 95% Confidence Interval for Mean Delivery Time

- H0: Not applicable to this interval estimate.
- H1: Not applicable to this interval estimate.
- Sample mean: 50.176171
- Sample standard deviation: 12.630973
- Sample size: 9568
- 95% confidence interval: [49.923076, 50.429265]
- Significance level: 0.05 (used for the 95% confidence level)
- Interpretation: If this sampling procedure were repeated many times, about 95% of the resulting confidence intervals would contain the true mean delivery time.

### Type I and Type II Errors

- For test 1, a Type I error would mean concluding that clear and rain weather produce different delivery times when, in reality, their distributions are the same.
- For test 1, a Type II error would mean failing to detect a real delivery-time difference between clear and rain weather.
