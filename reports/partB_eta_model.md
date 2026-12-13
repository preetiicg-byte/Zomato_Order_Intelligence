# Part B - ETA Regression Model

## 1. Problem Framing

- Target: `delivery_time_min`
- Problem type: supervised regression
- Success metric: RMSE in minutes
- Baseline: training-set mean predicted for every order
- Baseline test RMSE: 12.769062 minutes
- Baseline test MAE: 10.035579 minutes
- Baseline test R-squared: -0.000218
- 30 percent RMSE target: 8.938343 minutes or lower
- Selected model: LINEAR
- Final test RMSE: 5.796132 minutes
- Result:
The final model meets the 30 percent RMSE reduction criterion.

## 2. Feature Engineering and Leakage Register

`build_features(df, freq_counts)` joins restaurants, derives hour and peak-hour features, creates cyclical hour features, encodes restaurant frequency once from training data, and creates a rain-distance interaction and distance band.
 It is the first step of every saved pipeline through `FunctionTransformer`.
 Frequency counts use no target.

| Order column | Included? | Reason |
| --- | --- | --- |
| order_id | No | Identifier with no predictive meaning. |
| customer_id | No | Customer identifier; omitted to avoid identity memorization. |
| restaurant_id | Indirectly | Frequency-encoded through training counts. |
| order_ts | Derived | Hour, peak-hour and cyclical hour features are used. |
| city | Yes | Known geographic context at estimate time. |
| items | Yes | Likely known when an ETA is requested. |
| order_value_inr | Yes | Known at order time. |
| distance_km | Yes | Known from route/order context. |
| prep_time_min | No | Not reliably known as an ETA input for future orders. |
| rider_load | No | Rider-load value may not be known when the estimate is shown. |
| weather | Yes | Weather context is available at estimate time. |
| payment_mode | Yes | Known from the order. |
| promo_used | Yes | Known from the order. |
| delivery_time_min | No | Target. |
| cancelled | No | Post-order outcome and target-adjacent leakage. |
| refund_issued | No | Post-order outcome. |
| is_value_outlier | No | Part A auxiliary flag; omitted from the serving feature set. |

- Linear-family design matrix shape: (7654, 29)
- Linear-family design matrix columns plus intercept: 30
- Full column rank: 30
- Rank equals column count plus intercept: yes

## 3. Linear and Distance-based Models

### K cross-validation

| k | Mean CV RMSE | CV standard deviation | ETA validation RMSE |
| --- | --- | --- | --- |
| 3 | 7.799805 | 0.046107 | 7.644130 |
| 5 | 7.405359 | 0.046148 | 7.315476 |
| 7 | 7.246735 | 0.095457 | 7.226646 |
| 9 | 7.171136 | 0.125728 | 7.213385 |
| 11 | 7.131391 | 0.123526 | 7.174064 |
| 13 | 7.106906 | 0.117019 | 7.142272 |
| 15 | 7.102187 | 0.108793 | 7.123116 |
| 17 | 7.110529 | 0.111678 | 7.122958 |
| 19 | 7.113421 | 0.107261 | 7.130302 |
| 21 | 7.125748 | 0.112229 | 7.139283 |
| 23 | 7.133919 | 0.118530 | 7.161339 |
| 25 | 7.149551 | 0.109832 | 7.189095 |
| 27 | 7.160147 | 0.107287 | 7.208631 |
| 29 | 7.164853 | 0.099113 | 7.232454 |
| 31 | 7.173230 | 0.104989 | 7.239860 |
- Best k by ETA validation RMSE: 17

### Three Largest Linear Coefficients

| Feature | Coefficient (minutes) | Interpretation |
| --- | --- | --- |
| categorical__weather_heavy_rain | 13.600237 | For a one-unit standardized or transformed feature change, the model changes ETA by this many minutes, holding others fixed. |
| numeric__distance_km | 8.925039 | For a one-unit standardized or transformed feature change, the model changes ETA by this many minutes, holding others fixed. |
| categorical__weather_rain | 5.630125 | For a one-unit standardized or transformed feature change, the model changes ETA by this many minutes, holding others fixed. |

## 4. Regularisation

### Ridge grid

| Alpha | CV RMSE | CV standard deviation |
| --- | --- | --- |
| 0.0001 | 5.673630 | 0.100087 |
| 0.001 | 5.673630 | 0.100088 |
| 0.01 | 5.673630 | 0.100090 |
| 0.1 | 5.673622 | 0.100109 |
| 1 | 5.673561 | 0.100301 |
| 10 | 5.674493 | 0.102128 |
| 100 | 5.744380 | 0.112423 |
| 1000 | 6.249141 | 0.117378 |
| 10000 | 8.707314 | 0.198961 |
- Chosen Ridge alpha: 1
- Ridge validation RMSE: 5.668468
- Ridge coefficients smaller than 1e-12: 0

### Lasso grid

| Alpha | CV RMSE | CV standard deviation |
| --- | --- | --- |
| 0.0001 | 5.673551 | 0.100055 |
| 0.001 | 5.673035 | 0.099783 |
| 0.01 | 5.669961 | 0.097744 |
| 0.1 | 5.707326 | 0.098586 |
| 1 | 6.587162 | 0.134817 |
| 10 | 12.547727 | 0.299958 |
| 100 | 12.547727 | 0.299958 |
| 1000 | 12.547727 | 0.299958 |
| 10000 | 12.547727 | 0.299958 |
- Chosen Lasso alpha: 0.01
- Lasso validation RMSE: 5.672539
- Lasso coefficients exactly or numerically zero: 9

Lasso zeroed features:

| Feature |
| --- |
| numeric__order_value_inr |
| numeric__price_tier |
| numeric__hour_sin |
| categorical__city_Delhi |
| categorical__payment_mode_cod |
| categorical__payment_mode_wallet |
| categorical__cuisine_North Indian |
| categorical__cuisine_Pizza |
| categorical__distance_band_short |

Lasso can set coefficients exactly to zero because the L1 penalty has a sparse solution; Ridge's L2 penalty shrinks coefficients toward zero but retains the full feature set.

### ElasticNet grid

| Alpha | l1_ratio | CV RMSE |
| --- | --- | --- |
| 0.0001 | 0.2 | 5.673576 |
| 0.0001 | 0.5 | 5.673566 |
| 0.0001 | 0.8 | 5.673556 |
| 0.001 | 0.2 | 5.673548 |
| 0.001 | 0.5 | 5.673280 |
| 0.001 | 0.8 | 5.673099 |
| 0.01 | 0.2 | 5.698015 |
| 0.01 | 0.5 | 5.684288 |
| 0.01 | 0.8 | 5.673851 |
| 0.1 | 0.2 | 6.035052 |
| 0.1 | 0.5 | 5.950743 |
| 0.1 | 0.8 | 5.830238 |
| 1 | 0.2 | 7.677700 |
| 1 | 0.5 | 7.333935 |
| 1 | 0.8 | 6.908073 |
| 10 | 0.2 | 11.687521 |
| 10 | 0.5 | 12.048475 |
| 10 | 0.8 | 12.323538 |
| 100 | 0.2 | 12.547727 |
| 100 | 0.5 | 12.547727 |
| 100 | 0.8 | 12.547727 |
| 1000 | 0.2 | 12.547727 |
| 1000 | 0.5 | 12.547727 |
| 1000 | 0.8 | 12.547727 |
| 10000 | 0.2 | 12.547727 |
| 10000 | 0.5 | 12.547727 |
| 10000 | 0.8 | 12.547727 |
- Chosen ElasticNet alpha: 0.001
- Chosen l1_ratio: 0.8
- ElasticNet validation RMSE: 5.668892

## 5. Tree Ensembles

- Random forest OOB R-squared: 0.772410
- Random forest ETA-validation R-squared: 0.791714
- Random forest held-out test R-squared, reporting only: 0.774204
- XGBoost best iteration: 131
- XGBoost ETA-validation RMSE: 5.784888

### Random Forest Impurity Importance

| Feature | Importance |
| --- | --- |
| numeric__distance_km | 0.56889704 |
| numeric__avg_prep_min | 0.18162295 |
| numeric__distance_x_rain | 0.07937309 |
| numeric__peak_hour | 0.03581543 |
| categorical__weather_clear | 0.02390811 |

### Random Forest Permutation Importance

| Feature | Mean importance |
| --- | --- |
| distance_km | 8.16935632 |
| restaurant_id | 2.99364589 |
| weather | 2.46334385 |
| order_ts | 0.93445092 |
| city | 0.00964096 |

Impurity and permutation importance can disagree because impurity importance is based on training splits and is biased toward feature properties, while permutation importance directly measures validation RMSE degradation.

## 6. Validation and Experiment Tracking

- The test set was used only once for the selected model.
- Every validation RMSE was calculated on the fixed 80/20 ETA validation split. The 80 percent ETA training part was used for that model fit.
- Data/hash version: `21870546da58d985cf26d6182c6666f95b8bb8fbf87ac6ba2ee7bbe08e26ed59`
- Experiment rows: 83

The complete experiment log is recorded in `experiments/experiment_log.csv`.

## 7. Residual and Segment Analysis

- Residual mean (actual minus predicted): 0.226624 minutes
- Residual standard deviation: 5.792911 minutes

### RMSE by City

| City | Test orders | RMSE |
| --- | --- | --- |
| Bengaluru | 481 | 5.884854 |
| Delhi | 457 | 5.815723 |
| Hyderabad | 432 | 5.588795 |
| Mumbai | 518 | 5.709121 |
| Pune | 504 | 5.954157 |

### RMSE by Distance Band

| Band | Test orders | RMSE |
| --- | --- | --- |
| short: 0 <= distance < 3 | 1229 | 5.075105 |
| medium: 3 <= distance < 8 | 954 | 5.743175 |
| long: distance >= 8 | 98 | 7.076518 |
| distance missing | 111 | 10.539613 |

- Residual standard deviation for distance-missing rows: 10.504741

The distance bands show the observed error pattern in the test set.
 A growing band RMSE would indicate widening uncertainty and should be presented as an ETA range or confidence note; a stable pattern means the point estimate is consistent.
 A typical ETA estimate is off by about 4.49 minutes.

## 8. Saved Artefact

- Saved pipeline: `models/eta_pipeline.joblib`
- File size: 3623 bytes (0.003 MB)
- SHA-256: `80c3082bb16fe1a1735f669d3be2cb4fecb2068a19b04aa42d598fe4e96e10f4`

The saved pipeline starts with `build_features` and contains the fitted preprocessing.
 A model file must never be loaded from an untrusted source.
