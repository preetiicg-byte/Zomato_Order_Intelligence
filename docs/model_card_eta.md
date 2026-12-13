# ETA Regression Model Card

## Model overview
A linear-regression ETA pipeline predicts `delivery_time_min`.

## Intended use
Customer-facing delivery-time estimates and ETA monitoring.

## Out-of-scope uses
No use for employment, credit, immigration, law enforcement or protected-characteristic decisions.

## Training data
Synthetic Part A data. Training rows: 9568.

## Architecture
Saved `FunctionTransformer(build_features)` pipeline, preprocessing and `LinearRegression`.

## Evaluation metrics
- Baseline test RMSE: 12.769062
- Final test RMSE: 5.796132
- Final test MAE: 4.490553
- Final test R-squared: 0.793912
- Reduction from baseline: 54.608 percent

## Performance by segment
| City | Test orders | RMSE |
| --- | ---: | ---: |
| Bengaluru | 481 | 5.884854 |
| Delhi | 457 | 5.815723 |
| Hyderabad | 432 | 5.588795 |
| Mumbai | 518 | 5.709121 |
| Pune | 504 | 5.954157 |

## Known limitations
The data is synthetic, prepared as of order time, and may not represent real-world demand or fraud patterns.

## Ethical considerations
ETA errors can create customer trust and operational fairness risks. Estimates should not be presented as exact guarantees.

## Human oversight
Operations teams should investigate persistent segment or drift degradation and retain manual ETA overrides.

## Model version and details
- Model file: `models/eta_pipeline.joblib`
- Data/hash version: `21870546da58d985cf26d6182c6666f95b8bb8fbf87ac6ba2ee7bbe08e26ed59`
