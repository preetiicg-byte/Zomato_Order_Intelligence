# Part E Task 6 - Responsible AI

## Fairness

- Cancellation threshold: 0.140000
- Demographic parity difference: 0.02799558
- Equal opportunity difference: 0.38988095
- Selection ratio: 0.60986800
- Selection ratio below 0.80: yes

| City | Rows | Positives | Predicted positive | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 481 | 28 | 31 | 0.06444906 | 0.32142857 | 0.04856512 | 0.29032258 |
| Mumbai | 518 | 31 | 37 | 0.07142857 | 0.25806452 | 0.05954825 | 0.21621622 |
| Delhi | 457 | 21 | 20 | 0.04376368 | 0.04761905 | 0.04357798 | 0.05000000 |
| Hyderabad | 432 | 16 | 31 | 0.07175926 | 0.43750000 | 0.05769231 | 0.22580645 |
| Pune | 504 | 31 | 35 | 0.06944444 | 0.29032258 | 0.05496829 | 0.25714286 |

Small positive denominators make city TPR and precision estimates unstable.
 A practical mitigation is to pool cities for periodic calibration and collect
 more positive examples, while reporting city-specific uncertainty. The trade-off
 is less granular monitoring and possible masking of small-city differences.

## Privacy Inventory

- Data files inventoried: 13
- CSV/JSON fields inventoried: 108

| File | Field | Classification | Include in logs | Reason |
| --- | --- | --- | --- | --- |
| anomaly_truth.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| customers.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| customers.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| customers.csv | monthly_orders | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| customers.csv | avg_order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| customers.csv | promo_share | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| customers.csv | late_night_share | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| golden_set.json | expected_doc_id | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| golden_set.json | question | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| help_center.json | doc_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| help_center.json | text | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| interactions.csv | user_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| interactions.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| interactions.csv | rating | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| oos_questions.json | question | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| oos_questions.json | type | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| orders.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| orders.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| orders.csv | order_ts | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| orders.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| orders.csv | items | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | distance_km | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | prep_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | rider_load | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | weather | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | payment_mode | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | promo_used | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | delivery_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | cancelled | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| orders.csv | refund_issued | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| restaurants.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| restaurants.csv | cuisine | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| restaurants.csv | rating | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| restaurants.csv | avg_prep_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| restaurants.csv | price_tier | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test.csv | order_ts | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| test.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| test.csv | items | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | distance_km | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | prep_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | rider_load | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | weather | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | payment_mode | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | promo_used | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | delivery_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | cancelled | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | refund_issued | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test.csv | is_value_outlier | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test_imputed.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test_imputed.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| test_imputed.csv | order_ts | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| test_imputed.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| test_imputed.csv | items | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | distance_km | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | prep_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | rider_load | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | weather | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | payment_mode | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | promo_used | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | delivery_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | cancelled | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | refund_issued | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| test_imputed.csv | is_value_outlier | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| tickets.csv | ticket_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| tickets.csv | text | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| tickets.csv | category | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train.csv | order_ts | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| train.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| train.csv | items | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | distance_km | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | prep_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | rider_load | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | weather | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | payment_mode | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | promo_used | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | delivery_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | cancelled | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | refund_issued | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train.csv | is_value_outlier | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | order_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train_imputed.csv | customer_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train_imputed.csv | restaurant_id | direct identifier | No | Generated identifier can directly identify or link a record. |
| train_imputed.csv | order_ts | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| train_imputed.csv | city | quasi-identifier | No | Location, time or free text can become identifying when combined. |
| train_imputed.csv | items | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | order_value_inr | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | distance_km | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | prep_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | rider_load | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | weather | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | payment_mode | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | promo_used | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | delivery_time_min | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | cancelled | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | refund_issued | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |
| train_imputed.csv | is_value_outlier | non-identifying | No | No direct personal identity value; still excluded from prediction logs unless operationally required. |

Pseudonymisation replaces direct identifiers with reversible or linkage-preserving substitutes;
 anonymisation removes identifying linkage so that the original individual cannot realistically be recovered.
 Prediction logs should store no direct identifiers or raw request fields.

## Human Oversight

| Risk band | Probability/threshold range | Automated action | Human oversight action | Expected orders per 1000 | Expected cost |
| --- | --- | --- | --- | --- | --- |
| 1 | NOT AVAILABLE | No action | None | NOT AVAILABLE | NOT AVAILABLE |
| 2 | NOT AVAILABLE | Proactive confirmation | Operations review | NOT AVAILABLE | NOT AVAILABLE |
| 3 | NOT AVAILABLE | Human support agent review | Human support agent | NOT AVAILABLE | NOT AVAILABLE |

The Part B report documents only the fixed threshold 0.14 and OOF/test cost;
 it does not provide three probability-band boundaries, orders per 1000 or band costs.
 Those values are therefore not invented.
