# Task 2 Packaging and Docker Verification

## Environment

- Operating system: Windows
- Python target for the container: 3.11-slim
- Docker availability: Docker executable not found in `PATH`
- Docker build status: NOT VERIFIED
- Container run status: NOT VERIFIED
- Container health check: NOT VERIFIED

No Docker image was built and no container was started.

## Build and Run Commands

```powershell
docker build -t zomato-order-intelligence:task2 .
docker run --rm --name zomato-order-intelligence -p 8000:8000 zomato-order-intelligence:task2
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/
curl.exe http://localhost:8000/info
```

## API Task 1 Verification

The existing plain-Python API checks were run in the project virtual environment.
These are actual preserved results:

- `GET /`: 200
- `GET /health`: 200, `{"status":"ok"}`
- `GET /info`: 200
- `POST /predict/eta`: 200
- `POST /predict/cancel-risk`: 200
- `POST /predict/eta` with `items=0`: 422
- `POST /support/ask` injection: 200 and `refused=true`
- ETA and cancellation API/offline differences: 0 for all five checked rows

## Dependency Verification

All direct runtime and serving dependencies are pinned in `requirements.txt`.
Exact Task 2 serving additions:

```text
fastapi==0.115.14
uvicorn==0.56.0
pydantic==2.14.4
httpx==0.29.0
joblib==1.6.0
```

The CPU PyTorch index is retained:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.7.1
```

## Post-Packaging Regression Verification

### API checks

The post-packaging plain-Python API script passed:

- `GET /`: 200
- `GET /health`: 200, exactly `{"status":"ok"}`
- `GET /info`: 200
- `POST /predict/eta`: 200
- `POST /predict/cancel-risk`: 200
- `POST /predict/eta` with `items=0`: 422
- Prompt-injection support request: 200 and `refused=true`
- Five-row ETA maximum absolute API/offline difference: 0
- Five-row cancellation maximum absolute API/offline difference: 0

Result:

```text
ALL API CHECKS PASSED
```

### Non-Chroma regression tests

Command:

```powershell
$env:PYTHONPATH='.'
$env:PYTHONDONTWRITEBYTECODE='1'
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_eta_pipeline.py tests/test_cancel_risk.py tests/test_cancel_mlp.py tests/test_customer_intelligence.py tests/test_ticket_triage.py tests/test_partD_guardrails.py tests/test_partD_assistant_evaluation.py
```

Result:

```text
31 passed in 7.96s
```

### ChromaDB regression limitation

The grounded-answer test suite passed 5/5 in isolation with:

```text
5 passed in 3.06s
```

Combined pytest runs that include ChromaDB index creation are not stable on this
Windows environment: the ChromaDB 1.3.5 native Rust component terminated with
`-1073741819` / access violation while executing collection add or query.
No assertion failure was observed before the native crash. This is recorded as
an environment limitation, not as a successful container support check.

## Part E Task 3 Release Gates

Command:

```powershell
$env:PYTHONPATH='.'
& .\.venv\Scripts\python.exe .\mlops\pipeline_gates.py
```

Passing run:

```text
DATA GATE: PASS
  17 columns, 16 features, no missing values after imputation, binary target, no constant features, minority share 0.052885
MODEL GATE: PASS
  ETA baseline RMSE 12.769062, final RMSE 5.796132, reduction 0.546080; cancellation PR-AUC 0.183621, positive rate 0.053094, required 2x 0.106187; probabilities finite
OUTPUT GATE: PASS
  ETA predictions finite and strictly positive (2392 rows); cancellation labels binary [0, 1] at threshold 0.140000
OVERALL RELEASE GATE: PASS
```

Deliberate failing fixture:

The actual `data/train.csv` file was not modified. A temporary OS-temp copy was
created with `is_value_outlier` set to 0 for every row.

Command:

```powershell
$temp = Join-Path $env:TEMP 'pipeline_gates_constant_train.csv'
& .\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('data/train.csv'); d['is_value_outlier']=0; d.to_csv(r'$temp',index=False)"
$env:PYTHONPATH='.'
& .\.venv\Scripts\python.exe .\mlops\pipeline_gates.py --train-path $temp
```

The temporary file was deleted after execution.

Actual failure output:

```text
DATA GATE: FAIL
  constant feature columns: is_value_outlier
MODEL GATE: PASS
  ETA baseline RMSE 12.769062, final RMSE 5.796132, reduction 0.546080; cancellation PR-AUC 0.183621, positive rate 0.053094, required 2x 0.106187; probabilities finite
OUTPUT GATE: PASS
  ETA predictions finite and strictly positive (2392 rows); cancellation labels binary [0, 1] at threshold 0.140000
FAILED GATE: DATA; reason: constant feature columns: is_value_outlier
TEMP_FAILURE_EXIT_CODE=1
```

The 5 percent minority-share threshold is configurable because rare-event datasets
may legitimately have lower positive-class prevalence, but changing it requires
documented justification and a deliberate business-risk decision.

## Part E Task 4 Structured Logging and Monitoring

Command:

```powershell
$env:PYTHONPATH='.'
$env:PYTHONDONTWRITEBYTECODE='1'
& .\.venv\Scripts\python.exe -m pytest -q -s -p no:cacheprovider tests/test_task4_monitoring.py
```

Actual 200-request simulation:

- Simulated prediction requests: 200
- ETA requests: 100
- Cancellation-risk requests: 100
- Total prediction counter: 200
- Prediction error counter: 0
- Last-100 cancellation flag share: 0.000000
- P50 latency: 12.855000 ms
- P95 latency: 16.661235 ms
- P99 latency: 24.718106 ms

The test used a temporary JSONL path and therefore did not pollute
`logs/predictions.jsonl`.

P99 matters more than the average because it exposes the slow tail of request
latency: a small number of very slow requests can degrade user experience even
when the average appears acceptable.

Representative JSONL log lines:

```jsonl
{"timestamp": "2026-12-13T15:01:04.493747+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 32.79709999333136}
{"timestamp": "2026-12-13T15:01:04.512628+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 13.64099999773316}
{"timestamp": "2026-12-13T15:01:04.529633+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 13.17070001095999}
{"timestamp": "2026-12-13T15:01:04.545635+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 12.688300004811026}
{"timestamp": "2026-12-13T15:01:04.561638+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 12.76779999898281}
{"timestamp": "2026-12-13T15:01:04.578643+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 13.52480000059586}
{"timestamp": "2026-12-13T15:01:04.596647+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 14.048099998035468}
{"timestamp": "2026-12-13T15:01:04.613651+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 14.188600005581975}
{"timestamp": "2026-12-13T15:01:04.633655+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 15.398999996250495}
{"timestamp": "2026-12-13T15:01:04.650659+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 13.833000004524365}
{"timestamp": "2026-12-13T15:01:04.667663+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 13.844399989466183}
{"timestamp": "2026-12-13T15:01:04.684667+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 13.476099993567914}
{"timestamp": "2026-12-13T15:01:04.701670+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 13.838400001986884}
{"timestamp": "2026-12-13T15:01:04.719675+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 14.344399998662993}
{"timestamp": "2026-12-13T15:01:04.737679+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 14.073599988478236}
{"timestamp": "2026-12-13T15:01:04.754683+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 13.608200009912252}
{"timestamp": "2026-12-13T15:01:04.770688+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 12.35879999876488}
{"timestamp": "2026-12-13T15:01:04.786690+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 12.335799998254515}
{"timestamp": "2026-12-13T15:01:04.802694+00:00", "model_version": "eta_pipeline.joblib", "endpoint": "/predict/eta", "prediction": 55.09649652753345, "confidence": null, "latency_ms": 11.911100009456277}
{"timestamp": "2026-12-13T15:01:04.818697+00:00", "model_version": "cancel_pipeline.joblib", "endpoint": "/predict/cancel-risk", "prediction": 0.032147634612154995, "confidence": 0.032147634612154995, "latency_ms": 11.962799995671958}
```

Regression test command:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_task4_monitoring.py
```

Result:

```text
2 passed, 1 warning in 6.90s
```


# Part E Task 5 - Data Drift

## Unshifted Numeric Drift

| Feature | KS statistic | p-value | PSI | Bins | Classification |
| --- | --- | --- | --- | --- | --- |
| items | 0.01536371 | 0.75344465 | 0.00230258 | 6 | No drift |
| order_value_inr | 0.01640886 | 0.67765765 | 0.00349811 | 10 | No drift |
| distance_km | 0.01706112 | 0.65412894 | 0.00400159 | 10 | No drift |
| prep_time_min | 0.01910844 | 0.50027176 | 0.00437468 | 10 | No drift |
| rider_load | 0.02097447 | 0.37975286 | 0.00261557 | 5 | No drift |
| promo_used | 0.00135870 | 1.00000000 | 0.00000000 | 1 | No drift |

## Shifted Numeric Drift

| Feature | KS statistic | p-value | PSI | Bins | Classification |
| --- | --- | --- | --- | --- | --- |
| items | 0.01536371 | 0.75344465 | 0.00230258 | 6 | No drift |
| order_value_inr | 0.01640886 | 0.67765765 | 0.00349811 | 10 | No drift |
| distance_km | 0.75195652 | 0.00000000 | 11.40212726 | 10 | Significant drift |
| prep_time_min | 0.01910844 | 0.50027176 | 0.00437468 | 10 | No drift |
| rider_load | 0.02097447 | 0.37975286 | 0.00261557 | 5 | No drift |
| promo_used | 0.00135870 | 1.00000000 | 0.00000000 | 1 | No drift |

## Weather Drift

| Comparison | Category | Reference count | Reference proportion | Comparison count | Comparison proportion |
| --- | --- | --- | --- | --- | --- |
| Unshifted | clear | 6576 | 0.68729097 | 1660 | 0.69397993 |
| Unshifted | rain | 2039 | 0.21310619 | 506 | 0.21153846 |
| Unshifted | heavy_rain | 761 | 0.07953595 | 179 | 0.07483278 |
| Unshifted | missing | 192 | 0.02006689 | 47 | 0.01964883 |
| Shifted | clear | 6576 | 0.68729097 | 1354 | 0.56605351 |
| Shifted | rain | 2039 | 0.21310619 | 401 | 0.16764214 |
| Shifted | heavy_rain | 761 | 0.07953595 | 598 | 0.25000000 |
| Shifted | missing | 192 | 0.02006689 | 39 | 0.01630435 |

- Unshifted weather PSI: 0.00037183 (No drift)
- Shifted weather PSI: 0.23044343 (Significant drift)
- Shifted heavy_rain count: 598

## Retraining Rule

Investigate any feature with PSI in the Monitor or Significant drift band and
 compare its KS result and recent production performance before changing the model.
 Retrain only after the significant drift persists across a new data window and
 business metrics or model quality show a material degradation.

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
