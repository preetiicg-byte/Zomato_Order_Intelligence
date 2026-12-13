# Zomato Order Intelligence Platform

## Overview

Zomato Order Intelligence is a reproducible, end-to-end capstone system built from
synthetic data. It covers order data auditing, ETA prediction, cancellation-risk
prediction, customer intelligence, support retrieval and guardrails, serving,
logging, monitoring, drift detection and responsible-AI documentation.

The project is fictional and uses no real Zomato customer or policy data.

## Objectives

- Build a trustworthy cleaned and split order dataset.
- Predict delivery time and cancellation risk.
- Segment customers and detect anomalous baskets.
- Provide grounded support answers from the local policy corpus.
- Serve predictions and support through a single FastAPI application.
- Record operations metrics and check release readiness.
- Document privacy, fairness, limitations and human oversight.

## Architecture

```text
Data and cleaning
  data/generate_data.py
  src/cleaning.py
  data/train.csv / data/test.csv

Prediction
  src/features.py
  models/eta_pipeline.joblib
  models/cancel_pipeline.joblib
  models/cancel_threshold.json

Customer intelligence
  src/customer_intelligence.py
  scripts/partC_customer_intelligence.py

Support assistant
  src/ticket_triage.py
  src/retrieval.py
  src/grounded_answers.py
  guardrails/input_guard.py
  guardrails/output_guard.py

Serving and MLOps
  app/main.py
  mlops/pipeline_gates.py
  mlops/monitoring.py
  mlops/drift.py
```

## Directory Structure

```text
.
├── app/                FastAPI application and Pydantic schemas
├── data/               Synthetic source data and Part A split data
├── docs/               Verification log and model/decision documents
├── experiments/        Model experiment logs
├── guardrails/         Input, output and harmful-content guards
├── logs/               Runtime JSONL logs; excluded from Git
├── mlops/              Release gates, monitoring and drift detection
├── models/             Saved trained pipelines and threshold
├── prompts/            Triage, RAG and judge prompts
├── reports/            Markdown reports for Parts A-E
├── scripts/            Reproducible Part A-E workflows
├── src/                Importable implementation modules
├── tests/              Automated verification tests
├── Dockerfile
├── requirements.txt
└── README.md
```

## Dataset

The synthetic generator creates:

- `restaurants.csv`
- `customers.csv`
- `orders.csv`
- `anomaly_truth.csv`
- `interactions.csv`
- `tickets.csv`
- `help_center.json`
- `golden_set.json`

Part A creates `train.csv`, `test.csv`, `train_imputed.csv` and
`test_imputed.csv`. The test split is never used for feature selection,
training-set imputation, outlier fences or model selection.

## Data Cleaning and Preprocessing

[cleaning.py](src/cleaning.py) removes exact duplicates, standardizes cities and
weather values, parses both timestamp formats explicitly, converts order values
to floats, removes impossible item/distance rows and leaves the extreme baskets
intact.

The Part A script creates 11,960 cleaned rows, an 80/20 split with 9568 training
rows and 2392 test rows, and training-only imputation values.

## ETA Prediction

The selected ETA model is a linear regression pipeline.

Measured test results:

- Baseline test RMSE: 12.769062 minutes
- Final test RMSE: 5.796132 minutes
- Final test MAE: 4.490553 minutes
- Final test R-squared: 0.793912
- RMSE reduction from baseline: 54.608%

The saved pipeline is [eta_pipeline.joblib](models/eta_pipeline.joblib).

## Cancellation Risk

The selected approach is logistic regression.

Measured test results at the saved threshold 0.14:

- Test recall: 0.267717
- Test precision: 0.220779
- Test cost: INR 5418.060201 per 1000 orders
- Test confusion matrix: `[[2145, 120], [93, 34]]`

The saved pipeline is [cancel_pipeline.joblib](models/cancel_pipeline.joblib).
The threshold is [cancel_threshold.json](models/cancel_threshold.json).

## Customer Intelligence

Customer segmentation uses the four behavioural columns with K-Means.
Anomaly detection compares z-score, IQR and Isolation Forest.
Recommendations use mean-centred item-item collaborative filtering.

## Support Assistant

The support assistant uses deterministic local fallbacks:

- A deterministic ticket classifier.
- TF-IDF dense retrieval and BM25 fallback.
- Reciprocal-rank fusion.
- Policy-text grounded answers.
- Exact out-of-scope refusal behavior.
- Input, harmful-content and output guardrails.

The sentence-transformer and cross-encoder fallbacks were not downloaded because
of local memory constraints.

## FastAPI

Start the API:

```powershell
$env:PYTHONPATH='.'
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /`
- `GET /health`
- `GET /info`
- `POST /predict/eta`
- `POST /predict/cancel-risk`
- `POST /support/ask`

Example ETA request:

```json
{
  "restaurant_id": 101,
  "order_ts": "2026-03-15T18:30:00",
  "city": "Bengaluru",
  "items": 3,
  "order_value_inr": 850.0,
  "distance_km": 4.2,
  "weather": "rain",
  "payment_mode": "upi",
  "promo_used": 0
}
```

Health response:

```json
{"status":"ok"}
```

## Logging and Monitoring

[monitoring.py](mlops/monitoring.py) records only:

- timestamp
- model version
- endpoint
- scalar prediction
- confidence
- latency

The runtime JSONL file is `logs/predictions.jsonl` and is ignored by Git.
It does not contain raw request bodies or personal fields.

## Drift Detection

[drift.py](mlops/drift.py) computes KS statistics and PSI for six numeric features
and PSI for four weather categories. The shifted test copy increases valid
`distance_km` values by exactly 4 and sets heavy rain to exactly 25 percent.

## Responsible AI

[responsible_ai.py](src/responsible_ai.py) calculates cancellation fairness metrics
and a privacy inventory. The five-city selection ratio is 0.609868 and is below
0.80.

Model cards:

- [ETA model card](docs/model_card_eta.md)
- [Cancellation model card](docs/model_card_cancel_risk.md)
- [Decision records and risk register](docs/decisions.md)

The three cancel-risk probability bands and per-band orders/costs remain
unavailable because no three-band cost-sweep evidence exists.

## Environment Setup

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproducible Commands

Run all commands from the repository root.

```powershell
$env:PYTHONPATH='.'
& .\.venv\Scripts\python.exe data\generate_data.py
& .\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
& .\.venv\Scripts\python.exe scripts\partB_eta_model.py
& .\.venv\Scripts\python.exe scripts\partB_cancel_risk.py
& .\.venv\Scripts\python.exe scripts\partB_neural_challenger.py
& .\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
& .\.venv\Scripts\python.exe scripts\partD_build_index.py
& .\.venv\Scripts\python.exe scripts\partD_ticket_triage.py
& .\.venv\Scripts\python.exe scripts\partD_retrieval_eval.py
& .\.venv\Scripts\python.exe scripts\partD_grounded_answers.py
& .\.venv\Scripts\python.exe scripts\partD_guardrails.py
& .\.venv\Scripts\python.exe scripts\partD_assistant_evaluation.py
& .\.venv\Scripts\python.exe scripts\partE_responsible_ai.py
& .\.venv\Scripts\python.exe mlops\pipeline_gates.py
& .\.venv\Scripts\python.exe mlops\drift.py
& .\.venv\Scripts\python.exe tests\api_checks.py
```

Run automated tests:

```powershell
$env:PYTHONPATH='.'
$env:PYTHONDONTWRITEBYTECODE='1'
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests
```

The complete suite may encounter an existing Windows/ChromaDB native crash.
Tests that do not create the Chroma Rust collection produced 46 passing tests
in the practical verification run.

## Docker

Docker was not available in this environment. The build/run commands are:

```powershell
docker build -t zomato-order-intelligence:task7 .
docker run --rm --name zomato-order-intelligence -p 8000:8000 zomato-order-intelligence:task7
curl.exe http://localhost:8000/health
```

The build is not marked as verified. The container build context excludes
`chroma_store/`; `/support/ask` returns the existing deterministic refusal if
the collection is unavailable.

## Verification

Actual verification evidence is in [verification_log.md](docs/verification_log.md).

- API checks: passed
- API/offline ETA and cancellation differences: 0
- Release gates: all pass
- Deliberate data-gate failure: exit code 1
- 200 simulated prediction requests: passed
- P50: 12.855000 ms
- P95: 16.661235 ms
- P99: 24.718106 ms
- 46 practical regression tests: passed

## Known Limitations

- Docker was unavailable, so no image build or container health check was run.
- ChromaDB can terminate with a Windows access violation in combined native tests.
- The two missing golden-question texts for `ZPOL-PY-02` and `ZPOL-AC-01`
  remain unavailable and were not fabricated.
- Three probability-band thresholds, orders per 1000 and band costs were not
  available in the Part B evidence.
- Human accuracy comparison is pending real human scores.

## Submission

Submit exactly one public GitHub repository link pointing to the `main` branch.
No external hosted app or shared drive link belongs inside the repository.

## Git and Submission Status

- Current branch: `main`
- Existing commits: 1
- Existing remotes: none
- Commit message: `Complete Zomato Order Intelligence platform`
- Commit date: 2026-12-13
- Calendar-date spread: 1 date
- 12-commit requirement: NOT SATISFIED
- 8-calendar-day requirement: NOT SATISFIED

No artificial commit dates or fabricated history were created.
