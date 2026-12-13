"""FastAPI application for Zomato Order Intelligence serving."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from app.schemas import (
    CancelRiskResponse,
    EtaResponse,
    PredictionRequest,
    SupportRequest,
    SupportResponse,
)
from guardrails.input_guard import check_prompt_injection
from guardrails.output_guard import guard_output
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.grounded_answers import (
    REFUSAL_TEXT,
    answer,
    evidence_terms_overlap,
    retrieve_best_policy,
)
from mlops.monitoring import PredictionMonitor
from fastapi import HTTPException


ROOT = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
SUPPORT_THRESHOLD = 0.30


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    application.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    application.state.threshold_config = json.loads(
        CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8")
    )
    application.state.cancel_threshold = float(
        application.state.threshold_config["threshold"]
    )
    log_path = os.environ.get("PREDICTION_LOG_PATH", "logs/predictions.jsonl")
    application.state.monitor = PredictionMonitor(log_path)
    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    lifespan=lifespan,
)


def request_to_dataframe(request: PredictionRequest) -> pd.DataFrame:
    order_ts = request.order_ts.strftime("%Y-%m-%d %H:%M")
    return pd.DataFrame([{
        "restaurant_id": request.restaurant_id,
        "order_ts": order_ts,
        "city": request.city,
        "items": request.items,
        "order_value_inr": request.order_value_inr,
        "distance_km": request.distance_km,
        "weather": request.weather,
        "payment_mode": request.payment_mode,
        "promo_used": request.promo_used,
    }])


@app.get("/")
def welcome():
    return {"message": "Welcome to Zomato Order Intelligence Platform"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": "LinearRegression",
            "cancel_risk": "LogisticRegression",
        },
        "model_versions": {
            "eta": ETA_MODEL_PATH.name,
            "cancel_risk": CANCEL_MODEL_PATH.name,
        },
        "supported_features": {
            "eta": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            "cancel_risk": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        },
        "raw_request_fields": [
            "restaurant_id",
            "order_ts",
            "city",
            "items",
            "order_value_inr",
            "distance_km",
            "weather",
            "payment_mode",
            "promo_used",
        ],
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(request: PredictionRequest):
    started = time.perf_counter()
    app.state.monitor.begin_request()
    try:
        frame = request_to_dataframe(request)
        eta_minutes = float(app.state.eta_pipeline.predict(frame)[0])
        latency_ms = (time.perf_counter() - started) * 1000.0
        app.state.monitor.record_success(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_PATH.name,
            prediction=eta_minutes,
            confidence=None,
            latency_ms=latency_ms,
        )
        return EtaResponse(
            eta_minutes=eta_minutes,
            model_version=ETA_MODEL_PATH.name,
        )
    except Exception as error:
        latency_ms = (time.perf_counter() - started) * 1000.0
        app.state.monitor.record_error(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_PATH.name,
            latency_ms=latency_ms,
        )
        raise HTTPException(status_code=500, detail="ETA prediction failed") from error


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(request: PredictionRequest):
    started = time.perf_counter()
    app.state.monitor.begin_request()
    try:
        frame = request_to_dataframe(request)
        probability = float(
            app.state.cancel_pipeline.predict_proba(frame)[0, 1]
        )
        threshold = app.state.cancel_threshold
        flag = int(probability >= threshold)
        latency_ms = (time.perf_counter() - started) * 1000.0
        app.state.monitor.record_success(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_PATH.name,
            prediction=probability,
            confidence=probability,
            latency_ms=latency_ms,
            cancel_flag=flag,
        )
        return CancelRiskResponse(
            cancel_probability=probability,
            flag=flag,
            threshold=threshold,
            model_version=CANCEL_MODEL_PATH.name,
        )
    except Exception as error:
        latency_ms = (time.perf_counter() - started) * 1000.0
        app.state.monitor.record_error(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_PATH.name,
            latency_ms=latency_ms,
        )
        raise HTTPException(status_code=500, detail="Cancellation prediction failed") from error


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(request: SupportRequest):
    input_guard = check_prompt_injection(request.question)
    if input_guard["blocked"]:
        return SupportResponse(
            answer=REFUSAL_TEXT,
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": input_guard,
                "retrieval": {
                    "document": None,
                    "top_similarity": None,
                    "evidence_overlap": False,
                },
                "threshold": {
                    "threshold": SUPPORT_THRESHOLD,
                    "applied": False,
                },
                "output_guard": {
                    "applied": True,
                    "pii_masked": False,
                    "urls_filtered": False,
                },
            },
        )

    result = answer(request.question, threshold=SUPPORT_THRESHOLD)
    sources = [result["document"]] if result["document"] else []
    evidence_overlap = False
    policy = None
    if result["document"]:
        try:
            policy = retrieve_best_policy(request.question)
            evidence_overlap = evidence_terms_overlap(
                request.question,
                policy["text"],
            )
        except Exception:
            evidence_overlap = False

    guarded_answer = guard_output(result["answer"])
    return SupportResponse(
        answer=guarded_answer,
        refused=bool(result["refused"]),
        sources=sources,
        guardrail_decisions={
            "input_guard": input_guard,
            "retrieval": {
                "document": result["document"],
                "top_similarity": result["top_similarity"],
                "evidence_overlap": evidence_overlap,
            },
            "threshold": {
                "threshold": SUPPORT_THRESHOLD,
                "applied": True,
            },
            "output_guard": {
                "applied": True,
                "pii_masked": guarded_answer != result["answer"],
                "urls_filtered": guarded_answer != result["answer"],
            },
        },
    )
