"""Tests for Part E Task 4 prediction logging and monitoring."""

import json
import os

from fastapi.testclient import TestClient

from app.main import app


VALID_REQUEST = {
    "restaurant_id": 101,
    "order_ts": "2026-03-15T18:30:00",
    "city": "Bengaluru",
    "items": 3,
    "order_value_inr": 850.0,
    "distance_km": 4.2,
    "weather": "rain",
    "payment_mode": "upi",
    "promo_used": 0,
}

REQUIRED_LOG_FIELDS = {
    "timestamp",
    "model_version",
    "endpoint",
    "prediction",
    "confidence",
    "latency_ms",
}


def test_200_predictions_log_and_monitor(tmp_path, monkeypatch):
    log_path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_path))

    with TestClient(app) as client:
        monitor = app.state.monitor
        monitor.reset()

        for _ in range(100):
            eta_response = client.post("/predict/eta", json=VALID_REQUEST)
            assert eta_response.status_code == 200
            cancel_response = client.post("/predict/cancel-risk", json=VALID_REQUEST)
            assert cancel_response.status_code == 200

        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 200

        records = [json.loads(line) for line in lines]
        for record in records:
            assert REQUIRED_LOG_FIELDS.issubset(record)
            assert set(record).issubset(REQUIRED_LOG_FIELDS)
            serialized = json.dumps(record)
            assert "raw_request" not in serialized
            assert "customer" not in serialized.lower()
            assert "phone" not in serialized.lower()
            assert "email" not in serialized.lower()

        endpoint_counts = {
            endpoint: sum(record["endpoint"] == endpoint for record in records)
            for endpoint in ("/predict/eta", "/predict/cancel-risk")
        }
        assert endpoint_counts == {
            "/predict/eta": 100,
            "/predict/cancel-risk": 100,
        }

        metrics = monitor.get_metrics()
        assert metrics["total_predictions"] == 200
        assert metrics["prediction_errors"] == 0
        assert metrics["eta_requests"] == 100
        assert metrics["cancel_requests"] == 100
        assert 0.0 <= metrics["cancel_flag_share"] <= 1.0

        print("SIMULATED_REQUESTS=200")
        print("ETA_REQUESTS=100")
        print("CANCEL_REQUESTS=100")
        print(f"TOTAL_PREDICTIONS={metrics['total_predictions']}")
        print(f"PREDICTION_ERRORS={metrics['prediction_errors']}")
        print(f"CANCEL_FLAG_SHARE={metrics['cancel_flag_share']:.12f}")
        print(f"P50_MS={metrics['p50_ms']:.12f}")
        print(f"P95_MS={metrics['p95_ms']:.12f}")
        print(f"P99_MS={metrics['p99_ms']:.12f}")
        print("REPRESENTATIVE_JSONL_LINES")
        for line in lines[:20]:
            print(line)


def test_prediction_error_counter(tmp_path, monkeypatch):
    log_path = tmp_path / "predictions-error.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_path))

    with TestClient(app) as client:
        monitor = app.state.monitor
        monitor.reset()
        original = app.state.cancel_pipeline.predict_proba

        def failing_prediction(frame):
            raise RuntimeError("controlled test failure")

        app.state.cancel_pipeline.predict_proba = failing_prediction
        try:
            response = client.post("/predict/cancel-risk", json=VALID_REQUEST)
            assert response.status_code == 500
        finally:
            app.state.cancel_pipeline.predict_proba = original

        metrics = monitor.get_metrics()
        assert metrics["total_predictions"] == 1
        assert metrics["prediction_errors"] == 1

        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["endpoint"] == "/predict/cancel-risk"
        assert record["prediction"] is None
        assert record["confidence"] is None
