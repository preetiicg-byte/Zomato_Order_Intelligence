"""Thread-safe prediction logging and in-process monitoring."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PredictionMonitor:
    """Append prediction records and maintain thread-safe runtime metrics."""

    def __init__(
        self,
        log_path: str | os.PathLike[str] = "logs/predictions.jsonl",
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._total_predictions = 0
        self._prediction_errors = 0
        self._eta_requests = 0
        self._cancel_requests = 0
        self._cancel_flags = deque(maxlen=100)
        self._latencies_ms: list[float] = []

    def begin_request(self) -> None:
        with self._lock:
            self._total_predictions += 1

    def _append(self, record: dict[str, Any]) -> None:
        try:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            with self._lock:
                self._prediction_errors += 1

    def record_success(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: float,
        confidence: float | None,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> None:
        with self._lock:
            if endpoint == "/predict/eta":
                self._eta_requests += 1
            elif endpoint == "/predict/cancel-risk":
                self._cancel_requests += 1
                if cancel_flag is not None:
                    self._cancel_flags.append(int(cancel_flag))
            self._latencies_ms.append(float(latency_ms))

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_version": model_version,
                "endpoint": endpoint,
                "prediction": float(prediction),
                "confidence": (
                    float(confidence)
                    if confidence is not None
                    else None
                ),
                "latency_ms": float(latency_ms),
            }
            self._append(record)

    def record_error(
        self,
        *,
        endpoint: str,
        model_version: str,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._prediction_errors += 1
            self._latencies_ms.append(float(latency_ms))
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_version": model_version,
                "endpoint": endpoint,
                "prediction": None,
                "confidence": None,
                "latency_ms": float(latency_ms),
            }
            self._append(record)

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(ordered) - 1)
        fraction = position - lower_index
        return (
            ordered[lower_index] * (1.0 - fraction)
            + ordered[upper_index] * fraction
        )

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            cancel_count = len(self._cancel_flags)
            cancel_flag_share = (
                sum(self._cancel_flags) / cancel_count
                if cancel_count
                else 0.0
            )
            latencies = list(self._latencies_ms)
            return {
                "total_predictions": self._total_predictions,
                "prediction_errors": self._prediction_errors,
                "eta_requests": self._eta_requests,
                "cancel_requests": self._cancel_requests,
                "cancel_flag_share": cancel_flag_share,
                "cancel_flag_percentage": cancel_flag_share * 100.0,
                "latency_count": len(latencies),
                "p50_ms": self._percentile(latencies, 0.50),
                "p95_ms": self._percentile(latencies, 0.95),
                "p99_ms": self._percentile(latencies, 0.99),
            }

    def reset(self) -> None:
        with self._lock:
            self._total_predictions = 0
            self._prediction_errors = 0
            self._eta_requests = 0
            self._cancel_requests = 0
            self._cancel_flags.clear()
            self._latencies_ms.clear()
            try:
                self.log_path.write_text("", encoding="utf-8")
            except Exception:
                self._prediction_errors += 1
