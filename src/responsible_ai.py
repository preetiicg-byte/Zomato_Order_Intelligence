"""Responsible-AI utilities for Part E Task 6."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


def fairness_metrics(test, probabilities, threshold):
    """Calculate cancellation-risk fairness metrics per city."""
    frame = test.copy()
    frame["predicted"] = (np.asarray(probabilities) >= threshold).astype(int)
    frame["actual"] = frame["cancelled"].astype(int)

    rows = []
    selection_rates = []
    tprs = []
    for city in CITIES:
        group = frame.loc[frame["city"] == city]
        total = len(group)
        positives = int(group["actual"].sum())
        negatives = total - positives
        predicted_positive = int(group["predicted"].sum())
        true_positives = int(((group["actual"] == 1) & (group["predicted"] == 1)).sum())
        false_positives = int(((group["actual"] == 0) & (group["predicted"] == 1)).sum())

        selection_rate = predicted_positive / total if total else None
        tpr = true_positives / positives if positives else None
        fpr = false_positives / negatives if negatives else None
        precision = (
            true_positives / predicted_positive
            if predicted_positive
            else None
        )

        rows.append({
            "city": city,
            "rows": total,
            "positives": positives,
            "predicted_positive": predicted_positive,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "selection_rate": selection_rate,
            "tpr": tpr,
            "fpr": fpr,
            "precision": precision,
        })
        if selection_rate is not None:
            selection_rates.append(selection_rate)
        if tpr is not None:
            tprs.append(tpr)

    demographic_parity = (
        max(selection_rates) - min(selection_rates)
        if selection_rates
        else None
    )
    equal_opportunity = (
        max(tprs) - min(tprs)
        if tprs
        else None
    )
    selection_ratio = (
        min(selection_rates) / max(selection_rates)
        if selection_rates and max(selection_rates) > 0
        else None
    )
    return {
        "rows": rows,
        "demographic_parity_difference": demographic_parity,
        "equal_opportunity_difference": equal_opportunity,
        "selection_ratio": selection_ratio,
        "selection_ratio_flagged": (
            selection_ratio is not None and selection_ratio < 0.80
        ),
    }


def privacy_inventory(data_dir="data"):
    """Inventory every column/field in generated CSV and JSON data files."""
    rows = []
    files = sorted(
        glob.glob(str(Path(data_dir) / "*.csv"))
        + glob.glob(str(Path(data_dir) / "*.json"))
    )

    for file_name in files:
        path = Path(file_name)
        if path.suffix == ".csv":
            frame = pd.read_csv(path, nrows=0)
            fields = frame.columns.tolist()
        else:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list) and payload:
                fields = sorted({
                    key
                    for item in payload
                    if isinstance(item, dict)
                    for key in item
                })
            elif isinstance(payload, dict):
                fields = sorted(payload)
            else:
                fields = []

        for field in fields:
            lower = field.lower()
            if lower in {
                "order_id",
                "customer_id",
                "restaurant_id",
                "user_id",
                "ticket_id",
                "doc_id",
            }:
                classification = "direct identifier"
                include = "No"
                reason = "Generated identifier can directly identify or link a record."
            elif lower in {
                "city",
                "order_ts",
                "text",
                "question",
            }:
                classification = "quasi-identifier"
                include = "No"
                reason = "Location, time or free text can become identifying when combined."
            else:
                classification = "non-identifying"
                include = "No"
                reason = "No direct personal identity value; still excluded from prediction logs unless operationally required."

            rows.append({
                "file": path.name,
                "field": field,
                "classification": classification,
                "include_in_logs": include,
                "reason": reason,
            })
    return rows
