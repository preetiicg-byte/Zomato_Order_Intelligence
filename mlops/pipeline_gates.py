"""Release gates for Zomato Order Intelligence models."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error


TARGET = "cancelled"
MINORITY_SHARE_THRESHOLD = 0.05
EXPECTED_TRAIN_COLUMN_COUNT = 17
EXPECTED_FEATURE_COLUMN_COUNT = 16


@dataclass
class GateResult:
    name: str
    passed: bool
    details: str


def impute_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the established training-only median/mode imputation to the gate copy."""
    imputed = frame.copy()
    numeric_columns = imputed.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        if imputed[column].isna().any():
            median = imputed[column].median()
            if pd.isna(median):
                raise ValueError(f"Cannot impute {column}: no training median")
            imputed[column] = imputed[column].fillna(median)
    if "weather" in imputed.columns:
        mode_values = imputed["weather"].mode(dropna=True)
        if mode_values.empty:
            raise ValueError("Cannot impute weather: no training mode")
        imputed["weather"] = imputed["weather"].fillna(mode_values.iloc[0])
    return imputed


def data_gate(train_path: Path, minority_share_threshold: float = MINORITY_SHARE_THRESHOLD) -> GateResult:
    """Validate the Part A training frame and the imputed gate copy."""
    if not train_path.is_file():
        return GateResult(
            "DATA",
            False,
            f"Training data not found: {train_path}",
        )

    frame = pd.read_csv(
        train_path,
        keep_default_na=False,
        na_values=[""],
    )
    reasons = []

    if len(frame.columns) != EXPECTED_TRAIN_COLUMN_COUNT:
        reasons.append(
            f"expected column count {EXPECTED_TRAIN_COLUMN_COUNT}, "
            f"found {len(frame.columns)}"
        )

    if TARGET not in frame.columns:
        reasons.append(f"missing target column {TARGET}")
    else:
        target_values = set(frame[TARGET].dropna().unique().tolist())
        if not target_values.issubset({0, 1}):
            reasons.append(
                f"{TARGET} is not binary; found values {sorted(target_values)}"
            )
        if frame[TARGET].isna().any():
            reasons.append(f"{TARGET} contains missing values")

        minority_share = float(frame[TARGET].mean())
        if minority_share > 0.5:
            minority_share = 1.0 - minority_share
        if minority_share < minority_share_threshold:
            reasons.append(
                f"minority share {minority_share:.6f} is below "
                f"{minority_share_threshold:.6f}"
            )

    try:
        imputed = impute_training_frame(frame)
        if imputed.isna().any().any():
            missing_columns = imputed.columns[
                imputed.isna().any()
            ].tolist()
            reasons.append(
                "missing values remain after imputation in: "
                + ", ".join(missing_columns)
            )
    except Exception as error:
        return GateResult("DATA", False, f"imputation failed: {error}")

    feature_columns = [
        column
        for column in imputed.columns
        if column != TARGET
    ]
    if len(feature_columns) != EXPECTED_FEATURE_COLUMN_COUNT:
        reasons.append(
            f"expected feature count {EXPECTED_FEATURE_COLUMN_COUNT}, "
            f"found {len(feature_columns)}"
        )

    constant_features = [
        column
        for column in feature_columns
        if imputed[column].nunique(dropna=False) <= 1
    ]
    if constant_features:
        reasons.append(
            "constant feature columns: " + ", ".join(constant_features)
        )

    if reasons:
        return GateResult("DATA", False, "; ".join(reasons))
    minority_share = float(frame[TARGET].mean())
    minority_share = min(minority_share, 1.0 - minority_share)
    return GateResult(
        "DATA",
        True,
        f"17 columns, 16 features, no missing values after imputation, "
        f"binary target, no constant features, minority share "
        f"{minority_share:.6f}",
    )


def model_gate() -> GateResult:
    """Compare existing saved models with the Part B baseline and PR-AUC criterion."""
    eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    test = pd.read_csv("data/test.csv")
    reasons = []

    baseline_predictions = np.full(
        len(test),
        float(pd.read_csv("data/train.csv")[ "delivery_time_min"].mean()),
    )
    baseline_rmse = float(np.sqrt(
        mean_squared_error(
            test["delivery_time_min"],
            baseline_predictions,
        )
    ))
    eta_predictions = eta_pipeline.predict(test)
    eta_rmse = float(np.sqrt(
        mean_squared_error(
            test["delivery_time_min"],
            eta_predictions,
        )
    ))
    eta_reduction = 1.0 - eta_rmse / baseline_rmse
    if eta_reduction < 0.30:
        reasons.append(
            f"ETA RMSE reduction {eta_reduction:.6f} is below 0.30 "
            f"(baseline {baseline_rmse:.6f}, final {eta_rmse:.6f})"
        )

    cancel_probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    cancel_pr_auc = float(
        average_precision_score(
            test[TARGET],
            cancel_probabilities,
        )
    )
    positive_rate = float(test[TARGET].mean())
    if cancel_pr_auc < 2.0 * positive_rate:
        reasons.append(
            f"cancellation PR-AUC {cancel_pr_auc:.6f} is below twice "
            f"positive rate {2.0 * positive_rate:.6f}"
        )

    if (
        not np.isfinite(cancel_probabilities).all()
    ):
        reasons.append(
            "cancellation probabilities contain NaN or infinite values"
        )

    if reasons:
        return GateResult("MODEL", False, "; ".join(reasons))
    return GateResult(
        "MODEL",
        True,
        f"ETA baseline RMSE {baseline_rmse:.6f}, final RMSE "
        f"{eta_rmse:.6f}, reduction {eta_reduction:.6f}; "
        f"cancellation PR-AUC {cancel_pr_auc:.6f}, positive rate "
        f"{positive_rate:.6f}, required 2x {2.0 * positive_rate:.6f}; "
        f"probabilities finite",
    )


def output_gate() -> GateResult:
    """Verify ETA positivity and binary cancellation labels."""
    eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    threshold_config = json.loads(
        Path("models/cancel_threshold.json").read_text(encoding="utf-8")
    )
    threshold = float(threshold_config["threshold"])
    test = pd.read_csv("data/test.csv")

    eta_predictions = eta_pipeline.predict(test)
    cancel_probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    cancel_labels = (cancel_probabilities >= threshold).astype(int)

    reasons = []
    if not np.isfinite(eta_predictions).all():
        reasons.append("ETA predictions contain NaN or infinite values")
    elif not np.all(eta_predictions > 0):
        reasons.append("ETA predictions are not strictly positive")

    if not np.isfinite(cancel_probabilities).all():
        reasons.append("cancellation probabilities contain NaN or infinite values")

    unique_labels = set(cancel_labels.tolist())
    if not unique_labels.issubset({0, 1}):
        reasons.append(
            f"cancellation labels contain values outside 0/1: {sorted(unique_labels)}"
        )

    if reasons:
        return GateResult("OUTPUT", False, "; ".join(reasons))
    return GateResult(
        "OUTPUT",
        True,
        f"ETA predictions finite and strictly positive "
        f"({len(eta_predictions)} rows); cancellation labels binary "
        f"{sorted(unique_labels)} at threshold {threshold:.6f}",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Zomato Part E release gates")
    parser.add_argument(
        "--train-path",
        default="data/train.csv",
        help="Training CSV used by the data gate",
    )
    parser.add_argument(
        "--minority-share-threshold",
        type=float,
        default=MINORITY_SHARE_THRESHOLD,
        help="Configurable minority positive-class threshold",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results = [
        data_gate(
            Path(args.train_path),
            args.minority_share_threshold,
        ),
        model_gate(),
        output_gate(),
    ]
    overall_pass = True
    for result in results:
        print(f"{result.name} GATE: {'PASS' if result.passed else 'FAIL'}")
        print(f"  {result.details}")
        if not result.passed:
            overall_pass = False

    if not overall_pass:
        for result in results:
            if not result.passed:
                print(
                    f"FAILED GATE: {result.name}; reason: {result.details}",
                    file=sys.stderr,
                )
        return 1
    print("OVERALL RELEASE GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
