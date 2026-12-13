"""Cleaning utilities for the Zomato capstone order data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


MISSING_COLUMNS = ("distance_km", "prep_time_min", "rider_load", "weather")
YEAR_FIRST_FORMAT = "%Y-%m-%d %H:%M"
DAY_FIRST_FORMAT = "%d/%m/%Y %H:%M"


def _audit(cleaned: pd.DataFrame, step_number: int, step_name: str) -> dict:
    """Build one consistent cleaning audit record."""
    missing_columns = [column for column in MISSING_COLUMNS if column in cleaned.columns]
    missing_count = int(cleaned[missing_columns].isna().sum().sum()) if missing_columns else 0
    return {
        "step": step_number,
        "step_name": step_name,
        "row_count": int(len(cleaned)),
        "missing_cell_count": missing_count,
    }


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Clean a raw Zomato orders DataFrame using the four Part A steps.

    The input is never modified. The returned audit is a list of dictionaries
    containing the row count and the count of missing values across only
    ``distance_km``, ``prep_time_min``, ``rider_load``, and ``weather`` after
    each cleaning step.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    required_columns = {
        "order_id",
        "city",
        "weather",
        "order_value_inr",
        "order_ts",
        "items",
        "distance_km",
        "prep_time_min",
        "rider_load",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(
            "clean_orders is missing required columns: " + ", ".join(missing_columns)
        )

    cleaned = df.copy()
    audit: list[dict] = []

    # Step 1: remove exact duplicate rows, retaining the first occurrence.
    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    rows_removed = before_rows - len(cleaned)
    audit.append(_audit(cleaned, 1, "remove exact duplicates"))
    audit[-1]["rows_removed"] = int(rows_removed)

    # Step 2: standardise string values without broadening missing-value handling.
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    cleaned["city"] = cleaned["city"].astype("object")
    cleaned["city"] = cleaned["city"].map(
        lambda value: value.title() if isinstance(value, str) else value
    )
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})

    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    audit.append(_audit(cleaned, 2, "standardise strings"))

    # Step 3: convert order values and parse each order timestamp format explicitly.
    def parse_order_value(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if not isinstance(value, str):
            return np.nan

        match = re.fullmatch(r"\s*(?:INR\s*)?([+-]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?)\s*", value)
        if match is None:
            return np.nan
        return float(match.group(1).replace(",", ""))

    cleaned["order_value_inr"] = cleaned["order_value_inr"].map(parse_order_value).astype(float)

    if cleaned["order_ts"].isna().any():
        raise ValueError("order_ts contains missing values that cannot be parsed")

    order_ts = cleaned["order_ts"].astype("string")
    year_first_mask = order_ts.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    day_first_mask = order_ts.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)
    unknown_mask = ~(year_first_mask | day_first_mask)
    if bool(unknown_mask.any()):
        invalid_values = cleaned.loc[unknown_mask, "order_ts"].head(5).tolist()
        raise ValueError(
            "order_ts contains values outside the two supported formats: "
            + repr(invalid_values)
        )

    parsed_ts = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed_ts.loc[year_first_mask] = pd.to_datetime(
        order_ts.loc[year_first_mask],
        format=YEAR_FIRST_FORMAT,
        errors="coerce",
    )
    parsed_ts.loc[day_first_mask] = pd.to_datetime(
        order_ts.loc[day_first_mask],
        format=DAY_FIRST_FORMAT,
        errors="coerce",
    )

    invalid_dates = parsed_ts.isna()
    if bool(invalid_dates.any()):
        invalid_values = cleaned.loc[invalid_dates, "order_ts"].head(5).tolist()
        raise ValueError("order_ts contains invalid dates: " + repr(invalid_values))

    cleaned["order_ts"] = parsed_ts
    audit.append(_audit(cleaned, 3, "correct data types"))

    # Step 4: remove impossible item counts and negative distances.
    before_rows = len(cleaned)
    impossible_items_mask = cleaned["items"].eq(0)
    negative_distance_mask = pd.to_numeric(cleaned["distance_km"], errors="coerce").lt(0)
    cleaned = cleaned.loc[
        ~(impossible_items_mask | negative_distance_mask)
    ].copy().reset_index(drop=True)
    rows_removed = before_rows - len(cleaned)
    audit.append(_audit(cleaned, 4, "remove impossible values"))
    audit[-1]["rows_removed"] = int(rows_removed)

    if cleaned["order_value_inr"].isna().any():
        raise ValueError("order_value_inr contains values that could not be converted to float")
    if not pd.api.types.is_numeric_dtype(cleaned["order_value_inr"]):
        raise TypeError("order_value_inr must be numeric")

    return cleaned, audit


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add the training-set IQR outlier fence flag to train and test."""
    if "order_value_inr" not in train.columns:
        raise ValueError("Training data is missing order_value_inr")
    if "order_value_inr" not in test.columns:
        raise ValueError("Test data is missing order_value_inr")

    train_out = train.copy()
    test_out = test.copy()
    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence)
        | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence)
        | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    audit = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, audit


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Impute train and test using training-set medians and mode only."""
    train_imputed = train.copy()
    test_imputed = test.copy()
    imputation_values = {}

    numeric_columns = [
        column
        for column in train_imputed.select_dtypes(include=[np.number]).columns
        if train_imputed[column].isna().any()
    ]
    for column in numeric_columns:
        median = float(train_imputed[column].median())
        if pd.isna(median):
            raise ValueError(
                f"Cannot impute {column}: training column has no usable numeric values"
            )
        train_imputed[column] = train_imputed[column].fillna(median)
        test_imputed[column] = test_imputed[column].fillna(median)
        imputation_values[column] = median

    if "weather" in train_imputed.columns:
        mode_values = train_imputed["weather"].mode(dropna=True)
        if mode_values.empty:
            raise ValueError("Cannot impute weather: training weather column has no mode")
        weather_mode = mode_values.iloc[0]
        train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
        test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)
        imputation_values["weather"] = weather_mode

    assert not train_imputed.isna().any().any(), "Training imputation left missing values"
    assert not test_imputed.isna().any().any(), "Test imputation left missing values"

    return train_imputed, test_imputed, imputation_values
