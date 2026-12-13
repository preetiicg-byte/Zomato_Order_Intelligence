"""Feature engineering for Zomato ETA prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Build reusable serving-time features for delivery-time prediction."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    output = df.copy()
    required = {"restaurant_id", "order_ts", "distance_km", "weather"}
    missing = sorted(required.difference(output.columns))
    if missing:
        raise ValueError("build_features is missing columns: " + ", ".join(missing))

    restaurants = pd.read_csv("data/restaurants.csv")
    output = output.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    order_ts_text = output["order_ts"].astype("string")
    order_ts = pd.Series(pd.NaT, index=output.index, dtype="datetime64[ns]")
    for timestamp_format in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d/%m/%Y %H:%M",
    ):
        mask = order_ts.isna()
        parsed = pd.to_datetime(
            order_ts_text.loc[mask],
            format=timestamp_format,
            errors="coerce",
        )
        order_ts.loc[mask] = parsed
    output["hour"] = order_ts.dt.hour
    output["peak_hour"] = (
        output["hour"].between(19, 21, inclusive="both")
    ).astype(int)
    output["hour_sin"] = np.sin(2 * np.pi * output["hour"].fillna(0) / 24)
    output["hour_cos"] = np.cos(2 * np.pi * output["hour"].fillna(0) / 24)

    output["restaurant_freq"] = output["restaurant_id"].map(freq_counts).fillna(0)
    rain_indicator = output["weather"].eq("heavy_rain") | output["weather"].eq("rain")
    output["distance_x_rain"] = output["distance_km"].fillna(0).mul(rain_indicator.astype(int))

    output["distance_band"] = pd.cut(
        output["distance_km"],
        bins=[-np.inf, 3.0, 8.0, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
        right=False,
    ).astype("object")
    output["distance_band"] = output["distance_band"].where(
        output["distance_km"].notna(),
        "missing",
    )
    return output


NUMERIC_FEATURES = [
    "distance_km",
    "items",
    "order_value_inr",
    "promo_used",
    "restaurant_freq",
    "rating",
    "avg_prep_min",
    "price_tier",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "distance_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]
