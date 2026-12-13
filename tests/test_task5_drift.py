"""Focused tests for Part E Task 5 drift detection."""

import numpy as np
import pandas as pd

from mlops.drift import (
    NUMERIC_FEATURES,
    classify_psi,
    create_shifted_test,
    numeric_drift,
    psi,
    weather_drift,
)


def test_psi_identical_distributions_is_zero():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result, bin_count = psi(values, values.copy(), bins=10)
    assert abs(result) < 1e-12
    assert bin_count >= 1


def test_duplicate_quantile_edges_are_dropped():
    reference = np.zeros(100)
    comparison = np.zeros(100)
    result, bin_count = psi(reference, comparison, bins=10)
    assert result == 0.0
    assert bin_count == 1


def test_missing_values_are_ignored_and_weather_categories_present():
    reference = pd.DataFrame({
        "weather": ["clear", "rain", np.nan, "heavy_rain", "clear"],
        "items": [1, 2, np.nan, 4, 5],
    })
    comparison = pd.DataFrame({
        "weather": ["clear", "rain", np.nan, "heavy_rain", "missing"],
        "items": [1, 2, np.nan, 4, 5],
    })
    weather, weather_psi, status = weather_drift(reference, comparison)
    assert set(weather) == {"clear", "rain", "heavy_rain", "missing"}
    assert sum(row["reference_proportion"] for row in weather.values()) == 1.0
    assert isinstance(status, str)


def test_promo_used_single_bin_for_identical_binary_distributions():
    reference = pd.DataFrame({
        feature: np.zeros(20)
        for feature in NUMERIC_FEATURES
    })
    comparison = reference.copy()
    reference["promo_used"] = np.array([0] * 15 + [1] * 5)
    comparison["promo_used"] = reference["promo_used"].copy()
    rows = numeric_drift(reference, comparison)
    promo = next(row for row in rows if row["feature"] == "promo_used")
    assert promo["bin_count"] == 1
    assert abs(promo["psi"]) < 1e-12


def test_shifted_distance_and_weather_are_reproducible():
    test = pd.DataFrame({
        "distance_km": [0.0, 1.0, np.nan, 5.0, 10.0] * 40,
        "weather": ["clear", "rain", np.nan, "heavy_rain", "clear"] * 40,
    })
    first = create_shifted_test(test, seed=42)
    second = create_shifted_test(test, seed=42)
    pd.testing.assert_frame_equal(first, second)

    valid = test["distance_km"].notna()
    np.testing.assert_allclose(
        first.loc[valid, "distance_km"],
        test.loc[valid, "distance_km"] + 4.0,
    )
    target = int(np.rint(len(test) * 0.25))
    assert int(first["weather"].eq("heavy_rain").sum()) == target


def test_acceptance_threshold_classification():
    assert classify_psi(0.099) == "No drift"
    assert classify_psi(0.100) == "Monitor"
    assert classify_psi(0.200) == "Monitor"
    assert classify_psi(0.201) == "Significant drift"


def test_actual_project_shifted_distance_is_significant_and_unshifted_is_not():
    reference = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    unshifted = numeric_drift(reference, test)
    unshifted_by_feature = {
        row["feature"]: row
        for row in unshifted
    }
    assert unshifted_by_feature["distance_km"]["classification"] != "Significant drift"

    shifted = create_shifted_test(test, seed=42)
    shifted_rows = numeric_drift(reference, shifted)
    shifted_by_feature = {
        row["feature"]: row
        for row in shifted_rows
    }
    assert shifted_by_feature["distance_km"]["classification"] == "Significant drift"
