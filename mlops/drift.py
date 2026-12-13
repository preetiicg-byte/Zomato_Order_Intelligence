"""Data drift detection for Zomato Order Intelligence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def classify_psi(psi):
    if psi < 0.1:
        return "No drift"
    if psi <= 0.2:
        return "Monitor"
    return "Significant drift"


def psi(reference, comparison, bins=10):
    """Calculate PSI with duplicate quantile edges removed."""
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)
    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]
    if reference.size == 0:
        raise ValueError("reference values are empty")
    if comparison.size == 0:
        raise ValueError("comparison values are empty")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(reference, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0, 1

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = np.histogram(reference, bins=edges)[0]
    actual_counts = np.histogram(comparison, bins=edges)[0]
    expected_share = (expected_counts + 1e-4) / (
        expected_counts.sum() + 1e-4 * len(expected_counts)
    )
    actual_share = (actual_counts + 1e-4) / (
        actual_counts.sum() + 1e-4 * len(actual_counts)
    )
    value = float(
        np.sum(
            (actual_share - expected_share)
            * np.log(actual_share / expected_share)
        )
    )
    actual_bin_count = len(edges) - 1
    return value, actual_bin_count


def numeric_drift(reference, comparison):
    """Compute KS and PSI for every numeric input."""
    reference = pd.DataFrame(reference)
    comparison = pd.DataFrame(comparison)
    rows = []
    for feature in NUMERIC_FEATURES:
        reference_values = pd.to_numeric(
            reference[feature],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        comparison_values = pd.to_numeric(
            comparison[feature],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        ks = ks_2samp(reference_values, comparison_values)
        psi_value, bin_count = psi(reference_values, comparison_values, bins=10)
        rows.append({
            "feature": feature,
            "ks_statistic": float(ks.statistic),
            "p_value": float(ks.pvalue),
            "psi": psi_value,
            "bin_count": bin_count,
            "classification": classify_psi(psi_value),
        })
    return rows


def weather_drift(reference, comparison):
    """Compute weather proportions and PSI for four categories."""
    reference_categories = (
        reference["weather"].astype("object").where(
            reference["weather"].notna(),
            "missing",
        )
    )
    comparison_categories = (
        comparison["weather"].astype("object").where(
            comparison["weather"].notna(),
            "missing",
        )
    )

    reference_counts = reference_categories.value_counts(dropna=False)
    comparison_counts = comparison_categories.value_counts(dropna=False)
    rows = {}
    for category in WEATHER_CATEGORIES:
        reference_count = int(reference_counts.get(category, 0))
        comparison_count = int(comparison_counts.get(category, 0))
        rows[category] = {
            "reference_count": reference_count,
            "reference_proportion": reference_count / len(reference),
            "comparison_count": comparison_count,
            "comparison_proportion": comparison_count / len(comparison),
        }

    expected_counts = np.array([
        rows[category]["reference_count"] for category in WEATHER_CATEGORIES
    ], dtype=float)
    actual_counts = np.array([
        rows[category]["comparison_count"] for category in WEATHER_CATEGORIES
    ], dtype=float)
    expected_share = (expected_counts + 1e-4) / (
        expected_counts.sum() + 1e-4 * len(expected_counts)
    )
    actual_share = (actual_counts + 1e-4) / (
        actual_counts.sum() + 1e-4 * len(actual_counts)
    )
    weather_psi = float(
        np.sum(
            (actual_share - expected_share)
            * np.log(actual_share / expected_share)
        )
    )
    return rows, weather_psi, classify_psi(weather_psi)


def create_shifted_test(test, seed=42):
    """Create a temporary test copy with shifted distance and weather."""
    shifted = test.copy()
    valid_distance = shifted["distance_km"].notna()
    shifted.loc[valid_distance, "distance_km"] = (
        shifted.loc[valid_distance, "distance_km"] + 4.0
    )

    target_heavy_rain = int(
        np.rint(len(shifted) * 0.25)
    )
    rng = np.random.default_rng(seed)
    already_heavy = shifted["weather"].eq("heavy_rain")
    current_heavy = int(already_heavy.sum())
    relabel_count = target_heavy_rain - current_heavy
    if relabel_count < 0:
        relabel_count = 0

    candidates = np.flatnonzero(
        shifted["weather"].notna()
        & ~already_heavy.to_numpy()
    )
    missing_candidates = np.flatnonzero(
        shifted["weather"].isna().to_numpy()
    )
    candidate_positions = np.concatenate([candidates, missing_candidates])
    if relabel_count > 0:
        selected = rng.choice(
            candidate_positions,
            size=relabel_count,
            replace=False,
        )
        shifted.iloc[selected, shifted.columns.get_loc("weather")] = "heavy_rain"

    actual_heavy = int(shifted["weather"].eq("heavy_rain").sum())
    if actual_heavy != target_heavy_rain:
        raise AssertionError(
            f"heavy_rain count is {actual_heavy}, expected {target_heavy_rain}"
        )
    return shifted


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def format_number(value, digits=6):
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def main():
    reference = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    shifted = create_shifted_test(test, seed=42)

    unshifted_rows = numeric_drift(reference, test)
    shifted_rows = numeric_drift(reference, shifted)
    unshifted_weather, unshifted_weather_psi, unshifted_weather_status = (
        weather_drift(reference, test)
    )
    shifted_weather, shifted_weather_psi, shifted_weather_status = (
        weather_drift(reference, shifted)
    )

    print("UNSHIFTED NUMERIC DRIFT")
    for row in unshifted_rows:
        print(row)
    print("SHIFTED NUMERIC DRIFT")
    for row in shifted_rows:
        print(row)
    print("UNSHIFTED WEATHER PSI", unshifted_weather_psi, unshifted_weather_status)
    print("SHIFTED WEATHER PSI", shifted_weather_psi, shifted_weather_status)
    print("SHIFTED HEAVY_RAIN COUNT", int(shifted["weather"].eq("heavy_rain").sum()))

    report_rows = [
        "# Part E Task 5 - Data Drift",
        "",
        "## Unshifted Numeric Drift",
        "",
        markdown_table(
            ["Feature", "KS statistic", "p-value", "PSI", "Bins", "Classification"],
            [
                [
                    row["feature"],
                    format_number(row["ks_statistic"], 8),
                    format_number(row["p_value"], 8),
                    format_number(row["psi"], 8),
                    row["bin_count"],
                    row["classification"],
                ]
                for row in unshifted_rows
            ],
        ),
        "",
        "## Shifted Numeric Drift",
        "",
        markdown_table(
            ["Feature", "KS statistic", "p-value", "PSI", "Bins", "Classification"],
            [
                [
                    row["feature"],
                    format_number(row["ks_statistic"], 8),
                    format_number(row["p_value"], 8),
                    format_number(row["psi"], 8),
                    row["bin_count"],
                    row["classification"],
                ]
                for row in shifted_rows
            ],
        ),
        "",
        "## Weather Drift",
        "",
        markdown_table(
            [
                "Comparison",
                "Category",
                "Reference count",
                "Reference proportion",
                "Comparison count",
                "Comparison proportion",
            ],
            [
                [
                    "Unshifted",
                    category,
                    values["reference_count"],
                    format_number(values["reference_proportion"], 8),
                    values["comparison_count"],
                    format_number(values["comparison_proportion"], 8),
                ]
                for category, values in unshifted_weather.items()
            ]
            + [
                [
                    "Shifted",
                    category,
                    values["reference_count"],
                    format_number(values["reference_proportion"], 8),
                    values["comparison_count"],
                    format_number(values["comparison_proportion"], 8),
                ]
                for category, values in shifted_weather.items()
            ],
        ),
        "",
        f"- Unshifted weather PSI: {format_number(unshifted_weather_psi, 8)} "
        f"({unshifted_weather_status})",
        f"- Shifted weather PSI: {format_number(shifted_weather_psi, 8)} "
        f"({shifted_weather_status})",
        f"- Shifted heavy_rain count: {int(shifted['weather'].eq('heavy_rain').sum())}",
        "",
        "## Retraining Rule",
        "",
        "Investigate any feature with PSI in the Monitor or Significant drift band and",
        " compare its KS result and recent production performance before changing the model.",
        " Retrain only after the significant drift persists across a new data window and",
        " business metrics or model quality show a material degradation.",
        "",
    ]

    report_path = Path("docs/verification_log.md")
    existing = report_path.read_text(encoding="utf-8")
    marker = "## Part E Task 5"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip()
    report_path.write_text(
        existing + "\n\n" + "\n".join(report_rows),
        encoding="utf-8",
    )
    print("Report updated: docs/verification_log.md")


if __name__ == "__main__":
    main()
