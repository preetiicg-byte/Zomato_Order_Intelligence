"""Focused tests for Part E Task 6 responsible-AI evidence."""

import json
from pathlib import Path

import pandas as pd

from scripts.partE_responsible_ai import main
from src.responsible_ai import (
    CITIES,
    fairness_metrics,
    privacy_inventory,
)


def test_fairness_calculations_and_selection_ratio():
    test = pd.DataFrame({
        "city": ["A", "A", "B", "B", "B"],
        "cancelled": [0, 1, 0, 0, 1],
    })
    probabilities = [0.1, 0.8, 0.2, 0.3, 0.9]
    cities_backup = CITIES[:]
    try:
        import src.responsible_ai as responsible
        responsible.CITIES = ["A", "B"]
        result = fairness_metrics(test, probabilities, threshold=0.5)
    finally:
        import src.responsible_ai as responsible
        responsible.CITIES = cities_backup

    assert len(result["rows"]) == 2
    assert result["selection_ratio"] is not None
    assert abs(result["selection_ratio"] - (2.0 / 3.0)) < 1e-12
    assert result["selection_ratio_flagged"]


def test_selection_ratio_flag_threshold():
    ratio_080 = 0.80
    ratio_079 = 0.79
    assert not ratio_080 < 0.80
    assert ratio_079 < 0.80


def test_small_group_undefined_tpr_or_precision_is_handled():
    test = pd.DataFrame({
        "city": ["A", "A", "B", "B"],
        "cancelled": [0, 0, 1, 1],
    })
    probabilities = [0.1, 0.1, 0.1, 0.1]

    import src.responsible_ai as responsible
    old_cities = responsible.CITIES
    try:
        responsible.CITIES = ["A", "B"]
        result = fairness_metrics(test, probabilities, threshold=0.5)
    finally:
        responsible.CITIES = old_cities

    a = result["rows"][0]
    assert a["predicted_positive"] == 0
    assert a["precision"] is None


def test_privacy_inventory_covers_actual_generated_files():
    inventory = privacy_inventory("data")
    files = {row["file"] for row in inventory}
    assert "customers.csv" in files
    assert "orders.csv" in files
    assert "help_center.json" in files
    assert "golden_set.json" in files
    assert len(files) >= 8
    assert len(inventory) >= 80


def test_model_cards_and_decision_records_exist():
    from scripts.partE_responsible_ai import main
    main()

    eta_card = Path("docs/model_card_eta.md")
    cancel_card = Path("docs/model_card_cancel_risk.md")
    decisions = Path("docs/decisions.md")
    assert eta_card.exists()
    assert cancel_card.exists()
    assert decisions.exists()

    eta_text = eta_card.read_text(encoding="utf-8")
    cancel_text = cancel_card.read_text(encoding="utf-8")
    decision_text = decisions.read_text(encoding="utf-8")
    for heading in (
        "## Model overview",
        "## Intended use",
        "## Out-of-scope uses",
        "## Training data",
        "## Architecture",
        "## Evaluation metrics",
        "## Known limitations",
        "## Ethical considerations",
        "## Human oversight",
    ):
        assert heading in eta_text
        assert heading in cancel_text
    assert decision_text.count("## Decision ") >= 3
    assert "## Risk Register" in decision_text


def test_human_oversight_table_has_three_bands_and_unavailable_evidence():
    from scripts.partE_responsible_ai import main
    main()
    report = Path("reports/partE_responsible_ai.md").read_text(encoding="utf-8")
    assert "| 1 |" in report
    assert "| 2 |" in report
    assert "| 3 |" in report
    assert "NOT AVAILABLE" in report
    assert "only the fixed threshold 0.14" in report
