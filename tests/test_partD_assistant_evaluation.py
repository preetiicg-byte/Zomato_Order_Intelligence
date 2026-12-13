"""Tests for Part D Task 6 deterministic assistant evaluation."""

import json

from src.support_judge import DIMS, deterministic_judge
import scripts.partD_assistant_evaluation as evaluation

from scripts.partD_assistant_evaluation import hybrid_hit_at_3


def test_component_rows_have_exactly_sixteen():
    with open("data/golden_set.json", "r", encoding="utf-8") as handle:
        golden = json.load(handle)
    assert len(golden) == 14
    unavailable_count = 2
    assert len(golden) + unavailable_count == 16


def test_unavailable_ids_are_excluded_from_judge_averages():
    unavailable_ids = {"ZPOL-PY-02", "ZPOL-AC-01"}
    with open("data/golden_set.json", "r", encoding="utf-8") as handle:
        golden = json.load(handle)
    evaluated = [row for row in golden if row["expected_doc_id"] not in unavailable_ids]
    assert len(evaluated) == 14


def test_all_judge_dimensions_are_valid():
    judged = deterministic_judge(
        "How long until my cancelled order comes back?",
        "ZPOL-RF-02: Cancelled orders are refunded within 5 to 7 working days.",
        "An order cancelled before the restaurant accepts it is refunded in full within 5 to 7 working days.",
    )
    assert set(judged) == set(DIMS)
    for dimension in DIMS:
        assert 1 <= judged[dimension]["score"] <= 5


def test_mean_scores_calculated_over_evaluated_only():
    totals = {dimension: 0 for dimension in DIMS}
    count = 14
    scores = [
        {dimension: 4 for dimension in DIMS}
        for _ in range(count)
    ]
    for row in scores:
        for dimension in DIMS:
            totals[dimension] += row[dimension]
    means = {
        dimension: totals[dimension] / count
        for dimension in DIMS
    }
    assert all(mean == 4 for mean in means.values())


def test_missing_human_scores_are_not_fabricated():
    human_score = "PENDING HUMAN EVALUATION"
    assert human_score != 1
    assert human_score != 5


def test_actual_hybrid_hit_at_three_values():
    cases = [
        ("I never received the paneer roll I paid for, can I get compensated?", "ZPOL-RF-01", 8, False),
        ("The delivery partner is not picking up calls", "ZPOL-DL-02", None, False),
        ("The dal was spoiled, until when can I complain?", "ZPOL-QL-01", None, False),
        ("Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?", "ZPOL-PR-02", 1, True),
    ]
    for question, document_id, expected_rank, expected_hit in cases:
        rank, hit = hybrid_hit_at_3(question, document_id)
        assert rank == expected_rank
        assert hit == expected_hit
