"""Tests for Part D Task 4 grounded answers and threshold selection."""

import json

from src.grounded_answers import (
    REFUSAL_TEXT,
    answer,
    choose_threshold,
    evaluate_threshold,
)


def test_exact_refusal_wording():
    assert REFUSAL_TEXT == "I don't have information about that. Please contact support."


def test_oos_file_has_exactly_eight_and_required_domains():
    with open("data/oos_questions.json", "r", encoding="utf-8") as handle:
        questions = json.load(handle)
    assert len(questions) == 8
    assert sum(row["type"] == "near-domain" for row in questions) >= 3
    assert sum(row["type"] == "far-domain" for row in questions) >= 3


def test_grounded_answer_is_supported_by_retrieved_document():
    result = answer("How long until my cancelled order's money comes back?", threshold=0.0)
    assert not result["refused"]
    assert result["document"] is not None
    with open("data/help_center.json", "r", encoding="utf-8") as handle:
        policy_ids = {row["doc_id"] for row in json.load(handle)}
    assert result["document"] in policy_ids
    assert result["answer"].startswith(result["document"] + ": ")


def test_unsupported_question_refuses_at_high_threshold():
    result = answer("What is the capital of France?", threshold=0.95)
    assert result["refused"]
    assert result["answer"] == REFUSAL_TEXT
    assert result["document"] is None


def test_threshold_selection_and_tie_breaking():
    results = [
        {"threshold": 0.40, "combined_correct_rate": 0.75},
        {"threshold": 0.30, "combined_correct_rate": 0.75},
        {"threshold": 0.50, "combined_correct_rate": 0.50},
    ]
    selected = choose_threshold(results)
    assert selected["threshold"] == 0.30
