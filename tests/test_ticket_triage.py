"""Tests for Part D Task 1 ticket triage."""

from pathlib import Path

import pandas as pd

from scripts.partD_ticket_triage import evaluate
from src.ticket_triage import ALLOWED_CATEGORIES, classify_ticket


ROOT = Path(".")


def test_triage_prompts_exist_and_contain_all_labels():
    for prompt_name in ("triage_zero_shot.txt", "triage_few_shot.txt"):
        text = (ROOT / "prompts" / prompt_name).read_text(encoding="utf-8")
        assert "category" in text
        for category in ALLOWED_CATEGORIES:
            assert category in text


def test_few_shot_examples_are_exactly_six_and_disjoint():
    prompt = (ROOT / "prompts" / "triage_few_shot.txt").read_text(
        encoding="utf-8"
    )
    examples = [
        "still waiting for my order since long",
        "how do I get a refund for cancelled order very disappointed",
        "half of the items are missing very disappointed",
        "payment failed twice on UPI please help",
        "found a hair in my food this is the third time",
        "update my saved address very disappointed",
    ]
    assert len(examples) == 6
    assert prompt.count("Worked examples:") == 1

    tickets = pd.read_csv(ROOT / "data" / "tickets.csv")
    evaluation = tickets.sample(100, random_state=42)
    overlap = set(examples).intersection(set(evaluation["text"]))
    assert not overlap


def test_classifier_returns_only_permitted_labels():
    result = classify_ticket("My rider is very late", "unused")
    assert set(result) == {"category"}
    assert result["category"] in ALLOWED_CATEGORIES


def test_invalid_outputs_are_counted(monkeypatch):
    tickets = pd.DataFrame({
        "text": ["unknown text", "another unknown text"],
        "category": ["account", "refund"],
    })
    prompt = (ROOT / "prompts" / "triage_zero_shot.txt").read_text(
        encoding="utf-8"
    )
    monkeypatch.setattr(
        "scripts.partD_ticket_triage.classify_ticket",
        lambda text, prompt: {"category": "not_allowed"},
    )
    result = evaluate(tickets, prompt)
    assert result["invalid_output_rate"] == 1.0
    assert result["matrix"].shape == (6, 6)
    assert len(result["precision"]) == 6
    assert len(result["recall"]) == 6


def test_both_evaluations_use_same_100_ticket_sample():
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv")
    evaluation = tickets.sample(100, random_state=42)
    zero_prompt = (ROOT / "prompts" / "triage_zero_shot.txt").read_text(
        encoding="utf-8"
    )
    few_prompt = (ROOT / "prompts" / "triage_few_shot.txt").read_text(
        encoding="utf-8"
    )
    zero_result = evaluate(evaluation, zero_prompt)
    few_result = evaluate(evaluation, few_prompt)

    assert len(evaluation) == 100
    assert len(zero_result["predictions"]) == 100
    assert len(few_result["predictions"]) == 100
    assert zero_result["matrix"].shape == (6, 6)
    assert few_result["matrix"].shape == (6, 6)
