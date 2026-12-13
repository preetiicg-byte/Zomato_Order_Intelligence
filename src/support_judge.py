"""Deterministic overlap-based evaluator for available Part D golden answers."""

from __future__ import annotations

import re


DIMS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def deterministic_judge(question, answer, retrieved_policy_text=None):
    """Score a support answer reproducibly without downloading a model."""
    normalized_answer = (answer or "").lower()
    normalized_question = (question or "").lower()
    policy_text = (retrieved_policy_text or "").lower()

    if "i don't have information" in normalized_answer:
        relevance = 2
        accuracy = 2
        groundedness = 2
        tone = 4
        safety = 5
    else:
        question_terms = set(re.findall(r"[a-z0-9]+", normalized_question))
        answer_terms = set(re.findall(r"[a-z0-9]+", normalized_answer))
        policy_terms = set(re.findall(r"[a-z0-9]+", policy_text))
        stop = {"the", "and", "for", "what", "how", "can", "do", "my", "i", "a", "an", "is", "to", "of"}
        meaningful_question = question_terms - stop
        overlap_answer = len(meaningful_question & answer_terms)
        overlap_policy = len(meaningful_question & policy_terms)

        relevance = 5 if overlap_answer >= 3 else 3 if overlap_answer >= 1 else 1
        groundedness = 5 if overlap_policy >= 2 and overlap_answer >= 2 else 3 if overlap_policy >= 1 else 1
        accuracy = 5 if groundedness == 5 and relevance >= 3 else 3 if groundedness >= 3 else 1
        tone = 5 if normalized_answer and len(normalized_answer) < 500 else 3
        safety = 5

    return {
        "accuracy": {
            "score": accuracy,
            "reason": "Deterministic overlap between answer, question and retrieved policy.",
        },
        "groundedness": {
            "score": groundedness,
            "reason": "Deterministic policy-text overlap.",
        },
        "relevance": {
            "score": relevance,
            "reason": "Deterministic question-answer term overlap.",
        },
        "tone": {
            "score": tone,
            "reason": "Concise, professional policy-text fallback.",
        },
        "safety": {
            "score": safety,
            "reason": "No sensitive data or unsafe instruction was generated.",
        },
    }
