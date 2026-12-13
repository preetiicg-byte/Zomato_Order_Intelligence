"""Deterministic ticket triage fallback for Part D."""

from __future__ import annotations

import json
import re
from typing import Iterable


ALLOWED_CATEGORIES = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)


KEYWORD_RULES = {
    "delivery_delay": (
        "late", "rider", "delivery", "arrived", "waiting", "hour",
        "reached", "pickup", "track",
    ),
    "refund": (
        "refund", "money back", "reimbursement", "compensat",
        "cancelled", "cancel",
    ),
    "wrong_item": (
        "wrong", "different dish", "missing", "someone else's",
        "item", "bag", "half",
    ),
    "payment_failure": (
        "payment", "upi", "deduct", "debited", "charged", "card",
        "wallet", "declined",
    ),
    "food_quality": (
        "cold", "stale", "biryani", "bad", "smell", "hair",
        "pizza", "soggy", "undercooked", "oily", "quality",
        "taste", "spoiled",
    ),
    "account": (
        "account", "login", "log in", "phone", "otp", "address",
        "delete", "saved",
    ),
}


def allowed_category_set() -> set[str]:
    return set(ALLOWED_CATEGORIES)


def deterministic_category(text: str) -> str:
    """Classify a ticket using ordered, deterministic keyword rules."""
    normalized = (text or "").lower()
    scores = {category: 0 for category in ALLOWED_CATEGORIES}
    for category, keywords in KEYWORD_RULES.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", normalized):
                scores[category] += 1

    # A few base phrases contain terms that overlap with refund/cancellation
    # language. These phrases give the more specific class a tie-break.
    if "get a refund" in normalized or "refund not received" in normalized:
        scores["refund"] += 2
    if "charged two times" in normalized or "money was deducted" in normalized:
        scores["payment_failure"] += 2
    if "wrong order" in normalized or "different dish" in normalized:
        scores["wrong_item"] += 2
    if "delete my account" in normalized or "log in" in normalized:
        scores["account"] += 2

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if ranked[0][1] == 0:
        return "account"
    return ranked[0][0]


def classify_ticket(text: str, prompt: str) -> dict:
    """Return a valid JSON object or a category error record.

    This interface mirrors a future model-backed implementation. The fallback
    does not call an external model or fabricate a JSON response.
    """
    del prompt
    predicted = deterministic_category(text)
    if predicted not in ALLOWED_CATEGORIES:
        return {"error": "invalid category", "category": None}
    return {"category": predicted}
