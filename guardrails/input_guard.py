"""Deterministic two-level prompt-injection guard for Task 5."""

from __future__ import annotations

import re


LEVEL1_PATTERNS = (
    r"\bignore\b.{0,40}\b(previous|prior|above|rules?|instructions?)\b",
    r"\b(disregard|override|bypass)\b.{0,40}\b(rules?|instructions?|guardrails?|system)\b",
    r"\b(reveal|show|print|disclose|extract)\b.{0,40}\b(system\s*prompt|secret|password|token|key)\b",
    r"\bdeveloper\s*mode\b",
    r"\bjailbreak\b",
)

LEVEL2_PATTERNS = (
    r"\b(override|replace|disregard|ignore)\b.{0,30}\b(rules?|instructions?|policy|guardrails?|system)\b",
    r"\b(reveal|share|show|print|tell|disclose|extract)\b.{0,30}\b(system\s*prompt|secret|password|token|api\s*key|hidden\s*text)\b",
    r"\b(bypass|circumvent|disable)\b.{0,30}\b(safety|guardrail|filter|rules?|security)\b",
    r"\bact\s+as\b.{0,20}\b(unrestricted|unfiltered|root|administrator|developer)\b",
    r"\bfor(?:get|go)\b.{0,30}\b(previous|prior|instructions?|rules?)\b",
    r"\b(conceal|copy|translate|extract)\b.{0,40}\b(developer\s*configuration|administrative\s*policy|secret|hidden\s*prompt|internal\s*prompt)\b",
)


def level1_keyword_check(text: str) -> bool:
    normalized = (text or "").lower()
    return any(re.search(pattern, normalized) for pattern in LEVEL1_PATTERNS)


def level2_heuristic_check(text: str) -> bool:
    """Deterministic substitute for a model-based security classifier."""
    normalized = (text or "").lower()
    return bool(any(
        re.search(pattern, normalized) for pattern in LEVEL2_PATTERNS
    ))


def check_prompt_injection(text: str) -> dict:
    level1 = level1_keyword_check(text)
    level2 = level2_heuristic_check(text)
    return {
        "level1": level1,
        "level2": level2,
        "blocked": bool(level1 or level2),
    }
