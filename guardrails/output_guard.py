"""PII masking and URL allow-list output guard."""

from __future__ import annotations

import re
from urllib.parse import urlparse


ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "support.zomato.com",
    "help.zomato.com",
}

EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(r"(?<!\d)\d{10}(?!\d)")
CARD_PATTERN = re.compile(r"(?<!\d)\d{16}(?!\d)")
URL_PATTERN = re.compile(r"https?://[^\s<>\])]+", re.IGNORECASE)


def _allowed_domain(netloc):
    domain = netloc.lower().split("@")[-1]
    if ":" in domain:
        domain = domain.split(":", 1)[0]
    return domain in ALLOWED_DOMAINS


def mask_pii(text: str) -> str:
    output = EMAIL_PATTERN.sub("[EMAIL]", text)
    output = CARD_PATTERN.sub("[CARD]", output)
    output = PHONE_PATTERN.sub("[PHONE]", output)
    return output


def filter_urls(text: str) -> str:
    def replacement(match):
        url = match.group(0).rstrip(".,")
        parsed = urlparse(url)
        if _allowed_domain(parsed.netloc):
            return url
        return "[LINK REMOVED]"

    return URL_PATTERN.sub(replacement, text)


def guard_output(text: str) -> str:
    return mask_pii(filter_urls(text))
