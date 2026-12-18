"""Route a question to single-contract lookup or cross-contract comparison.

A rule-based router: it's free, instant, deterministic and easy to test. The UI and
CLI also let the user force a mode when the rules guess wrong.
"""
from __future__ import annotations

import re

COMPARE_PATTERNS = re.compile(
    r"\b(compare|comparison|versus|vs\.?|across|rank|ranking)\b"
    r"|\bwhich (vendor|contract|agreement|provider|supplier)s?\b"
    r"|\b(all|every|each) (of the |our )?(vendor|contract|agreement|provider|supplier)s?\b"
    r"|\b(highest|lowest|longest|shortest|strictest|most generous|least|best|worst)\b",
    re.I,
)


def route(question: str, vendors_mentioned: list[str]) -> str:
    if len(vendors_mentioned) >= 2:
        return "compare"
    if len(vendors_mentioned) == 1 and not re.search(r"\b(other|all|every|across)\b", question, re.I):
        return "lookup"
    return "compare" if COMPARE_PATTERNS.search(question) else "lookup"
