"""Normalize free-text degrees to the canonical levels the models were trained on.

Models only know the keys of `DEGREE_TO_IDX`; any other string silently falls back to
"bachelors", which used to score "PhD in Physics" and "Master of Science" as a bachelor's.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ml.training.utils import DEGREE_TO_IDX

DEFAULT_DEGREE = "bachelors"

# Highest level first: the first match wins
_DEGREE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "phd",
        re.compile(
            r"\b(?:ph\.?\s?d|d\.?phil|ed\.?d|doctorate|doctoral|doctor of)\b|دكتوراه|دكتوراة",
            re.IGNORECASE,
        ),
    ),
    (
        "masters",
        re.compile(
            r"(?<!scrum )\bmaster(?:['\u2019]?s)?\b|\bm\.?\s?(?:sc|s|a|eng|tech|phil|ba|ed)\b|ماجستير",
            re.IGNORECASE,
        ),
    ),
    (
        "bachelors",
        re.compile(
            r"\b(?:bachelor(?:['\u2019]?s)?|b\.?\s?(?:sc|s|a|eng|tech|ba|ed|e)|undergraduate|licence)\b"
            r"|بكالوريوس|ليسانس",
            re.IGNORECASE,
        ),
    ),
    ("associate", re.compile(r"\bassociate(?:['\u2019]?s)?\b", re.IGNORECASE)),
    # The trained scale has no level below "bootcamp"; secondary education maps to its lowest rank
    (
        "bootcamp",
        re.compile(r"\b(?:boot\s?camp|high school|secondary school|ged)\b|ثانوي", re.IGNORECASE),
    ),
)


def normalize_degree(value: str | None) -> str:
    """Map a free-text degree to a canonical level (`DEFAULT_DEGREE` when unrecognized)."""
    text = (value or "").strip()
    lowered = text.lower()
    if lowered in DEGREE_TO_IDX:
        return lowered
    for level, pattern in _DEGREE_PATTERNS:
        if pattern.search(text):
            return level
    return DEFAULT_DEGREE


def highest_degree(values: Iterable[str]) -> str:
    """Highest canonical level among several degrees, independent of their order."""
    levels = [normalize_degree(v) for v in values]
    return max(levels, key=lambda level: DEGREE_TO_IDX[level]) if levels else DEFAULT_DEGREE
