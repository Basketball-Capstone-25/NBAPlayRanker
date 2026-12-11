"""
Small text and number helpers shared by every NLP module.

These used to be copied into each module with slightly different behaviour.
Keeping one version here means the parser, pipeline and explainer clean text,
read numbers and remove duplicates the same way.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, List, Optional, Sequence, Tuple

try:
    from .nlp_lexicon import WORD_NUMBERS, compile_pattern  # type: ignore
except Exception:  # pragma: no cover
    from nlp_lexicon import WORD_NUMBERS, compile_pattern

_WS_RE = re.compile(r"\s+")
_LIST_PUNCT_RE = re.compile(r"[,;]+")
_TYPOGRAPHIC = (("\u2014", "-"), ("\u2013", "-"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'))


def clean_space(text: str) -> str:
    """Trim the text and collapse runs of whitespace to one space."""
    return _WS_RE.sub(" ", (text or "").strip())


def plain_punctuation(text: str) -> str:
    """Replace typographic dashes and quotes with their plain keyboard forms."""
    for fancy, plain in _TYPOGRAPHIC:
        text = text.replace(fancy, plain)
    return text


def normalize_prompt(text: str, drop_list_punctuation: bool = True) -> str:
    """Lowercase a prompt, use plain punctuation and collapse whitespace.

    Commas and semicolons are removed by default so phrases split by list
    punctuation still match the extraction rules.
    """
    normalized = plain_punctuation((text or "").strip().lower())
    if drop_list_punctuation:
        normalized = _LIST_PUNCT_RE.sub(" ", normalized)
    return clean_space(normalized)


def dedupe_keep_order(values: Iterable[Any]) -> List[str]:
    """Keep the first copy of each nonempty value, trimmed, in its original order."""
    out: List[str] = []
    seen = set()
    for value in values:
        if not value:
            continue
        key = str(value).strip()
        if not key or key in seen:
            continue
        out.append(key)
        seen.add(key)
    return out


def safe_float(value: Any) -> Optional[float]:
    """Convert a value to a finite float, or return None."""
    try:
        number = float(value)
    except Exception:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def clamp(value: float, lo: float, hi: float) -> float:
    """Limit a number to the inclusive range lo..hi."""
    return float(max(lo, min(hi, value)))


def num_from_token(token: str) -> Optional[int]:
    """Read a digit string or a number word listed in the lexicon."""
    token = (token or "").strip().lower()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    return WORD_NUMBERS.get(token)


def first_match(text: str, patterns: Sequence[Tuple[str, str]]) -> Tuple[Optional[str], Optional[str]]:
    """Return the first rule label that matches, in rule order, and the matched wording."""
    for label, pattern in patterns:
        found = compile_pattern(pattern).search(text)
        if found:
            return label, found.group(0)
    return None, None


def all_matches(text: str, patterns: Sequence[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
    """Return every distinct rule label that matches, in rule order, with its wording."""
    labels: List[str] = []
    wording: List[str] = []
    for label, pattern in patterns:
        if label in labels:
            continue
        found = compile_pattern(pattern).search(text)
        if found:
            labels.append(label)
            wording.append(found.group(0))
    return labels, wording


__all__ = [
    "all_matches",
    "clamp",
    "clean_space",
    "dedupe_keep_order",
    "first_match",
    "normalize_prompt",
    "num_from_token",
    "plain_punctuation",
    "safe_float",
]
