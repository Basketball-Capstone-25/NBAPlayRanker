"""
Basketball extraction rules for the NLP parser.

The rules (label, regex), clock and score patterns and display labels are
defined in nlp_lexicon.json. This module applies them without spaCy, so the
parser, the context recommender and the explainer read text the same way.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

try:
    from .nlp_lexicon import DEFENSE_STYLE_LABELS, PLAY_FAMILY_LABELS, WORD_NUMBERS, compile_pattern, message, rules, section  # type: ignore
    from .nlp_text_utils import all_matches, first_match, num_from_token  # type: ignore
except Exception:  # pragma: no cover
    from nlp_lexicon import DEFENSE_STYLE_LABELS, PLAY_FAMILY_LABELS, WORD_NUMBERS, compile_pattern, message, rules, section
    from nlp_text_utils import all_matches, first_match, num_from_token


NEED_PATTERNS: List[Tuple[str, str]] = rules("need")
SPECIAL_SITUATION_PATTERNS: List[Tuple[str, str]] = rules("special_situation")
DEFENSE_PATTERNS: List[Tuple[str, str]] = rules("defense_style")
PACE_PATTERNS: List[Tuple[str, str]] = rules("pace")
PLAY_FAMILY_PATTERNS: List[Tuple[str, str]] = rules("play_family")

_PERIOD = section("period")
_CLOCK = section("game_clock")
_SHOT_CLOCK = section("shot_clock")
_MARGIN = section("score_margin")
_ORDINAL_RE = compile_pattern(r"\b(" + "|".join(re.escape(o) for o in _PERIOD["ordinals"]) + r")\b")


def _search(pattern: str, text: str) -> Optional["re.Match[str]"]:
    return compile_pattern(pattern).search(text)


def _seconds_from_word(token: str) -> Optional[int]:
    return num_from_token(token) or None


def parse_period(text: str) -> Tuple[Optional[int], Optional[str]]:
    """Recognize regulation and overtime periods and return the phrase that identified the period."""
    for period, pattern in _PERIOD["patterns"]:
        m = _search(pattern, text)
        if m:
            return int(period), m.group(0)

    m = _ORDINAL_RE.search(text)
    if m:
        return int(_PERIOD["ordinals"][m.group(1)]), m.group(0)

    return None, None


def parse_time_remaining_seconds(text: str) -> Tuple[Optional[float], Optional[str]]:
    """Convert game-clock wording to seconds and retain the matched phrase for review."""
    for key in ("mm_ss", "minutes_and_seconds"):
        m = _search(_CLOCK[key], text)
        if m:
            minutes, seconds = int(m.group(1)), int(m.group(2))
            if 0 <= seconds < 60:
                return float(minutes * 60 + seconds), m.group(0)

    m = _search(_CLOCK["seconds"], text)
    if m and 0 <= int(m.group("s")) <= int(_CLOCK["max_seconds_text"]):
        return float(int(m.group("s"))), m.group(0)

    m = _search(_CLOCK["minutes"], text)
    if m and 0 <= int(m.group("m")) <= int(_CLOCK["max_minutes_text"]):
        return float(int(m.group("m")) * 60), m.group(0)

    m = _search(_CLOCK["under_minutes"], text)
    if m:
        minutes = num_from_token(m.group("m"))
        if minutes is not None and 0 <= minutes <= int(_CLOCK["max_minutes_text"]):
            return float(minutes * 60 - 1), m.group(0)

    m = _search(_CLOCK["last_seconds"], text)
    if m:
        seconds = _seconds_from_word(m.group("s"))
        if seconds is not None:
            return float(seconds), m.group(0)

    m = _search(_CLOCK["less_than_seconds"], text)
    if m:
        seconds = _seconds_from_word(m.group("s"))
        if seconds is not None:
            return float(max(1, seconds - 1)), m.group(0)

    for pattern, seconds in _CLOCK["phrases"]:
        m = _search(pattern, text)
        if m:
            return float(seconds), m.group(0)

    return None, None


def parse_shot_clock_seconds(text: str) -> Tuple[Optional[float], Optional[str]]:
    """Read a shot-clock value separately from the time remaining in the period."""
    for pattern in _SHOT_CLOCK["patterns"]:
        m = _search(pattern, text)
        if m:
            seconds = int(m.group("s"))
            if 0 <= seconds <= int(_SHOT_CLOCK["max"]):
                return float(seconds), m.group(0)

    for pattern, seconds in _SHOT_CLOCK["phrases"]:
        m = _search(pattern, text)
        if m:
            return float(seconds), m.group(0)

    return None, None


def parse_score_margin(text: str) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """Read the score from our team’s perspective and flag wording that leaves the margin uncertain."""
    m = _search(_MARGIN["tied"], text)
    if m:
        return 0.0, m.group(0), None

    for key, sign in (("down", -1.0), ("up", 1.0)):
        m = _search(_MARGIN[key], text)
        if m:
            n = num_from_token(m.group("n"))
            if n is not None:
                return sign * abs(float(n)), m.group(0), None

    bucket = float(_MARGIN["bucket_points"])
    for key, sign in (("down_bucket", -1.0), ("up_bucket", 1.0)):
        m = _search(_MARGIN[key], text)
        if m:
            return sign * bucket, m.group(0), None

    one_score = float(_MARGIN["one_score_points"])
    for key, sign in (("down_one_score", -1.0), ("up_one_score", 1.0)):
        m = _search(_MARGIN[key], text)
        if m:
            return sign * one_score, m.group(0), message("parser", "one_score_note")

    m = _search(_MARGIN["score_pair"], text)
    if m and _search(_MARGIN["score_pair_perspective"], text):
        return float(int(m.group("our")) - int(m.group("opp"))), m.group(0), None

    m = _search(_MARGIN["possession_game"], text)
    if m:
        return None, m.group(0), message("parser", "possession_game_note", phrase=m.group(0))

    return None, None, None


def extract_play_families(text: str) -> Tuple[List[str], List[str]]:
    """Pair each distinct play family in the prompt with the phrase that identified it."""
    return all_matches(text, PLAY_FAMILY_PATTERNS)


def family_label(family: str) -> str:
    """Format a play-family code for display, including codes outside the vocabulary."""
    return PLAY_FAMILY_LABELS.get(family, family.replace("_", " "))


def defense_label(defense_style: str) -> str:
    """Translate a coverage code into the basketball wording shown to coaches."""
    return DEFENSE_STYLE_LABELS.get(defense_style, defense_style.replace("_", " "))


__all__ = [
    "DEFENSE_PATTERNS",
    "NEED_PATTERNS",
    "PACE_PATTERNS",
    "PLAY_FAMILY_LABELS",
    "PLAY_FAMILY_PATTERNS",
    "SPECIAL_SITUATION_PATTERNS",
    "WORD_NUMBERS",
    "defense_label",
    "extract_play_families",
    "family_label",
    "first_match",
    "num_from_token",
    "parse_period",
    "parse_score_margin",
    "parse_shot_clock_seconds",
    "parse_time_remaining_seconds",
]
