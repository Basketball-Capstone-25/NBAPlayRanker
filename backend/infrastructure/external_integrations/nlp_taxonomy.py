"""
Basketball extraction rules for the NLP parser.

The rules (label, regex) and display labels are defined in nlp_lexicon.json.
This module exposes them in rule order and provides the small lookups the
parser and explainer share.
"""

from __future__ import annotations

from typing import List, Tuple

try:
    from .nlp_lexicon import DEFENSE_STYLE_LABELS, PLAY_FAMILY_LABELS, WORD_NUMBERS, rules  # type: ignore
    from .nlp_text_utils import all_matches, first_match, num_from_token  # type: ignore
except Exception:  # pragma: no cover
    from nlp_lexicon import DEFENSE_STYLE_LABELS, PLAY_FAMILY_LABELS, WORD_NUMBERS, rules
    from nlp_text_utils import all_matches, first_match, num_from_token


NEED_PATTERNS: List[Tuple[str, str]] = rules("need")
SPECIAL_SITUATION_PATTERNS: List[Tuple[str, str]] = rules("special_situation")
DEFENSE_PATTERNS: List[Tuple[str, str]] = rules("defense_style")
PACE_PATTERNS: List[Tuple[str, str]] = rules("pace")
PLAY_FAMILY_PATTERNS: List[Tuple[str, str]] = rules("play_family")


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
]
