"""
Loader for the basketball NLP lexicon (nlp_lexicon.json).

Every term, extraction pattern, threshold and message used by the NLP layer is
kept in nlp_lexicon.json. This module reads that file once and exposes ready to
use views of it, so the parser, pipeline and explainer modules contain logic only.
To teach the parser a new phrase or tune a threshold, edit the JSON file.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Pattern, Tuple

LEXICON_PATH = Path(__file__).with_name("nlp_lexicon.json")


@lru_cache(maxsize=1)
def load_lexicon() -> Dict[str, Any]:
    """Read the lexicon file once per process."""
    with LEXICON_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=None)
def compile_pattern(pattern: str) -> Pattern[str]:
    """Compile a lexicon pattern once and reuse it."""
    return re.compile(pattern)


def section(name: str) -> Dict[str, Any]:
    """Return one top-level section of the lexicon, such as "parser" or "situation"."""
    return load_lexicon()[name]


def rules(name: str) -> List[Tuple[str, str]]:
    """Return the ordered (label, pattern) extraction rules for one concept."""
    return [(str(label), str(pattern)) for label, pattern in section("rules")[name]]


def message(group: str, key: str, **values: Any) -> str:
    """Return a user-facing message, filling any {placeholders} from values."""
    text = str(section("messages")[group][key])
    return text.format(**values) if values else text


LEXICON = load_lexicon()
LEXICON_VERSION: str = str(LEXICON["version"])
SPACY_MODEL: str = str(LEXICON["spacy_model"])
WORD_NUMBERS: Dict[str, int] = {str(k): int(v) for k, v in LEXICON["word_numbers"].items()}

# Canonical term -> its synonyms, and canonical term -> entity label.
CANONICAL_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    canonical: tuple(entry["synonyms"]) for canonical, entry in LEXICON["vocabulary"].items()
}
TERM_ENTITY_LABELS: Dict[str, str] = {
    canonical: str(entry["label"]) for canonical, entry in LEXICON["vocabulary"].items()
}

# Display labels for each kind of code.
NEED_LABELS: Dict[str, str] = dict(LEXICON["labels"]["need"])
SPECIAL_SITUATION_LABELS: Dict[str, str] = dict(LEXICON["labels"]["special_situation"])
DEFENSE_STYLE_LABELS: Dict[str, str] = dict(LEXICON["labels"]["defense_style"])
PACE_LABELS: Dict[str, str] = dict(LEXICON["labels"]["pace"])
PLAY_FAMILY_LABELS: Dict[str, str] = dict(LEXICON["labels"]["play_family"])

# Ordered keys, so flag checks run in a stable order.
NEED_KEYS: Tuple[str, ...] = tuple(NEED_LABELS)
SPECIAL_SITUATION_KEYS: Tuple[str, ...] = tuple(SPECIAL_SITUATION_LABELS)
NEED_PRIORITY: Tuple[str, ...] = tuple(LEXICON["need_priority"])
BROAD_DEFENSE_STYLES: Tuple[str, ...] = tuple(LEXICON["broad_defense_styles"])

PLAY_FAMILY_ALIASES: Dict[str, Tuple[str, ...]] = {
    family: tuple(aliases) for family, aliases in LEXICON["play_family_aliases"].items()
}
RANKER_PASSTHROUGH_KEYS: Tuple[str, ...] = tuple(LEXICON["ranker_passthrough_keys"])


__all__ = [
    "BROAD_DEFENSE_STYLES",
    "CANONICAL_SYNONYMS",
    "DEFENSE_STYLE_LABELS",
    "LEXICON",
    "LEXICON_PATH",
    "LEXICON_VERSION",
    "NEED_KEYS",
    "NEED_LABELS",
    "NEED_PRIORITY",
    "PACE_LABELS",
    "PLAY_FAMILY_ALIASES",
    "PLAY_FAMILY_LABELS",
    "RANKER_PASSTHROUGH_KEYS",
    "SPACY_MODEL",
    "SPECIAL_SITUATION_KEYS",
    "SPECIAL_SITUATION_LABELS",
    "TERM_ENTITY_LABELS",
    "WORD_NUMBERS",
    "compile_pattern",
    "load_lexicon",
    "message",
    "rules",
    "section",
]
