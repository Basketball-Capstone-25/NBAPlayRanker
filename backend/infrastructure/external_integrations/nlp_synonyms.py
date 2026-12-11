"""
Basketball vocabulary helpers for the NLP layer.

The vocabulary itself (canonical terms, their synonyms and entity labels) lives in
nlp_lexicon.json. This module turns it into lookups that:
- resolve any known alias to one canonical term,
- rewrite coaching phrases to canonical terms before matching,
- optionally add general WordNet synonyms when the NLTK corpus is installed.

It is import-safe: without WordNet, the basketball vocabulary still works.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

import nltk

try:
    from nltk.corpus import wordnet as wn
except Exception:  # pragma: no cover
    wn = None  # type: ignore

try:
    from .nlp_lexicon import CANONICAL_SYNONYMS, LEXICON_VERSION, TERM_ENTITY_LABELS  # type: ignore
    from .nlp_text_utils import clean_space, dedupe_keep_order, normalize_prompt  # type: ignore
except Exception:  # pragma: no cover
    from nlp_lexicon import CANONICAL_SYNONYMS, LEXICON_VERSION, TERM_ENTITY_LABELS
    from nlp_text_utils import clean_space, dedupe_keep_order, normalize_prompt


SYNONYMS_VERSION = LEXICON_VERSION

# Flat lookup so any known alias resolves to one canonical term.
CANONICAL_LOOKUP: Dict[str, str] = {}
for _canonical, _variants in CANONICAL_SYNONYMS.items():
    CANONICAL_LOOKUP[_canonical] = _canonical
    for _variant in _variants:
        CANONICAL_LOOKUP[_variant.lower()] = _canonical


def normalize_lookup_key(text: str) -> str:
    """Normalize a fragment for dictionary lookup."""
    return normalize_prompt(text)


def canonicalize_term(term: str) -> str:
    """Resolve a raw term or phrase to its canonical basketball concept if known."""
    key = normalize_lookup_key(term)
    return CANONICAL_LOOKUP.get(key, key)


def get_term_label(term: str) -> Optional[str]:
    """Return the entity label for a term if it maps to a known concept."""
    return TERM_ENTITY_LABELS.get(canonicalize_term(term))


def get_custom_synonyms(term: str) -> List[str]:
    """Return the canonical term followed by its basketball synonyms."""
    canonical = canonicalize_term(term)
    return dedupe_keep_order([canonical, *CANONICAL_SYNONYMS.get(canonical, ())])


# ---------------------------------------------------------------------
# Optional NLTK / WordNet support
# ---------------------------------------------------------------------

def wordnet_available() -> bool:
    """Check whether the NLTK WordNet corpus can be used in this process."""
    if wn is None:
        return False
    try:
        wn.ensure_loaded()
        return True
    except Exception:
        return False


def get_wordnet_synonyms(term: str) -> List[str]:
    """Return general-language WordNet synonyms, or an empty list without the corpus."""
    if not wordnet_available():
        return []

    synonyms: Set[str] = set()
    try:
        for synset in wn.synsets(normalize_lookup_key(term)):
            for lemma in synset.lemma_names():
                candidate = lemma.replace("_", " ").lower().strip()
                if candidate:
                    synonyms.add(candidate)
    except Exception:
        return []
    return sorted(synonyms)


def expand_synonyms(term: str, include_wordnet: bool = True) -> List[str]:
    """Return the canonical term, its basketball synonyms and, optionally, WordNet synonyms."""
    custom = get_custom_synonyms(term)
    if not include_wordnet:
        return custom
    return dedupe_keep_order([*custom, *get_wordnet_synonyms(term)])


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------

def build_replacement_pairs() -> List[Tuple[str, str]]:
    """Build alias -> canonical pairs, longest alias first so phrases win over their parts."""
    pairs: List[Tuple[str, str]] = []
    for canonical, variants in CANONICAL_SYNONYMS.items():
        for variant in variants:
            pairs.append((normalize_lookup_key(variant), canonical))
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return pairs


REPLACEMENT_PAIRS = build_replacement_pairs()
_REPLACEMENT_RES = [
    (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)"), canonical) for alias, canonical in REPLACEMENT_PAIRS
]


def normalize_basketball_text(text: str) -> str:
    """Lowercase a prompt and rewrite known coaching phrases to canonical terms.

    Example: "ATO, down 3, need a clean 3" becomes "after_timeout, down 3, need3".
    Punctuation is kept so clock and score formats stay readable.
    """
    normalized = normalize_prompt(text, drop_list_punctuation=False)
    for pattern, canonical in _REPLACEMENT_RES:
        normalized = pattern.sub(canonical, normalized)
    return clean_space(normalized)


def synonyms_health() -> Dict[str, object]:
    """Report the vocabulary version and whether optional WordNet lookups are available."""
    return {
        "status": "ok",
        "synonyms_version": SYNONYMS_VERSION,
        "canonical_term_count": len(CANONICAL_SYNONYMS),
        "alias_count": sum(len(v) for v in CANONICAL_SYNONYMS.values()),
        "wordnet_available": wordnet_available(),
        "nltk_version": getattr(nltk, "__version__", None),
    }


__all__ = [
    "SYNONYMS_VERSION",
    "CANONICAL_SYNONYMS",
    "TERM_ENTITY_LABELS",
    "CANONICAL_LOOKUP",
    "REPLACEMENT_PAIRS",
    "normalize_lookup_key",
    "canonicalize_term",
    "get_term_label",
    "get_custom_synonyms",
    "get_wordnet_synonyms",
    "expand_synonyms",
    "normalize_basketball_text",
    "synonyms_health",
    "wordnet_available",
]
