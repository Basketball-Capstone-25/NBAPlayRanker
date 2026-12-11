"""
spaCy-first + NLTK-supported basketball NLP utilities.

Goals:
- Give the project a real NLP layer built on established Python NLP packages.
- Keep the implementation deterministic and explainable for defense/demo use.
- Normalize coaching prompts, tokenize text, extract basketball phrases/entities,
  and surface structured hints that the parser/recommender can consume.

Notes:
- The basketball vocabulary and the clock, score and period patterns come from
  nlp_lexicon.json (through nlp_synonyms and nlp_lexicon), so this module holds
  no word lists of its own.
- This module is intentionally import-safe. If the spaCy English model is not
  installed, it falls back to `spacy.blank("en")` so the backend still runs.
- NLTK WordNet is optional. If the corpus is unavailable, synonym expansion
  gracefully falls back to the custom basketball synonym map.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import nltk
from nltk.stem import PorterStemmer

import spacy
from spacy.language import Language
from spacy.matcher import PhraseMatcher
from spacy.pipeline import EntityRuler
from spacy.tokens import Doc

try:
    from .nlp_lexicon import SPACY_MODEL, compile_pattern, section  # type: ignore
    from .nlp_synonyms import (  # type: ignore
        CANONICAL_SYNONYMS,
        TERM_ENTITY_LABELS as ENTITY_LABELS,
        canonicalize_term,
        expand_synonyms,
        normalize_basketball_text,
        wordnet_available,
    )
    from .nlp_text_utils import dedupe_keep_order, num_from_token  # type: ignore
except Exception:  # pragma: no cover
    from nlp_lexicon import SPACY_MODEL, compile_pattern, section
    from nlp_synonyms import (
        CANONICAL_SYNONYMS,
        TERM_ENTITY_LABELS as ENTITY_LABELS,
        canonicalize_term,
        expand_synonyms,
        normalize_basketball_text,
        wordnet_available,
    )
    from nlp_text_utils import dedupe_keep_order, num_from_token


STEMMER = PorterStemmer()
PIPELINE_VERSION = "1.0.0"
DEFAULT_SPACY_MODEL = SPACY_MODEL

# Clock, score and period patterns shared with the parser (see nlp_lexicon.json).
_PERIOD_RULES: List[Tuple[int, str]] = [(int(p), str(rx)) for p, rx in section("period")["patterns"]]
_TIME_MMSS_RE = compile_pattern(section("game_clock")["mm_ss"])
_SHOT_CLOCK_RES = [compile_pattern(rx) for rx in section("shot_clock")["patterns"]]
_SHOT_CLOCK_MAX = int(section("shot_clock")["max"])
_MARGIN_DOWN_RE = compile_pattern(section("score_margin")["down"])
_MARGIN_UP_RE = compile_pattern(section("score_margin")["up"])
_SCORE_PAIR_RE = compile_pattern(section("score_margin")["score_pair"])

# ---------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class NLPTokenInfo:
    """Keep each token’s original spelling, lemma and stem for inspecting a parsed prompt."""
    text: str
    lemma: str
    stem: str
    is_stop: bool
    is_alpha: bool


@dataclass(frozen=True)
class NLPEntityInfo:
    """Record which extractor recognized a basketball term and where it appears in the normalized text."""
    label: str
    text: str
    canonical: Optional[str]
    start_char: int
    end_char: int
    source: str


@dataclass(frozen=True)
class NLPPipelineResult:
    """Bundle the normalized prompt, detected phrases and context hints passed to the game parser."""
    raw_text: str
    normalized_text: str
    tokens: List[NLPTokenInfo] = field(default_factory=list)
    entities: List[NLPEntityInfo] = field(default_factory=list)
    phrase_matches: Dict[str, List[str]] = field(default_factory=dict)
    context_hints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert the nested token and entity records into plain dictionaries for callers."""
        return asdict(self)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _build_entity_patterns() -> List[Dict[str, Any]]:
    patterns: List[Dict[str, Any]] = []
    for canonical, label in ENTITY_LABELS.items():
        patterns.append(
            {
                "label": label,
                "pattern": [{"LOWER": part} for part in canonical.split()],
                "id": canonical,
            }
        )
    return patterns


# ---------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------

class BasketballNLPPipeline:
    """Keep spaCy’s language pipeline and basketball phrase matcher together for reuse across prompts."""
    def __init__(self, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        """Load the language pipeline and register the basketball phrases used by the matcher."""
        self.model_name = model_name
        self._nlp = self._build_nlp(model_name)
        self._phrase_matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        self._register_phrase_patterns()

    def _build_nlp(self, model_name: str) -> Language:
        model_loaded = model_name
        try:
            nlp = spacy.load(model_name, exclude=["ner"])
        except Exception:
            nlp = spacy.blank("en")
            model_loaded = "spacy.blank('en')"

        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")

        if "entity_ruler" not in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": False})
        else:
            ruler = nlp.get_pipe("entity_ruler")

        if isinstance(ruler, EntityRuler):
            if not ruler.patterns:
                ruler.add_patterns(_build_entity_patterns())

        nlp.meta["basketball_pipeline_version"] = PIPELINE_VERSION
        nlp.meta["basketball_loaded_model"] = model_loaded
        return nlp

    def _register_phrase_patterns(self) -> None:
        for canonical, label in ENTITY_LABELS.items():
            phrase_doc = self._nlp.make_doc(canonical.replace("_", " "))
            self._phrase_matcher.add(label, [phrase_doc])
            for synonym in CANONICAL_SYNONYMS.get(canonical, ()):
                phrase_doc = self._nlp.make_doc(synonym)
                self._phrase_matcher.add(label, [phrase_doc])

    def _collect_phrase_matches(self, doc: Doc) -> Dict[str, List[str]]:
        matches = self._phrase_matcher(doc)
        grouped: Dict[str, List[str]] = {}
        for match_id, start, end in matches:
            label = self._nlp.vocab.strings[match_id]
            grouped.setdefault(label, []).append(doc[start:end].text)
        return {k: dedupe_keep_order(v) for k, v in grouped.items()}

    def _collect_entities(self, doc: Doc, normalized_text: str) -> List[NLPEntityInfo]:
        entities: List[NLPEntityInfo] = []
        seen: Set[Tuple[str, int, int, str]] = set()

        def _push(label: str, text: str, start: int, end: int, canonical: Optional[str], source: str) -> None:
            key = (label, start, end, source)
            if key in seen:
                return
            entities.append(
                NLPEntityInfo(
                    label=label,
                    text=text,
                    canonical=canonical,
                    start_char=int(start),
                    end_char=int(end),
                    source=source,
                )
            )
            seen.add(key)

        for ent in doc.ents:
            canonical = ent.ent_id_ or canonicalize_term(ent.text)
            _push(ent.label_, ent.text, ent.start_char, ent.end_char, canonical, "spacy_entity_ruler")

        # Supplemental numeric + temporal extraction stays deterministic and transparent.
        for period_value, pattern in _PERIOD_RULES:
            m = compile_pattern(pattern).search(normalized_text)
            if m:
                _push("PERIOD", m.group(0), m.start(), m.end(), str(period_value), "regex_support")
                break

        m = _TIME_MMSS_RE.search(normalized_text)
        if m:
            mm = int(m.group("mm"))
            ss = int(m.group("ss"))
            if 0 <= ss < 60:
                total_seconds = mm * 60 + ss
                _push("GAME_CLOCK", m.group(0), m.start(), m.end(), str(total_seconds), "regex_support")

        for shot_clock_re in _SHOT_CLOCK_RES:
            m = shot_clock_re.search(normalized_text)
            if m and 0 <= int(m.group("s")) <= _SHOT_CLOCK_MAX:
                _push("SHOT_CLOCK", m.group(0), m.start(), m.end(), str(int(m.group("s"))), "regex_support")
                break

        m = _MARGIN_DOWN_RE.search(normalized_text)
        if m:
            n = num_from_token(m.group("n"))
            if n is not None:
                _push("SCORE_MARGIN", m.group(0), m.start(), m.end(), str(-abs(n)), "regex_support")
        else:
            m = _MARGIN_UP_RE.search(normalized_text)
            if m:
                n = num_from_token(m.group("n"))
                if n is not None:
                    _push("SCORE_MARGIN", m.group(0), m.start(), m.end(), str(abs(n)), "regex_support")

        m = _SCORE_PAIR_RE.search(normalized_text)
        if m:
            our = int(m.group("our"))
            opp = int(m.group("opp"))
            _push("SCORE_STATE", m.group(0), m.start(), m.end(), f"{our}-{opp}", "regex_support")

        # Phrase matcher can surface extra domain mentions that the ruler may not catch.
        for label, phrases in self._collect_phrase_matches(doc).items():
            for phrase in phrases:
                canonical = canonicalize_term(phrase)
                start = normalized_text.find(phrase.lower())
                end = start + len(phrase) if start >= 0 else 0
                _push(label, phrase, max(0, start), max(0, end), canonical, "spacy_phrase_matcher")

        entities.sort(key=lambda item: (item.start_char, item.end_char, item.label, item.source))
        return entities

    def _build_context_hints(self, entities: Sequence[NLPEntityInfo]) -> Dict[str, Any]:
        hints: Dict[str, Any] = {
            "needs": [],
            "defense_styles": [],
            "special_situations": [],
            "play_families": [],
            "pace_intents": [],
            "period": None,
            "time_remaining": None,
            "shot_clock": None,
            "score_margin": None,
            "score_state": None,
        }

        for ent in entities:
            value = ent.canonical or ent.text
            if ent.label == "NEED":
                hints["needs"].append(value)
            elif ent.label == "DEFENSE_STYLE":
                hints["defense_styles"].append(value)
            elif ent.label == "SPECIAL_SITUATION":
                hints["special_situations"].append(value)
            elif ent.label == "PLAY_FAMILY":
                hints["play_families"].append(value)
            elif ent.label == "PACE_INTENT":
                hints["pace_intents"].append(value)
            elif ent.label == "PERIOD" and hints["period"] is None:
                try:
                    hints["period"] = int(value)
                except Exception:
                    hints["period"] = value
            elif ent.label == "GAME_CLOCK" and hints["time_remaining"] is None:
                try:
                    hints["time_remaining"] = float(value)
                except Exception:
                    hints["time_remaining"] = value
            elif ent.label == "SHOT_CLOCK" and hints["shot_clock"] is None:
                try:
                    hints["shot_clock"] = float(value)
                except Exception:
                    hints["shot_clock"] = value
            elif ent.label == "SCORE_MARGIN" and hints["score_margin"] is None:
                try:
                    hints["score_margin"] = float(value)
                except Exception:
                    hints["score_margin"] = value
            elif ent.label == "SCORE_STATE" and hints["score_state"] is None:
                hints["score_state"] = value

        for key in ("needs", "defense_styles", "special_situations", "play_families", "pace_intents"):
            hints[key] = dedupe_keep_order([str(v) for v in hints[key]])

        # Convenience booleans for downstream parser/recommender wiring.
        for need in hints["needs"]:
            hints[need] = True
        for special in hints["special_situations"]:
            hints[special] = True
        for style in hints["defense_styles"]:
            hints[f"vs_{style}"] = True
        for family in hints["play_families"]:
            hints.setdefault("preferred_play_families", []).append(family)
        hints["preferred_play_families"] = dedupe_keep_order(hints.get("preferred_play_families", []))

        return hints

    def parse(self, text: str) -> NLPPipelineResult:
        """Keep the raw prompt alongside matches and context hints extracted from its normalized wording."""
        raw_text = text or ""
        normalized_text = normalize_basketball_text(raw_text)
        doc = self._nlp(normalized_text)

        tokens: List[NLPTokenInfo] = []
        for token in doc:
            lemma = token.lemma_ if token.lemma_ else token.text.lower()
            tokens.append(
                NLPTokenInfo(
                    text=token.text,
                    lemma=lemma,
                    stem=STEMMER.stem(token.text.lower()),
                    is_stop=bool(token.is_stop),
                    is_alpha=bool(token.is_alpha),
                )
            )

        entities = self._collect_entities(doc, normalized_text)
        phrase_matches = self._collect_phrase_matches(doc)
        context_hints = self._build_context_hints(entities)

        metadata = {
            "pipeline_version": PIPELINE_VERSION,
            "spacy_model_requested": self.model_name,
            "spacy_model_loaded": self._nlp.meta.get("basketball_loaded_model", self.model_name),
            "spacy_pipe_names": list(self._nlp.pipe_names),
            "nltk_version": getattr(nltk, "__version__", None),
            "wordnet_available": wordnet_available(),
            "token_count": len(tokens),
            "sentence_count": sum(1 for _ in doc.sents),
        }

        return NLPPipelineResult(
            raw_text=raw_text,
            normalized_text=normalized_text,
            tokens=tokens,
            entities=entities,
            phrase_matches=phrase_matches,
            context_hints=context_hints,
            metadata=metadata,
        )

    def health(self) -> Dict[str, Any]:
        """Show which model actually loaded and whether WordNet is available in this process."""
        return {
            "status": "ok",
            "pipeline_version": PIPELINE_VERSION,
            "spacy_model_requested": self.model_name,
            "spacy_model_loaded": self._nlp.meta.get("basketball_loaded_model", self.model_name),
            "spacy_pipe_names": list(self._nlp.pipe_names),
            "nltk_version": getattr(nltk, "__version__", None),
            "wordnet_available": wordnet_available(),
        }


# ---------------------------------------------------------------------
# Shared singleton helpers
# ---------------------------------------------------------------------

_PIPELINE_SINGLETON: Optional[BasketballNLPPipeline] = None


def get_nlp_pipeline() -> BasketballNLPPipeline:
    """Create the language pipeline on first use and reuse it for later prompts."""
    global _PIPELINE_SINGLETON
    if _PIPELINE_SINGLETON is None:
        _PIPELINE_SINGLETON = BasketballNLPPipeline()
    return _PIPELINE_SINGLETON


def analyze_basketball_text(text: str) -> NLPPipelineResult:
    """Analyze a single prompt using the shared basketball pipeline."""
    return get_nlp_pipeline().parse(text)


def pipeline_health() -> Dict[str, Any]:
    """Report the active language model, pipeline components and optional vocabulary support."""
    return get_nlp_pipeline().health()


__all__ = [
    "BasketballNLPPipeline",
    "NLPTokenInfo",
    "NLPEntityInfo",
    "NLPPipelineResult",
    "PIPELINE_VERSION",
    "DEFAULT_SPACY_MODEL",
    "CANONICAL_SYNONYMS",
    "canonicalize_term",
    "expand_synonyms",
    "normalize_basketball_text",
    "get_nlp_pipeline",
    "analyze_basketball_text",
    "pipeline_health",
]