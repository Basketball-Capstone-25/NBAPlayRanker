"""The NLP vocabulary, rules and tuning values live in one lexicon file (SCRUM-1025)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from infrastructure.external_integrations import nlp_lexicon as lexicon  # noqa: E402
from infrastructure.external_integrations.nlp_parser import parse_game_context  # noqa: E402
from infrastructure.external_integrations.nlp_synonyms import (  # noqa: E402
    canonicalize_term,
    normalize_basketball_text,
)

NLP_DIR = BACKEND_DIR / "infrastructure" / "external_integrations"
ENTITY_LABELS = {"NEED", "SPECIAL_SITUATION", "DEFENSE_STYLE", "PACE_INTENT", "PLAY_FAMILY"}


def test_every_rule_pattern_compiles():
    for name in lexicon.section("rules"):
        for label, pattern in lexicon.rules(name):
            assert label
            re.compile(pattern)
    for pattern in lexicon.section("shot_clock")["patterns"]:
        re.compile(pattern)
    for period, pattern in lexicon.section("period")["patterns"]:
        assert 1 <= int(period) <= 5
        re.compile(pattern)


def test_vocabulary_labels_are_known_and_synonyms_are_unique():
    owner = {}
    for canonical, entry in lexicon.LEXICON["vocabulary"].items():
        assert entry["label"] in ENTITY_LABELS, canonical
        for synonym in entry["synonyms"]:
            assert synonym not in owner, f"'{synonym}' is listed under {owner.get(synonym)} and {canonical}"
            owner[synonym] = canonical


def test_every_synonym_resolves_to_its_canonical_term():
    for canonical, synonyms in lexicon.CANONICAL_SYNONYMS.items():
        assert canonicalize_term(canonical) == canonical
        for synonym in synonyms:
            assert canonicalize_term(synonym) == canonical, synonym


def test_need_priority_and_labels_cover_the_same_needs():
    assert set(lexicon.NEED_PRIORITY) == set(lexicon.NEED_KEYS)
    for label, _pattern in lexicon.rules("need"):
        assert label in lexicon.NEED_LABELS


def test_messages_fill_their_placeholders():
    text = lexicon.message("parser", "possession_game_note", phrase="one possession game")
    assert "one possession game" in text and "{" not in text


@pytest.mark.parametrize("module", [
    "nlp_parser.py", "nlp_pipeline.py", "nlp_reasoning.py", "nlp_synonyms.py", "nlp_taxonomy.py",
])
def test_nlp_modules_hold_no_inline_patterns(module):
    source = (NLP_DIR / module).read_text(encoding="utf-8")
    assert not re.search(r're\.compile\(\s*r?"\\b', source), f"{module} still defines a word pattern inline"


def test_pipeline_and_parser_share_one_vocabulary():
    # The pipeline used to carry a shorter copy of the synonyms, so this phrase was half rewritten.
    assert normalize_basketball_text("ATO, need a clean 3.") == "after_timeout, need3."


def test_under_our_basket_is_an_inbounds_play_not_under_coverage():
    context = parse_game_context("under our basket, down 2 with 0:05 left in Q4").context
    assert context["blob"] is True
    assert context["defense_style"] is None


def test_lexicon_threshold_changes_reach_the_parser(monkeypatch):
    from infrastructure.external_integrations import nlp_reasoning

    prompt = "Q4 up 3 with 1:20 left"
    assert parse_game_context(prompt).context["protect_lead"] is True
    monkeypatch.setitem(nlp_reasoning._SITUATION, "protect_lead_seconds", 60)
    assert parse_game_context(prompt).context["protect_lead"] is False


def test_context_recommender_reads_text_hints_with_the_same_rules():
    from domain.context_ml_recommendation import ml_context_recommender as recommender

    assert recommender._parse_margin_hint("down a bucket") == -2.0
    assert recommender._parse_period_hint("in the fourth") == 4
    assert recommender._parse_time_hint("1:30 left") == 90.0
    assert recommender.validate_context_guardrails()["status"] == "ok"
