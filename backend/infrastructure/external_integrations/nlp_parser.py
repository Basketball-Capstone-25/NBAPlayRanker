"""
Hybrid basketball NLP parser.

What changed from the old version:
- Keeps the same public functions:
    - parse_game_context(...)
    - context_to_context_ml_params(...)
    - resolve_context_ml_params(...)
- Preserves the same main response shape for the frontend.
- Uses the new spaCy/NLTK pipeline as the primary extraction layer.
- Keeps deterministic regex/taxonomy parsing as a fallback for stability and
  backward compatibility.

Design goals:
1. Preserve current Gameplan/API behavior.
2. Stop relying on regex alone for heavy parsing.
3. Use real NLP outputs for normalization, phrase/entity extraction, and context hints.
4. Keep everything deterministic, inspectable, and defendable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .nlp_pipeline import analyze_basketball_text  # type: ignore
    from .nlp_synonyms import canonicalize_term  # type: ignore
    from .nlp_taxonomy import (  # type: ignore
        DEFENSE_PATTERNS,
        NEED_PATTERNS,
        PACE_PATTERNS,
        SPECIAL_SITUATION_PATTERNS,
        defense_label,
        extract_play_families,
        first_match,
        num_from_token,
    )
    from .nlp_reasoning import (  # type: ignore
        build_context_warning,
        context_objective_sentence,
        derive_context_flags,
        describe_context_brief,
    )
    from .nlp_lexicon import (  # type: ignore
        BROAD_DEFENSE_STYLES,
        NEED_PRIORITY,
        RANKER_PASSTHROUGH_KEYS,
        compile_pattern,
        message,
        section,
    )
    from .nlp_text_utils import all_matches, clamp, dedupe_keep_order, normalize_prompt, safe_float  # type: ignore
except Exception:  # pragma: no cover
    from nlp_pipeline import analyze_basketball_text
    from nlp_synonyms import canonicalize_term
    from nlp_taxonomy import (
        DEFENSE_PATTERNS,
        NEED_PATTERNS,
        PACE_PATTERNS,
        SPECIAL_SITUATION_PATTERNS,
        defense_label,
        extract_play_families,
        first_match,
        num_from_token,
    )
    from nlp_reasoning import (
        build_context_warning,
        context_objective_sentence,
        derive_context_flags,
        describe_context_brief,
    )
    from nlp_lexicon import (
        BROAD_DEFENSE_STYLES,
        NEED_PRIORITY,
        RANKER_PASSTHROUGH_KEYS,
        compile_pattern,
        message,
        section,
    )
    from nlp_text_utils import all_matches, clamp, dedupe_keep_order, normalize_prompt, safe_float


PARSER_VERSION = "3.0.0"

# Patterns, limits and weights come from nlp_lexicon.json.
_PERIOD = section("period")
_CLOCK = section("game_clock")
_SHOT_CLOCK = section("shot_clock")
_MARGIN = section("score_margin")
_LIMITS = section("parser")
_CONFIDENCE = _LIMITS["confidence"]
_OVERTIME = int(_PERIOD["overtime"])
_ORDINAL_RE = compile_pattern(r"\b(" + "|".join(re.escape(o) for o in _PERIOD["ordinals"]) + r")\b")


@dataclass(frozen=True)
class NLPParseResult:
    """Keep the interpreted game state alongside its matching phrases, confidence and clarification requests."""
    raw_text: str
    context: Dict[str, Any]
    confidence: float
    clarifying_questions: List[str] = field(default_factory=list)
    matches: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Include the extracted context and its explanation in the parser response."""
        return asdict(self)


def _coerce_int(value: Any, lo: Optional[int] = None, hi: Optional[int] = None) -> Optional[int]:
    try:
        n = int(value)
    except Exception:
        return None
    if lo is not None and n < lo:
        return None
    if hi is not None and n > hi:
        return None
    return n


def _merge_unique_strings(base: Sequence[str], extra: Sequence[str]) -> List[str]:
    merged = [str(x) for x in [*base, *extra] if str(x).strip()]
    return dedupe_keep_order(merged)


def _pick_first_match(strings: Sequence[str]) -> Optional[str]:
    for s in strings:
        if s and str(s).strip():
            return str(s)
    return None


def _parse_score_state_margin(score_state: Optional[str]) -> Optional[float]:
    if not score_state or "-" not in str(score_state):
        return None
    try:
        left, right = str(score_state).split("-", 1)
        return float(int(left) - int(right))
    except Exception:
        return None


def _entity_texts(result: Any, label: str, canonical: Optional[str] = None) -> List[str]:
    texts: List[str] = []
    if result is None:
        return texts

    for ent in getattr(result, "entities", []) or []:
        if getattr(ent, "label", None) != label:
            continue
        ent_canonical = getattr(ent, "canonical", None)
        if canonical is not None and ent_canonical != canonical:
            continue
        ent_text = getattr(ent, "text", None)
        if ent_text:
            texts.append(str(ent_text))
    return dedupe_keep_order(texts)


def _entity_text_map_by_canonical(result: Any, label: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if result is None:
        return out

    for ent in getattr(result, "entities", []) or []:
        if getattr(ent, "label", None) != label:
            continue
        ent_canonical = getattr(ent, "canonical", None)
        ent_text = getattr(ent, "text", None)
        if ent_canonical and ent_text and ent_canonical not in out:
            out[str(ent_canonical)] = str(ent_text)
    return out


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


def _parse_special_situations(text: str) -> Tuple[List[str], Dict[str, str]]:
    labels, wording = all_matches(text, SPECIAL_SITUATION_PATTERNS)
    return labels, dict(zip(labels, wording))


def _parse_need(text: str) -> Tuple[Optional[str], Optional[str], List[str], List[str]]:
    labels, matched_strings = all_matches(text, NEED_PATTERNS)
    primary = _select_primary_need(labels)
    primary_match = matched_strings[labels.index(primary)] if primary is not None else None
    return primary, primary_match, labels, matched_strings


def _select_primary_need(labels: Sequence[str]) -> Optional[str]:
    for label in NEED_PRIORITY:
        if label in labels:
            return label
    if labels:
        return str(labels[0])
    return None


def _parse_defense_style(text: str) -> Tuple[Optional[str], Optional[str]]:
    return first_match(text, DEFENSE_PATTERNS)


def _parse_pace(text: str) -> Tuple[Optional[str], Optional[str]]:
    return first_match(text, PACE_PATTERNS)


def _build_clarifying_questions(
    period: Optional[int],
    time_remaining: Optional[float],
    margin: Optional[float],
    shot_clock: Optional[float],
    ambiguity_note: Optional[str],
    defense_style: Optional[str],
    preferred_play_families: List[str],
) -> List[str]:
    questions: List[str] = []

    if period is None:
        questions.append(message("questions", "period"))

    if time_remaining is None:
        questions.append(message("questions", "time_remaining"))

    if margin is None:
        questions.append(message("questions", "margin"))

    if ambiguity_note:
        questions.append(ambiguity_note)

    if shot_clock is None and time_remaining is not None and time_remaining <= _LIMITS["late_clock_question_seconds"]:
        questions.append(message("questions", "shot_clock"))

    if defense_style is None and not preferred_play_families:
        questions.append(message("questions", "defense_or_family"))

    return dedupe_keep_order(questions)


def _score_confidence(
    explicit_core_hits: int,
    extras_found: int,
    defaults_used: int,
    ambiguity_penalty: float,
    vague_zone_penalty: float,
    pipeline_bonus: float,
) -> float:
    w = _CONFIDENCE
    base = min(w["base_cap"], explicit_core_hits * w["per_core_field"] + extras_found * w["per_extra"] + w["base"])
    base += pipeline_bonus
    base -= defaults_used * w["per_default"]
    base -= ambiguity_penalty
    base -= vague_zone_penalty
    return clamp(base, 0.0, w["max"])


def parse_game_context(text: str, defaults: Optional[Dict[str, Any]] = None) -> NLPParseResult:
    """Combine phrase matches, clock and score rules, and caller defaults into a game situation."""
    raw = text or ""
    defaults = defaults or {}

    basic_text = normalize_prompt(raw)

    pipeline_result = None
    pipeline_warning: Optional[str] = None
    try:
        pipeline_result = analyze_basketball_text(raw)
    except Exception as exc:
        pipeline_warning = message("parser", "pipeline_fallback", error=exc)

    pipeline_hints: Dict[str, Any] = {}
    normalized_text = basic_text

    if pipeline_result is not None:
        pipeline_hints = dict(getattr(pipeline_result, "context_hints", {}) or {})
        normalized_text = str(getattr(pipeline_result, "normalized_text", basic_text) or basic_text)

    # ------------------------------------------------------------------
    # Primary extraction: spaCy/NLTK pipeline outputs
    # ------------------------------------------------------------------
    period = _coerce_int(pipeline_hints.get("period"), 1, 5)
    time_remaining = safe_float(pipeline_hints.get("time_remaining"))
    shot_clock = safe_float(pipeline_hints.get("shot_clock"))
    margin = safe_float(pipeline_hints.get("score_margin"))
    if margin is None:
        margin = _parse_score_state_margin(pipeline_hints.get("score_state"))

    needs_from_pipeline = [
        canonicalize_term(x)
        for x in (pipeline_hints.get("needs") or [])
        if isinstance(x, str) and str(x).strip()
    ]
    defense_candidates = [
        canonicalize_term(x)
        for x in (pipeline_hints.get("defense_styles") or [])
        if isinstance(x, str) and str(x).strip()
    ]
    pace_candidates = [
        canonicalize_term(x)
        for x in (pipeline_hints.get("pace_intents") or [])
        if isinstance(x, str) and str(x).strip()
    ]
    special_situations = [
        canonicalize_term(x)
        for x in (pipeline_hints.get("special_situations") or [])
        if isinstance(x, str) and str(x).strip()
    ]
    preferred_play_families = [
        canonicalize_term(x)
        for x in (pipeline_hints.get("play_families") or [])
        if isinstance(x, str) and str(x).strip()
    ]

    need = _select_primary_need(needs_from_pipeline)
    defense_style = defense_candidates[0] if defense_candidates else None
    pace = pace_candidates[0] if pace_candidates else None

    # ------------------------------------------------------------------
    # Deterministic fallback layer for backward compatibility
    # ------------------------------------------------------------------
    fallback_period, m_period = parse_period(basic_text)
    fallback_time_remaining, m_time = parse_time_remaining_seconds(basic_text)
    fallback_shot_clock, m_shot_clock = parse_shot_clock_seconds(basic_text)
    fallback_margin, m_margin, ambiguity_note = parse_score_margin(basic_text)

    fallback_need, m_need, fallback_all_needs, all_need_matches = _parse_need(basic_text)
    fallback_defense_style, m_def = _parse_defense_style(basic_text)
    fallback_pace, m_pace = _parse_pace(basic_text)
    fallback_special_situations, special_matches = _parse_special_situations(basic_text)
    fallback_play_families, preferred_family_matches = extract_play_families(basic_text)

    if period is None:
        period = fallback_period
    if time_remaining is None:
        time_remaining = fallback_time_remaining
    if shot_clock is None:
        shot_clock = fallback_shot_clock
    if margin is None:
        margin = fallback_margin

    merged_needs = _merge_unique_strings(needs_from_pipeline, fallback_all_needs)
    need = need or fallback_need or _select_primary_need(merged_needs)
    defense_style = defense_style or fallback_defense_style
    pace = pace or fallback_pace
    special_situations = _merge_unique_strings(special_situations, fallback_special_situations)
    preferred_play_families = _merge_unique_strings(preferred_play_families, fallback_play_families)

    # ------------------------------------------------------------------
    # Defaults from UI / caller
    # ------------------------------------------------------------------
    warnings: List[str] = []
    used_defaults: List[str] = []

    if period is None and "period" in defaults:
        maybe_period = _coerce_int(defaults.get("period"), 1, 5)
        if maybe_period is not None:
            period = maybe_period
            used_defaults.append("period")

    if time_remaining is None and "time_remaining" in defaults:
        maybe_time = safe_float(defaults.get("time_remaining"))
        if maybe_time is not None:
            time_remaining = maybe_time
            used_defaults.append("time_remaining")

    if margin is None and "margin" in defaults:
        maybe_margin = safe_float(defaults.get("margin"))
        if maybe_margin is not None:
            margin = maybe_margin
            used_defaults.append("margin")

    if shot_clock is None and "shot_clock" in defaults:
        maybe_sc = safe_float(defaults.get("shot_clock"))
        if maybe_sc is not None:
            shot_clock = maybe_sc
            used_defaults.append("shot_clock")

    if defense_style is None and isinstance(defaults.get("defense_style"), str):
        maybe_defense = str(defaults.get("defense_style")).strip()
        if maybe_defense:
            defense_style = canonicalize_term(maybe_defense)
            used_defaults.append("defense_style")

    if pace is None and isinstance(defaults.get("pace"), str):
        maybe_pace = str(defaults.get("pace")).strip()
        if maybe_pace:
            pace = canonicalize_term(maybe_pace)
            used_defaults.append("pace")

    if isinstance(defaults.get("special_situations"), list):
        special_situations = _merge_unique_strings(
            special_situations,
            [canonicalize_term(str(x)) for x in defaults.get("special_situations") or []],
        )

    if isinstance(defaults.get("preferred_play_families"), list):
        preferred_play_families = _merge_unique_strings(
            preferred_play_families,
            [canonicalize_term(str(x)) for x in defaults.get("preferred_play_families") or []],
        )

    merged_needs = _merge_unique_strings(merged_needs, defaults.get("needs") or [])
    need = need or _select_primary_need(merged_needs)

    # ------------------------------------------------------------------
    # Final cleanup / clamping
    # ------------------------------------------------------------------
    if period is not None:
        period = int(clamp(float(period), 1, _OVERTIME))
    if time_remaining is not None:
        max_clock = float(_LIMITS["max_clock_overtime"] if period == _OVERTIME else _LIMITS["max_clock_regulation"])
        if float(time_remaining) > max_clock:
            warnings.append(message("parser", "clock_limited", seconds=int(max_clock)))
        time_remaining = clamp(float(time_remaining), 0.0, max_clock)
    if shot_clock is not None:
        shot_clock = clamp(float(shot_clock), 0.0, float(_LIMITS["max_shot_clock"]))
    if margin is not None:
        margin_limit = float(_LIMITS["max_abs_margin"])
        margin = float(clamp(float(margin), -margin_limit, margin_limit))

    if pipeline_warning:
        warnings.append(pipeline_warning)

    if used_defaults:
        warnings.append(message("parser", "used_defaults", fields=", ".join(dedupe_keep_order(used_defaults))))

    # ------------------------------------------------------------------
    # Match strings for explainability / frontend continuity
    # ------------------------------------------------------------------
    matches: Dict[str, str] = {}

    pipeline_period_match = _pick_first_match(_entity_texts(pipeline_result, "PERIOD"))
    pipeline_time_match = _pick_first_match(_entity_texts(pipeline_result, "GAME_CLOCK"))
    pipeline_shot_clock_match = _pick_first_match(_entity_texts(pipeline_result, "SHOT_CLOCK"))
    pipeline_margin_match = _pick_first_match(_entity_texts(pipeline_result, "SCORE_MARGIN"))
    pipeline_need_matches = _entity_texts(pipeline_result, "NEED")
    pipeline_def_matches = _entity_texts(pipeline_result, "DEFENSE_STYLE")
    pipeline_pace_matches = _entity_texts(pipeline_result, "PACE_INTENT")
    pipeline_special_match_map = _entity_text_map_by_canonical(pipeline_result, "SPECIAL_SITUATION")
    pipeline_family_matches = _entity_texts(pipeline_result, "PLAY_FAMILY")

    if pipeline_period_match or m_period:
        matches["period"] = pipeline_period_match or m_period  # type: ignore[assignment]
    if pipeline_time_match or m_time:
        matches["time_remaining"] = pipeline_time_match or m_time  # type: ignore[assignment]
    if pipeline_shot_clock_match or m_shot_clock:
        matches["shot_clock"] = pipeline_shot_clock_match or m_shot_clock  # type: ignore[assignment]
    if pipeline_margin_match or m_margin:
        matches["margin"] = pipeline_margin_match or m_margin  # type: ignore[assignment]

    need_match_lookup = {canonicalize_term(x): x for x in pipeline_need_matches}
    if need and (need in need_match_lookup or m_need):
        matches["need"] = need_match_lookup.get(need) or m_need or ""
    combined_need_matches = _merge_unique_strings(pipeline_need_matches, all_need_matches)
    if combined_need_matches:
        matches["needs"] = ", ".join(combined_need_matches)

    if pipeline_def_matches or m_def:
        matches["defense_style"] = _pick_first_match(pipeline_def_matches) or m_def or ""
    if pipeline_pace_matches or m_pace:
        matches["pace"] = _pick_first_match(pipeline_pace_matches) or m_pace or ""

    merged_special_matches = dict(special_matches)
    for key, value in pipeline_special_match_map.items():
        if key not in merged_special_matches:
            merged_special_matches[key] = value
    for key, value in merged_special_matches.items():
        if value:
            matches[key] = value

    combined_family_matches = _merge_unique_strings(pipeline_family_matches, preferred_family_matches)
    if combined_family_matches:
        matches["preferred_play_families"] = ", ".join(combined_family_matches)

    # ------------------------------------------------------------------
    # Build final context
    # ------------------------------------------------------------------
    context: Dict[str, Any] = {
        "period": period,
        "time_remaining": time_remaining,
        "margin": margin,
        "need": need,
        "needs": merged_needs,
        "defense_style": defense_style,
        "pace": pace,
        "special_situations": special_situations,
        "preferred_play_families": preferred_play_families,
        "text_normalized": normalized_text,
        "raw_text": raw,
        "parser_version": PARSER_VERSION,
    }

    if shot_clock is not None:
        context["shot_clock"] = shot_clock

    # Helpful metadata for downstream logic / debugging.
    if pipeline_result is not None:
        context["nlp_pipeline_version"] = (
            getattr(pipeline_result, "metadata", {}) or {}
        ).get("pipeline_version")
        context["nlp_token_count"] = (
            getattr(pipeline_result, "metadata", {}) or {}
        ).get("token_count")

    # Derive stable downstream flags and intent tags.
    context.update(derive_context_flags(context))

    # Human-readable summaries used by Gameplan / explanations.
    context["context_brief"] = describe_context_brief(context)
    context["objective_summary"] = context_objective_sentence(context)

    warnings.extend(build_context_warning(context))

    if defense_style in BROAD_DEFENSE_STYLES:
        warnings.append(message("parser", "broad_defense"))

    if defense_style and isinstance(defense_style, str) and defense_style.startswith("zone") and not preferred_play_families:
        warnings.append(message("parser", "zone_without_family", defense=defense_label(defense_style)))

    if time_remaining is not None and shot_clock is not None and shot_clock > time_remaining:
        warnings.append(message("parser", "shot_clock_over_game_clock"))

    if need == "need3" and pace == "slow":
        warnings.append(message("parser", "three_while_slowing"))

    explicit_core_hits = sum(1 for v in [period, time_remaining, margin] if v is not None)
    extras_found = (
        sum(1 for v in [need, defense_style, pace, shot_clock] if v is not None)
        + max(0, len(merged_needs) - 1)
        + len(special_situations)
        + len(preferred_play_families)
    )

    ambiguity_penalty = _CONFIDENCE["ambiguity_penalty"] if ambiguity_note else 0.0
    vague_zone_penalty = _CONFIDENCE["broad_defense_penalty"] if defense_style in BROAD_DEFENSE_STYLES else 0.0
    pipeline_bonus = _CONFIDENCE["pipeline_bonus"] if pipeline_result is not None else 0.0

    confidence = _score_confidence(
        explicit_core_hits=explicit_core_hits,
        extras_found=extras_found,
        defaults_used=len(used_defaults),
        ambiguity_penalty=ambiguity_penalty,
        vague_zone_penalty=vague_zone_penalty,
        pipeline_bonus=pipeline_bonus,
    )

    clarifying = _build_clarifying_questions(
        period=period,
        time_remaining=time_remaining,
        margin=margin,
        shot_clock=shot_clock,
        ambiguity_note=ambiguity_note,
        defense_style=defense_style,
        preferred_play_families=preferred_play_families,
    )

    return NLPParseResult(
        raw_text=raw,
        context=context,
        confidence=confidence,
        clarifying_questions=clarifying,
        matches=matches,
        warnings=dedupe_keep_order(warnings),
    )


def context_to_context_ml_params(context: Dict[str, Any]) -> Dict[str, Any]:
    """Translate parsed game context into the parameters understood by the matchup ranker."""
    period = context.get("period")
    margin = context.get("margin")
    time_remaining = context.get("time_remaining")

    if period is None or margin is None or time_remaining is None:
        missing = [k for k in ["period", "margin", "time_remaining"] if context.get(k) is None]
        raise ValueError(f"Missing required context fields: {missing}")

    out: Dict[str, Any] = {
        "period": int(period),
        "margin": float(margin),
        "time_remaining": float(time_remaining),
    }

    shot_clock = context.get("shot_clock")
    if shot_clock is not None:
        out["shot_clock"] = float(shot_clock)

    # Pass through the richer fields the recommender and frontend read (see nlp_lexicon.json).
    for key in RANKER_PASSTHROUGH_KEYS:
        if key in context and context[key] is not None:
            out[key] = context[key]

    return out


# ---------------------------------------------------------------------------
# Context guard (SCRUM-502): neutral defaults + range validation
# ---------------------------------------------------------------------------
# Values passed to the recommender when a prompt cannot be parsed
# (e.g. "Just win the game"): tied score at the start of the game, which the
# context model treats as a neutral, baseline-equivalent situation.
NEUTRAL_CONTEXT_DEFAULTS: Dict[str, Any] = dict(section("context_guard")["neutral_defaults"])

# Inclusive plausible bounds. Anything outside is rejected and replaced by the
# neutral default so garbage never reaches the ranking logic.
CONTEXT_FIELD_BOUNDS: Dict[str, Tuple[float, float]] = {
    name: (float(lo), float(hi)) for name, (lo, hi) in section("context_guard")["bounds"].items()
}
_SHOT_CLOCK_BOUNDS: Tuple[float, float] = tuple(float(v) for v in section("context_guard")["shot_clock_bounds"])  # type: ignore[assignment]


@dataclass(frozen=True)
class ContextGuardResult:
    """Record the values sent to the ranker and which fields were defaulted or rejected."""
    params: Dict[str, Any]
    defaulted_fields: List[str] = field(default_factory=list)
    rejected_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Expose accepted parameters and field-level fallback decisions together."""
        return asdict(self)


def _in_bounds(name: str, value: Any) -> bool:
    number = safe_float(value)
    if number is None:
        return False
    lo, hi = CONTEXT_FIELD_BOUNDS[name]
    return lo <= number <= hi


def apply_neutral_defaults(context: Dict[str, Any]) -> List[str]:
    """Fill missing required fields in place; return the names that were defaulted."""
    defaulted: List[str] = []
    for name, default in NEUTRAL_CONTEXT_DEFAULTS.items():
        if context.get(name) is None:
            context[name] = default
            defaulted.append(name)
    return defaulted


def resolve_context_ml_params(context: Dict[str, Any]) -> ContextGuardResult:
    """Always return recommender-safe params, reporting what was defaulted or rejected."""
    safe: Dict[str, Any] = dict(context or {})
    rejected: List[str] = []
    for name in NEUTRAL_CONTEXT_DEFAULTS:
        if safe.get(name) is not None and not _in_bounds(name, safe[name]):
            rejected.append(name)
            safe[name] = None

    shot_clock = safe_float(safe.get("shot_clock"))
    if safe.get("shot_clock") is not None and (shot_clock is None or not _SHOT_CLOCK_BOUNDS[0] <= shot_clock <= _SHOT_CLOCK_BOUNDS[1]):
        rejected.append("shot_clock")
        safe["shot_clock"] = None

    defaulted = apply_neutral_defaults(safe)
    params = context_to_context_ml_params(safe)
    return ContextGuardResult(params=params, defaulted_fields=defaulted, rejected_fields=rejected)


if __name__ == "__main__":
    samples = [
        "Down 3 with 0:28 left in Q4, need a quick 2, they're switching everything",
        "Tie game, 1:45 in the 3rd, get a stop",
        "Up by 5, 2 minutes left, burn clock, vs 2-3 zone",
        "ATO, down 3, 18 on the shot clock, 0:32 in OT, need a clean 3",
        "One possession game, late in 4th, after timeout",
        "Down one bucket, 7 to shoot, need a good look vs drop",
    ]

    for sample in samples:
        result = parse_game_context(sample)
        print("-" * 100)
        print("IN :", sample)
        print("CTX:", result.context)
        print("CONF:", result.confidence)
        print("WARN:", result.warnings)
        print("ASK :", result.clarifying_questions)
        try:
            print("CTX-ML:", context_to_context_ml_params(result.context))
        except Exception as exc:
            print("CTX-ML ERROR:", exc)
