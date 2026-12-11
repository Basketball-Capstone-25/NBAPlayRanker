# NLP defence committee feedback (SCRUM-502, SCRUM-1025)

## 1. Error handling and fallbacks
A prompt the spaCy/NLTK pipeline cannot parse (for example "Just win the game")
no longer leaves the recommender without inputs. `resolve_context_ml_params`
in `backend/infrastructure/external_integrations/nlp_parser.py` fills each
missing required field with a neutral default and reports it:

| Field | Default | Meaning |
|---|---|---|
| `margin` | `0.0` | tied game |
| `period` | `1` | first quarter |
| `time_remaining` | `720.0` | full quarter left |

These defaults and the range limits below are read from the `context_guard`
section of `nlp_lexicon.json` (see section 5).

UI defaults sent with the request still take priority. `POST /nlp/parse`
returns `defaulted_fields` so the page can tell the coach which values were
assumed, plus the existing clarifying questions and lower confidence score.

## 2. Extraction accuracy
`backend/tests/test_nlp_parser.py` checks the mapping programmatically
("down 5" -> -5, "leading by 3" -> 3, "tied" -> 0, period and clock phrases).
Before values reach the ranking logic they are range-checked
(period 1-5, margin -60..60, time remaining 0-720 s, shot clock 0-24 s).
Out-of-range or non-finite values are replaced by the neutral default and
listed in `rejected_fields`. The suite runs in CI on every push.

## 3. Performance and environment
The spaCy pipeline is built once per process (`get_nlp_pipeline` singleton) and
excludes the NER component; if `en_core_web_sm` is unavailable it falls back to
`spacy.blank("en")`. The backend is deployed on Cloud Run with 2 GiB memory
and at most two instances.

`backend/tests/test_nlp_load.py` simulates 8 concurrent coaches sending 400
`/nlp/parse` and `/nlp/explain` requests to the full FastAPI app in one process
and records process memory (results in `docs/nlp-load-test-results.json`).
Run on 2026-10-03 on a Windows 11 development machine, Python 3.14:

| Measure | Result |
|---|---|
| Failed requests | 0 of 400 |
| Throughput | 138 requests/s |
| Latency p50 / p95 / max | 61 ms / 77 ms / 84 ms |
| Process memory before first NLP request | 306 MB |
| Peak process memory under load | 308 MB (limit 2048 MB) |
| Memory growth during the run | about 1 MB |

Limits of this result: on that machine `en_core_web_sm` was not installed, so
the pipeline ran on its `spacy.blank("en")` fallback and the figures do not
include the trained model that the Cloud Run image downloads. Memory on the
deployed service itself has not been measured.

## 4. Integration boundary
The rationale text is produced by deterministic templates in `nlp_explain.py`,
not by a language model. Every number in an explanation is read from the
ranking payload, so the text cannot introduce values the recommender did not
compute. `test_explanations_are_deterministic` and
`test_explanation_evidence_contains_real_metrics` cover this.

## 5. One lexicon instead of hard-coded rules (SCRUM-1025)
Final feedback: the NLP code had too much hard coding. The vocabulary was kept
in two copies (`nlp_pipeline.py` and `nlp_synonyms.py`) that had drifted apart,
and the parser, reasoning and recommender modules each carried their own
regexes, thresholds, word-number tables and helper functions.

All of it now lives in one data file,
`backend/infrastructure/external_integrations/nlp_lexicon.json`:

| Section | Contents |
|---|---|
| `vocabulary` | canonical terms, their synonyms and entity labels |
| `rules` | ordered (label, regex) rules for needs, special situations, defences, pace and play families |
| `period`, `game_clock`, `shot_clock`, `score_margin` | clock, period and score patterns and the values phrases map to |
| `labels`, `need_priority`, `play_family_aliases` | display labels and ordering |
| `parser`, `situation`, `explain` | limits, confidence weights and thresholds |
| `context_guard`, `ranker_passthrough_keys` | neutral defaults, plausible ranges and fields passed to the ranker |
| `messages` | warnings, clarifying questions, objectives and cautions |

The code is split by job:

| Module | Job |
|---|---|
| `nlp_lexicon.py` | loads the JSON once and exposes typed views |
| `nlp_text_utils.py` | one copy of the text, number and list helpers |
| `nlp_synonyms.py` | alias lookup and phrase normalization |
| `nlp_taxonomy.py` | applies the rules and reads clock, period and score (no spaCy needed) |
| `nlp_pipeline.py` | spaCy/NLTK tokens, entity ruler and phrase matcher |
| `nlp_parser.py` | merges pipeline output, rules and caller defaults into the game context |
| `nlp_reasoning.py`, `nlp_explain.py` | derived flags, summaries and explanations |

The context recommender reads text hints with the same `nlp_taxonomy` readers
instead of its own copies. To teach the parser a new phrase or tune a threshold,
edit the JSON file; no Python change is needed.

Parsing results were compared before and after on every test prompt plus 40
extra coaching phrases. They are unchanged except where the two old vocabulary
copies disagreed, which the merge fixed:

- "under our basket" is a baseline out-of-bounds play; the old pipeline also
  read "under" as under coverage.
- "need a clean 3", "need one three", "quick look" and "pick & roll" are now
  normalized the same way by the pipeline and the parser.
- "run out" and "early offense" were listed under both push and transition;
  they now belong to transition only (pace is still read as push).

`backend/tests/test_nlp_lexicon.py` checks that every pattern compiles, every
synonym has one owner, the modules hold no inline word patterns and that a
threshold change in the lexicon reaches the parser.
