"""FastAPI application: endpoints, CORS, and startup caching."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from typing import Any, Dict, List, Literal, Optional
BACKEND_DIR = Path(__file__).resolve().parents[2]
# Shell variables take precedence; a backend-specific file can override the
# shared root file used by Next.js and documented in the quick start.
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(BACKEND_DIR.parent / ".env")
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

logger = logging.getLogger("basketball_strategy")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

import numpy as np
import math
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from application.api_coordination.readiness import readiness_report
from application.api_coordination.dataset_endpoints import create_dataset_router
from infrastructure.data_access.dataset_metadata import read_versioned_csv, read_versioned_parquet, source_version

from application.api_coordination.auth_dependency import require_auth, require_role

from domain.baseline_recommendation import BaselineRecommender, rank_playtypes_baseline, ShotBaselineRecommender
from domain.baseline_recommendation.baseline_recommender import AGGREGATION_VERSION, SEASON_PHASE
from domain.baseline_recommendation.season_scope import in_progress_season, recommendation_seasons
from domain.baseline_recommendation.season_pooling import parse_seasons
from domain.context_ml_recommendation import rank_ml_with_context
from domain.shot_analysis import CLEAN_PARQUET, run_shot_model_cv, compute_shot_ml_analysis
from domain.statistical_analysis import compute_ml_analysis
from domain.statistical_analysis.ml_stat_analysis import load_api_analysis_tables
from infrastructure.model_management import paired_t_test_rmse, run_cv_evaluation
from infrastructure.model_management.ml_models import validate_prediction_provenance

from application.api_coordination.export_endpoints import create_pdf_router
from application.api_coordination.topk_uplift_endpoints import create_topk_uplift_router
from application.api_coordination.calibration_endpoints import create_calibration_router
from application.api_coordination.playtype_dashboard_endpoints import create_playtype_dashboard_router
from application.api_coordination.season_summary_endpoints import create_season_summary_router
from application.api_coordination.league_comparison_endpoints import create_league_comparison_router
from application.api_coordination.season_trend_endpoints import create_season_trend_router
from application.api_coordination.team_comparison_endpoints import create_team_comparison_router
from application.api_coordination.possession_outcomes_endpoints import create_possession_outcomes_router
from application.api_coordination.data_quality_endpoints import (
    EXPECTED_SEASONS,
    EXPECTED_TEAMS,
    DataQualityGate,
    QUALITY_HEADER,
    create_data_quality_router,
    install_data_quality_header,
)
from application.api_coordination.export_report_endpoints import create_export_report_router
from application.api_coordination.request_log_endpoints import create_request_log_router, install_request_logging
from application.api_coordination.shot_explorer_endpoints import create_shot_explorer_router, default_shot_loader
from application.analytics_services.shot_explorer import ShotExplorerService
from application.api_coordination.clutch_report_endpoints import create_clutch_report_router
from application.api_coordination.data_reload_endpoints import create_data_reload_router
from application.api_coordination.player_shots_endpoints import create_player_shots_router
from application.data_reload_services.pbp_reload import PbpReloadService
from application.data_reload_services.synergy_reload import SynergyReloadService
from domain.baseline_recommendation.playtype_zones import best_shot_zone, mapped_court_zones
app = FastAPI(
    title="Basketball Strategy API",
    description=(
        "Backend for the Basketball Strategy Analysis capstone.\n\n"
        "Endpoints map directly to the frontend pages:\n"
        "- /meta/options: dropdown options\n"
        "- /data/team-playtypes: raw aggregated dataset preview + filtering\n"
        "- /rank-plays/baseline: transparent baseline recommender\n"
        "- /rank-plays/context-ml: AI use case (ML + context)\n"
        "- /metrics/baseline-vs-ml: holdout evaluation (defense evidence)\n"
    ),
)
# If /pbp modules have an import error, we still want play type pages working.
try:
    from application.api_coordination.pbp_endpoints import router as pbp_router  # type: ignore

    app.include_router(pbp_router)
    logger.info("Loaded Dataset2 (/pbp) router successfully.")
except Exception as e:
    logger.warning(
        "Dataset2 (/pbp) router NOT loaded due to import error: %s. "
        "Dataset1 playtype endpoints will still work.",
        e,
    )
# If NLP modules have an import error, core playtype + shot endpoints must still work.
try:
    from application.api_coordination.nlp_endpoints import router as nlp_router  # type: ignore

    app.include_router(nlp_router)
    logger.info("Loaded NLP (/nlp) router successfully.")
except Exception as e:
    logger.warning(
        "NLP (/nlp) router NOT loaded due to import error: %s. "
        "Core endpoints will still work.",
        e,
    )

def _cors_origins() -> List[str]:
    """Use explicit deployment origins; default to the local Next.js server."""
    configured = os.environ.get("FRONTEND_ORIGIN", "").strip()
    if not configured:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]

    origins = list(dict.fromkeys(value.strip().rstrip("/") for value in configured.split(",")))
    for origin in origins:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
            or "*" in origin
        ):
            raise ValueError("FRONTEND_ORIGIN must contain explicit HTTP(S) origins, separated by commas.")
    return origins


DATA_DIR = Path(__file__).parent.parent.parent / "data"
SYNERGY_CSV = Path(os.environ.get("SYNERGY_CSV_PATH", DATA_DIR / "synergy_playtypes_2019_2025_players.csv"))
ML_PRED_CSV = DATA_DIR / "ml_offense_ppp_predictions.csv"

# Older provider codes → the canonical abbreviations in the shot data.
_SHOT_TEAM_ALIAS: Dict[str, str] = {
    "GS": "GSW", "SA": "SAS", "NO": "NOP", "NY": "NYK",
    "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX",
}

def _normalize_shot_team_abbr(abbr: str) -> str:
    """Keep canonical shot codes intact and accept older provider aliases."""
    normalized = abbr.strip().upper()
    return _SHOT_TEAM_ALIAS.get(normalized, normalized)

# Load baseline tables ONCE and reuse (fast for multi-user requests).
try:
    rec, packaged_analysis = load_api_analysis_tables(SYNERGY_CSV)
    logger.info("Packaged full play-type analysis available: %s", packaged_analysis is not None)
except (OSError, ValueError, KeyError) as exc:
    rec, packaged_analysis = None, None
    logger.error("Play-type data unavailable: %s (%s). Check /ready.", SYNERGY_CSV.name, type(exc).__name__)
if rec is not None:
    app.include_router(create_topk_uplift_router(rec, SYNERGY_CSV))
    app.include_router(create_calibration_router(lambda: (rec.team_df, rec.league_df)))
    app.include_router(create_data_quality_router(lambda: rec.raw_df))
app.include_router(create_dataset_router(lambda: rec.raw_df if rec is not None else None))
# SCRUM-479: rankings are blocked (or flagged) when the loaded source fails its checks.
data_quality_gate = DataQualityGate(lambda: rec.raw_df)
install_data_quality_header(app, data_quality_gate, ("/rank-plays/", "/analytics/playtypes"))
if rec is not None:
    app.include_router(create_playtype_dashboard_router(rec, data_quality_gate))
    app.include_router(create_season_summary_router(rec, data_quality_gate))
    app.include_router(create_league_comparison_router(rec, data_quality_gate))
    app.include_router(create_season_trend_router(rec, data_quality_gate))
    app.include_router(create_team_comparison_router(rec, data_quality_gate))
    app.include_router(create_possession_outcomes_router(rec, data_quality_gate))

# Cache ML predictions ONCE (if file exists).
ML_PRED_DF: Optional[pd.DataFrame] = None
if ML_PRED_CSV.exists():
    try:
        ML_PRED_DF = read_versioned_csv(ML_PRED_CSV)
        if rec is None:
            ML_PRED_DF = None
        else:
            validate_prediction_provenance(ML_PRED_DF, rec.team_df)
    except (OSError, ValueError):
        ML_PRED_DF = None
        logger.error("Saved play-type predictions are unreadable.")


def _share_context_data() -> None:
    """Give Context ML the tables and predictions already loaded here (SCRUM-989).

    Without this its first request rebuilt the play-type tables from the CSV,
    which took several seconds. The Stage 2 lookup table is loaded now as well.
    """
    if rec is None:
        return
    from domain.context_ml_recommendation import ml_context_recommender
    from domain.context_ml_recommendation.shot_context import load_shot_context_model

    ml_context_recommender._rec = rec
    ml_context_recommender._ML_PRED_DF = ML_PRED_DF
    try:
        load_shot_context_model()
    except (OSError, ValueError) as exc:
        logger.error("Context shot model unavailable: %s", type(exc).__name__)


_share_context_data()

SHOT_REC: Optional[ShotBaselineRecommender] = None
SHOT_CLEAN_DF: Optional[pd.DataFrame] = None

# Precompute meta options from the dataset so we don’t hardcode team/season lists.
VALID_SEASONS = sorted(rec.team_df["SEASON"].dropna().unique().tolist()) if rec is not None else []
VALID_TEAMS = sorted(rec.team_df["TEAM_ABBREVIATION"].dropna().unique().tolist()) if rec is not None else []
VALID_PLAYTYPES = sorted(rec.team_df["PLAY_TYPE"].dropna().unique().tolist()) if rec is not None else []
# SCRUM-986: the season in progress is kept for accuracy checks but not offered for recommendations.
RECOMMENDATION_SEASONS = recommendation_seasons(VALID_SEASONS)
VALID_SIDES = ["offense", "defense"]

TEAM_NAMES: Dict[str, str] = {}
try:
    tmp = rec.team_df[["TEAM_ABBREVIATION", "TEAM_NAME"]].dropna().drop_duplicates()
    TEAM_NAMES = {r["TEAM_ABBREVIATION"]: r["TEAM_NAME"] for _, r in tmp.iterrows()}
except Exception:
    TEAM_NAMES = {}

def _require_season(season: str) -> None:
    if season not in VALID_SEASONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown season '{season}'. Allowed: {VALID_SEASONS}",
        )

def _require_explorer_seasons(season: str) -> List[str]:
    """Data Explorer: one season or several separated by commas, each one known."""
    seasons = parse_seasons(season)
    if not seasons:
        raise HTTPException(status_code=400, detail="Choose at least one season.")
    for value in seasons:
        _require_season(value)
    return seasons

def _require_recommendation_season(season: str) -> None:
    """Allow only completed seasons for Baseline and Context ML rankings.

    SCRUM-987: several seasons may be given, separated by commas; they are pooled.
    """
    seasons = parse_seasons(season)
    if not seasons:
        raise HTTPException(status_code=400, detail="Choose at least one season.")
    for one in seasons:
        _require_season(one)
        if one not in RECOMMENDATION_SEASONS:
            raise HTTPException(
                status_code=400,
                detail=f"Season '{one}' is still in progress and is used only for accuracy checks. Choose a completed season.",
            )

def _require_team(team: str, label: str) -> None:
    if team not in VALID_TEAMS:
        raise HTTPException(status_code=400, detail=f"Unknown {label} team code '{team}'.")

def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """FastAPI application: endpoints, CORS, and startup caching."""
    clean = df.replace({np.nan: None})
    return clean.to_dict(orient="records")

def _get_shot_rec() -> ShotBaselineRecommender:
    global SHOT_REC
    if SHOT_REC is None:
        try:
            SHOT_REC = ShotBaselineRecommender()
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Shot aggregates not found. Run:\n"
                    "  python backend/data/etl/build_pbp_pipeline.py\n"
                    f"Missing: {e}"
                ),
            )
    return SHOT_REC

def _get_shots_clean_df() -> pd.DataFrame:
    from infrastructure.data_access.shot_plot_data import get_shot_plot_df
    try:
        return get_shot_plot_df()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail="Shot data is unavailable. Run the shot data pipeline.") from exc

# Health

def _edge_caption(row) -> str:
    """Caption text for the row's edge, or nothing when the row has no edge."""
    try:
        edge = float(row.get("EDGE"))
    except (TypeError, ValueError):
        return ""
    return "" if math.isnan(edge) or math.isinf(edge) else f", edge {edge:+.3f} vs the league average"

@app.get("/health")
def health() -> Dict[str, str]:
    """Check that the API process is responding, even if its data is unavailable."""
    return {"status": "ok"}

@app.get("/ready")
def ready():
    """Return 503 when the core play-type data or authentication configuration is unavailable."""
    report = readiness_report(os.environ, source_loaded=rec is not None, predictions_loaded=ML_PRED_DF is not None)
    return JSONResponse(report, status_code=200 if report["ready"] else 503)

@app.middleware("http")
async def dataset_state(request, call_next):
    """Keep diagnostics reachable during a load failure and label responses that use the loaded play-type tables."""
    if rec is None and request.url.path not in {"/health", "/ready", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/meta/datasets", "/meta/data-dictionary"}:
        return JSONResponse({"detail": "Play-type data is unavailable. Check /ready."}, status_code=503)
    response = await call_next(request)
    path = request.url.path
    if rec is not None and response.status_code < 400 and path.startswith(("/data/", "/rank-plays/", "/metrics/", "/analysis/", "/analytics/", "/export/")) and "shot" not in path and path not in {"/export/report", "/rank-plays/context-ml"}:
        import json
        versions = {"synergy": rec.raw_df.attrs.get("dataset_version", "unavailable")}
        response.headers["X-Dataset-Version"] = versions["synergy"]
        response.headers["X-Dataset-Versions"] = json.dumps(versions)
        if path != "/data/quality-report":
            response.headers["X-Aggregation-Version"] = AGGREGATION_VERSION
            response.headers["X-Season-Phase"] = SEASON_PHASE
    return response

# Meta endpoints (used by frontend dropdowns + defense explanations)

@app.get("/meta/options", dependencies=[Depends(require_auth)])
def meta_options() -> Dict[str, Any]:
    """Dropdown options for the frontend."""
    return {
        "dataset_version": rec.raw_df.attrs.get("dataset_version"),
        "aggregation_version": AGGREGATION_VERSION,
        "season_phase": SEASON_PHASE,
        "seasons": VALID_SEASONS,
        "recommendationSeasons": RECOMMENDATION_SEASONS,
        "inProgressSeason": in_progress_season(),
        "teams": VALID_TEAMS,
        "teamNames": TEAM_NAMES,
        "playTypes": VALID_PLAYTYPES,
        "sides": VALID_SIDES,
        "hasMlPredictions": bool(ML_PRED_DF is not None and not ML_PRED_DF.empty),
    }

@app.get("/meta/pipeline", dependencies=[Depends(require_auth)])
def pipeline_info() -> Dict[str, Any]:
    """A plain-English explanation of the data pipeline."""
    return {
        "dataSource": "Synergy regular-season player rows aggregated into team-level play-type tables (offense/defense).",
        "aggregation_version": AGGREGATION_VERSION,
        "season_phase": SEASON_PHASE,
        "cleaning_and_aggregation": [
            "Select regular-season source rows; playoffs are not mixed into these profiles.",
            "Map Synergy TYPE_GROUPING to SIDE = offense/defense.",
            "Group player rows into team-level rows by (SEASON, TEAM, PLAY_TYPE, SIDE).",
            "Compute PPP from points/possessions and FG% from makes/attempts; weight rounded eFG% by attempts and possession rates by possessions.",
            "Usage is the share of tracked play types for that side: eleven offensive categories and seven defensive categories in this source.",
            "The legacy GP export field sums player appearances; it is not team games played.",
            "Compute RELIABILITY_WEIGHT from log1p(POSS); the ML model uses it as a feature.",
            "Estimate shrinkage strength k per play type and side, then SHRINK_WEIGHT = POSS / (POSS + k).",
            "Build league baselines per (SEASON, PLAY_TYPE, SIDE) for shrinkage anchors.",
        ],
        "modeling": [
            "Baseline model: shrink team offense/defense toward league baselines and combine them 50/50 into PPP_PRED; rows are ranked by PPP_PRED, or by EDGE (PPP_PRED minus the weighted league average) when chosen.",
            "ML model: a model selected offline estimates offense PPP from observed-season team play-type features.",
            "AI use case: Stage 1 ML-based PPP blended with opponent defense, then multiplied by the Stage 2 shot-context model for the game situation. Coaching conditions are noted with the ranking; only need a three changes the order.",
        ],
        "etl_reference": "See backend/data/etl/build_synergy_dataset.R for the dataset build logic (if applicable in your repo).",
    }

def _shrink_k_table() -> Dict[str, Dict[str, float]]:
    """Estimated k for each play type and side, from the loaded tables."""
    if rec is None or "SHRINK_K" not in rec.team_df.columns:
        return {}
    table = rec.team_df.groupby(["PLAY_TYPE", "SIDE"])["SHRINK_K"].first()
    out: Dict[str, Dict[str, float]] = {}
    for (play_type, side), k in table.items():
        out.setdefault(str(play_type), {})[str(side)] = round(float(k), 1)
    return out


@app.get("/meta/baseline-formula", dependencies=[Depends(require_auth)])
def baseline_formula() -> Dict[str, Any]:
    """Baseline formula explanation (so the committee can defend/understand it)."""
    return {
        "inputs": ["PPP_OFF (team offense)", "PPP_DEF (opponent defense allowed)", "league baselines", "shrink weights"],
        "shrinkage": "PPP_SHRUNK = W * PPP_TEAM + (1-W) * PPP_LEAGUE, W = POSS / (POSS + k)",
        "shrinkage_k": "k = average per-possession variance / between-team variance for the play type and side, estimated from the loaded seasons. Per-possession variance is approximated as PPP^2 * (1 / SCORE_POSS_PCT - 1).",
        "shrink_k_by_play_type": _shrink_k_table(),
        "prediction": "PPP_PRED = w_off * PPP_OFF_SHRUNK + w_def * PPP_DEF_SHRUNK",
        "formula": "PPP_PRED = w_off * PPP_OFF_SHRUNK + w_def * PPP_DEF_SHRUNK",
        "league_reference": "PPP_LEAGUE_REF = w_off * PPP_LEAGUE_OFF + w_def * PPP_LEAGUE_DEF",
        "edge": "EDGE = PPP_PRED - PPP_LEAGUE_REF",
        "ranking": "Rows are sorted by PPP_PRED, highest first, by default. With rank_by=edge they are sorted by EDGE instead; the other value breaks ties.",
        "aggregation_version": AGGREGATION_VERSION,
        "season_phase": SEASON_PHASE,
        "defaults": {"w_off": 0.5, "w_def": 0.5},
        "default_weight_evidence": "docs/model/offense-defense-weight.json: offence share 0.53 (95% 0.50 to 0.56) on 15,450 team-games.",
        "interpretation": "Combine historical regular-season offense PPP with opponent PPP allowed, with both stabilized toward league averages. This is a heuristic estimate, not a validated forecast. The offense-minus-defense difference is descriptive, not a matchup advantage. EDGE compares the prediction with what a typical team gets from the same play type, so the order reflects this matchup rather than which play type scores best for everyone.",
    }

@app.get("/data/team-playtypes", dependencies=[Depends(require_role("data"))])
def team_playtypes(
    season: str = Query(..., description="Season label, or several separated by commas (required)."),
    team: Optional[str] = Query(None, description="Team abbreviation filter (optional)."),
    side: Optional[str] = Query(None, description="Side filter: offense/defense (optional)."),
    play_type: Optional[str] = Query(None, description="Play type filter (optional)."),
    min_poss: float = Query(0, ge=0, description="Minimum possessions (optional)."),
    limit: int = Query(200, ge=1, le=10000, description="Rows to return (preview limit)."),
) -> Dict[str, Any]:
    """Returns a preview of the aggregated dataset. NO predictions."""
    seasons = _require_explorer_seasons(season)
    df = rec.team_df.copy()

    df = df[df["SEASON"].isin(seasons)]
    if team:
        _require_team(team, "team")
        df = df[df["TEAM_ABBREVIATION"] == team]
    if side:
        if side not in VALID_SIDES:
            raise HTTPException(status_code=400, detail="side must be 'offense' or 'defense'")
        df = df[df["SIDE"] == side]
    if play_type:
        df = df[df["PLAY_TYPE"] == play_type]
    if min_poss > 0:
        df = df[df["POSS"] >= float(min_poss)]

    total = int(df.shape[0])

    keep_cols = [
        "SEASON",
        "TEAM_ABBREVIATION",
        "TEAM_NAME",
        "SIDE",
        "PLAY_TYPE",
        "GP",
        "POSS",
        "POSS_PCT",
        "PPP",
        "EFG_PCT",
        "SCORE_POSS_PCT",
        "TOV_POSS_PCT",
        "RELIABILITY_WEIGHT",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    df = df[keep_cols].sort_values(["SEASON", "TEAM_ABBREVIATION", "SIDE", "PLAY_TYPE"]).head(limit)
    records = _df_to_records(df)

    return jsonable_encoder(
        {
            "season": ",".join(seasons),
            "total_rows": total,
            "returned_rows": len(records),
            "rows": records,
            "dataset_version": rec.raw_df.attrs.get("dataset_version"),
            "aggregation_version": AGGREGATION_VERSION,
            "season_phase": SEASON_PHASE,
        }
    )

@app.get("/data/team-playtypes.csv", dependencies=[Depends(require_role("data"))])
def team_playtypes_csv(
    season: str = Query(...),
    team: Optional[str] = Query(None),
    side: Optional[str] = Query(None),
    play_type: Optional[str] = Query(None),
    min_poss: float = Query(0, ge=0),
) -> StreamingResponse:
    """CSV export for the Data Explorer table."""
    seasons = _require_explorer_seasons(season)
    df = rec.team_df.copy()
    df = df[df["SEASON"].isin(seasons)]

    if team:
        _require_team(team, "team")
        df = df[df["TEAM_ABBREVIATION"] == team]
    if side:
        if side not in VALID_SIDES:
            raise HTTPException(status_code=400, detail="side must be 'offense' or 'defense'")
        df = df[df["SIDE"] == side]
    if play_type:
        df = df[df["PLAY_TYPE"] == play_type]
    if min_poss > 0:
        df = df[df["POSS"] >= float(min_poss)]

    df = df.replace({np.nan: None})
    df["DATASET_VERSION"] = rec.raw_df.attrs.get("dataset_version")
    df["AGGREGATION_VERSION"] = AGGREGATION_VERSION
    df["SEASON_PHASE"] = SEASON_PHASE

    import io

    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)

    filename = f"team_playtypes_{'+'.join(seasons)}.csv"
    return StreamingResponse(
        buffer,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

# Baseline endpoint (transparent + explainable)

@app.get("/rank-plays/baseline", dependencies=[Depends(require_role("baseline")), Depends(data_quality_gate)])
def rank_baseline(
    season: str = Query(...),
    our: str = Query(..., description="Our team abbreviation."),
    opp: str = Query(..., description="Opponent team abbreviation."),
    k: int = Query(5, ge=1, le=10),
    w_off: float = Query(0.5, ge=0, le=1),
    rank_by: Literal["ppp", "edge"] = Query("ppp", description="Order by predicted PPP (default) or by edge over the league average."),
) -> Dict[str, Any]:
    """Baseline play-type ranking (transparent)."""
    _require_recommendation_season(season)
    _require_team(our, "our")
    _require_team(opp, "opponent")
    if our == opp:
        raise HTTPException(status_code=400, detail="Our team and opponent must be different.")

    w_def = float(1.0 - w_off)

    try:
        df = rank_playtypes_baseline(
            team_df=rec.team_df,
            league_df=rec.league_df,
            season=season,
            our_team=our,
            opp_team=opp,
            k=k,
            w_off=float(w_off),
            w_def=w_def,
            rank_by=rank_by,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # The ML prediction for the same matchup, so analysts can compare it with the baseline.
    from domain.context_ml_recommendation.ml_context_recommender import with_ml_comparison
    df = with_ml_comparison(df, season, our, opp, w_off=float(w_off))

    return jsonable_encoder(
        {
            "season": season,
            "our_team": our,
            "opp_team": opp,
            "k": k,
            "w_off": float(w_off),
            "w_def": float(w_def),
            "rank_by": rank_by,
            "aggregation_version": AGGREGATION_VERSION,
            "season_phase": SEASON_PHASE,
            "court_map_play_types": [play for play in df["PLAY_TYPE"] if mapped_court_zones(play)],
            "rankings": _df_to_records(df),
        }
    )

@app.get("/rank-plays/baseline.csv", dependencies=[Depends(require_role("baseline")), Depends(data_quality_gate)])
def rank_baseline_csv(
    season: str = Query(...),
    our: str = Query(...),
    opp: str = Query(...),
    k: int = Query(5, ge=1, le=10),
    w_off: float = Query(0.5, ge=0, le=1),
    rank_by: Literal["ppp", "edge"] = Query("ppp", description="Order by predicted PPP (default) or by edge over the league average."),
) -> StreamingResponse:
    """CSV download for baseline rankings."""
    _require_recommendation_season(season)
    w_def = float(1.0 - w_off)
    try:
        df = rank_playtypes_baseline(
            team_df=rec.team_df,
            league_df=rec.league_df,
            season=season,
            our_team=our,
            opp_team=opp,
            k=k,
            w_off=float(w_off),
            w_def=w_def,
            rank_by=rank_by,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    from domain.context_ml_recommendation.ml_context_recommender import with_ml_comparison
    df = with_ml_comparison(df, season, our, opp, w_off=float(w_off))

    import io

    buffer = io.StringIO()
    df["DATASET_VERSION"] = rec.raw_df.attrs.get("dataset_version", "unavailable")
    df["AGGREGATION_VERSION"] = AGGREGATION_VERSION
    df["SEASON_PHASE"] = SEASON_PHASE
    df.to_csv(buffer, index=False)
    buffer.seek(0)

    filename = f"baseline_{season}_{our}_vs_{opp}_top{k}.csv"
    return StreamingResponse(
        buffer,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

# AI endpoint: ML + context

@app.get("/rank-plays/context-ml", dependencies=[Depends(require_role("recommendation")), Depends(data_quality_gate)])
def rank_context_ml(
    season: str = Query(...),
    our: str = Query(...),
    opp: str = Query(...),
    margin: float = Query(..., description="Our score minus opponent score."),
    period: int = Query(..., ge=1, le=5),
    time_remaining: float = Query(..., ge=0, le=720),
    k: int = Query(5, ge=1, le=10),
    w_off: float = Query(0.5, ge=0, le=1),
    rank_by: Literal["ppp", "edge"] = Query("ppp", description="Order by predicted PPP (default) or by edge over the league average."),
    coaching: Optional[str] = Query(None, max_length=2000, description="JSON object of supported coaching conditions."),
) -> Dict[str, Any]:
    """Rank play types using the numeric situation and supported coaching conditions."""
    from pydantic import ValidationError
    from application.api_coordination.coaching_conditions import CoachingConditions

    try:
        conditions = CoachingConditions.model_validate_json(coaching) if coaching is not None else CoachingConditions()
    except ValidationError:
        raise HTTPException(status_code=422, detail="Unsupported or invalid coaching conditions.")
    if period == 5 and time_remaining > 300:
        raise HTTPException(status_code=422, detail="Overtime clock must be between 0 and 300 seconds.")
    _require_recommendation_season(season)
    _require_team(our, "our")
    _require_team(opp, "opponent")
    if our == opp:
        raise HTTPException(status_code=400, detail="Our team and opponent must be different.")

    w_def = float(1.0 - w_off)

    try:
        df = rank_ml_with_context(
            season=season,
            our_team=our,
            opp_team=opp,
            margin=margin,
            period=period,
            time_remaining_period_sec=time_remaining,
            k=k,
            w_off=float(w_off),
            w_def=w_def,
            context=conditions.model_dump(exclude_none=True),
            rank_by=rank_by,
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    out_cols = [
        "PLAY_TYPE",
        "EDGE",
        "PPP_LEAGUE_REF",
        "PPP_CONTEXT",
        "PPP_ML_BLEND",
        "PPP_BASELINE",
        "DELTA_VS_BASELINE",
        "CONTEXT_LABEL",
        "RATIONALE",
        "CONTEXT_ADJ",
        # SCRUM-988: Stage 2 of the stacked model.
        "CONTEXT_MULT",
        "CONTEXT_MODELLED",
        "THREES_PER_POSS",
        "CONDITIONS_APPLIED",
        "CONDITIONS_NOTED",
        "SHOT_OPTIONS",
        "SHOT_ZONE",
    ]
    # SCRUM-795: each ranked play carries its best shot zone for the Context ML list.
    df["SHOT_ZONE"] = df["PLAY_TYPE"].map(best_shot_zone)
    out_cols = [c for c in out_cols if c in df.columns]
    rankings = _df_to_records(df[out_cols])

    versions = df.attrs.get("dataset_versions", {})
    import json
    return JSONResponse(content=jsonable_encoder(
        {
            "season": season,
            "our_team": our,
            "opp_team": opp,
            "k": k,
            "margin": float(margin),
            "period": int(period),
            "time_remaining_period_sec": float(time_remaining),
            "coaching_conditions": conditions.model_dump(exclude_none=True),
            "dataset_versions": versions,
            "aggregation_version": AGGREGATION_VERSION,
            "season_phase": SEASON_PHASE,
            "w_off": float(w_off),
            "w_def": float(w_def),
            "rank_by": rank_by,
            "rankings": rankings,
        }
    ), headers={"X-Dataset-Versions": json.dumps(versions), "X-Aggregation-Version": AGGREGATION_VERSION, "X-Season-Phase": SEASON_PHASE})

# Model evaluation endpoint (defense evidence)

@app.get("/metrics/baseline-vs-ml", dependencies=[Depends(require_role("analytics"))])
def baseline_vs_ml(
    n_splits: int = Query(5, ge=2, le=10, description="K-fold splits used for evaluation."),
) -> Dict[str, Any]:
    """Compare errors across the same folds and report the paired random-forest and baseline RMSE test."""
    summary_df, fold_metrics = run_cv_evaluation(rec.team_df, rec.league_df, n_splits=int(n_splits))

    metrics: List[Dict[str, Any]] = []
    for model_name, row in summary_df.iterrows():
        metrics.append(
            {
                "model": model_name,
                "RMSE_mean": float(row["RMSE_mean"]),
                "RMSE_std": float(row["RMSE_std"]),
                "MAE_mean": float(row["MAE_mean"]),
                "MAE_std": float(row["MAE_std"]),
                "R2_mean": float(row["R2_mean"]),
                "R2_std": float(row["R2_std"]),
            }
        )

    t_stat, p_val = paired_t_test_rmse(fold_metrics)

    return jsonable_encoder(
        {
            "n_splits": int(n_splits),
            "metrics": metrics,
            "rf_vs_baseline_t": None if (t_stat is None or np.isnan(t_stat)) else float(t_stat),
            "rf_vs_baseline_p": None if (p_val is None or np.isnan(p_val)) else float(p_val),
        }
    )

@app.get("/metrics/shot-models", dependencies=[Depends(require_role("analytics"))])
def shot_models_metrics(
    n_splits: int = Query(5, ge=2, le=10, description="GroupKFold splits by GAME_ID."),
) -> Dict[str, Any]:
    """Read the saved shot-model comparison for the requested fold count."""
    from application.api_coordination.pbp_phase2_endpoints import saved_shot_result
    return saved_shot_result("metrics", n_splits)

@app.get("/metrics/context-model", dependencies=[Depends(require_role("analytics"))])
def context_model_metrics() -> Dict[str, Any]:
    """Holdout accuracy of the Context ML Stage 2 shot model, saved when it was trained (SCRUM-988)."""
    path = Path(__file__).resolve().parents[2] / "data" / "context_model" / "holdout_metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=503, detail="Context model metrics are not available. Run data/etl/build_context_shot_model.py.")

@app.get("/meta/context-model", dependencies=[Depends(require_role("analytics"))])
def context_model_summary() -> Dict[str, Any]:
    """How the Context ML shot model was chosen and what drives it, for the analyst Model Metrics page (SCRUM-991)."""
    folder = Path(__file__).resolve().parents[2] / "data" / "context_model"
    try:
        selection = json.loads((folder / "model_selection.json").read_text(encoding="utf-8"))
        holdout = json.loads((folder / "holdout_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=503, detail="Context model summary is not available.")
    gains = {name: subset.get("log_loss_gain_from_context")
             for name, subset in holdout["holdout"]["subsets"].items()}
    return {
        "chosen_model": selection["chosen_model"],
        "selection_rule": selection["selection_rule"],
        "train_seasons": selection["train_seasons"],
        "validation_season": selection["validation_season"],
        "test_season": selection["test_season"],
        "candidates": [{"model": c["model"], "why": c["why"], "validation_log_loss": c["validation"]["log_loss"],
                        "test_log_loss": c["test"]["log_loss"], "test_auc": c["test"]["auc"]}
                       for c in selection["candidates"]],
        "feature_importance": selection["permutation_importance"]["features"],
        "correlation": selection["correlation"]["numeric_point_biserial"],
        "make_rate_by_situation": selection["correlation"]["make_rate_by_situation"],
        "context_gain": gains,
    }

@app.get("/analysis/ml", dependencies=[Depends(require_role("analytics"))])
def ml_statistical_analysis(
    n_splits: int = Query(5, ge=2, le=10),
    min_poss: int = Query(25, ge=0, le=200),
    refresh: bool = Query(False),
    features_only: bool = Query(False),
) -> Dict[str, Any]:
    """Analyze the loaded play-type data using the requested folds and possession cutoff."""
    payload = compute_ml_analysis(
        rec.team_df,
        rec.league_df,
        n_splits=int(n_splits),
        min_poss=int(min_poss),
        force_refresh=bool(refresh),
        features_only=features_only,
        packaged_default=packaged_analysis,
    )
    return jsonable_encoder(payload)

@app.get("/analysis/shot-ml", dependencies=[Depends(require_role("analytics"))])
def shot_statistical_analysis(
    n_splits: int = Query(5, ge=2, le=10),
    refresh: bool = Query(False),
) -> Dict[str, Any]:
    """Read the offline shot analysis that matches the requested fold count."""
    from application.api_coordination.pbp_phase2_endpoints import saved_shot_result
    return saved_shot_result("analysis", n_splits, refresh)

# SportyPy visualization endpoint

@app.get("/viz/playtype-zones", dependencies=[Depends(require_role("viz"))])
def viz_playtype_zones(
    season: str = Query(...),
    our: str = Query(...),
    opp: str = Query(...),
    play_type: str = Query(...),
    w_off: float = Query(0.5, ge=0, le=1),
) -> Dict[str, Any]:
    """Draw the selected play type on a court and caption it with the matchup’s baseline PPP estimates."""
    _require_recommendation_season(season)
    _require_team(our, "our")
    _require_team(opp, "opponent")
    if our == opp:
        raise HTTPException(status_code=400, detail="Our team and opponent must be different.")

    # Lazy-import viz module so backend can start even if SportyPy deps are missing
    try:
        from infrastructure.visualization_and_export.viz_sportypy import render_playtype_zone_png, png_bytes_to_base64
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "SportyPy visualization import failed. "
                "Make sure you installed backend deps inside the backend venv:\n"
                "  python3 -m pip install sportypy matplotlib pillow\n"
                f"Import error: {e}"
            ),
        )

    w_def = 1.0 - float(w_off)

    df = rank_playtypes_baseline(
        team_df=rec.team_df,
        league_df=rec.league_df,
        season=season,
        our_team=our,
        opp_team=opp,
        k=10,
        w_off=float(w_off),
        w_def=float(w_def),
    )

    row = df[df["PLAY_TYPE"] == play_type]
    if row.empty:
        raise HTTPException(status_code=404, detail="Play type not found in Top-K output.")

    r = row.iloc[0]
    caption = (
        f"{play_type}: Pred {float(r['PPP_PRED']):.3f} PPP{_edge_caption(r)}. "
        f"Our(off) {float(r['PPP_OFF_SHRUNK']):.3f} vs Opp(def) {float(r['PPP_DEF_SHRUNK']):.3f}."
    )

    title = f"{our} vs {opp} • {season} • {play_type}"
    png = render_playtype_zone_png(play_type, title)
    if png is None:
        raise HTTPException(404, f"No court zone is mapped for {play_type}.")

    return {"caption": caption, "image_base64": png_bytes_to_base64(png)}

@app.get("/shotplan/rank", dependencies=[Depends(require_role("shot_tools"))])
def rank_shotplan(
    season: str = Query(...),
    our: str = Query(..., description="Our team abbreviation."),
    opp: str = Query(..., description="Opponent team abbreviation."),
    k: int = Query(5, ge=1, le=10),
    w_off: float = Query(0.7, ge=0, le=1),
) -> Dict[str, Any]:
    """Blend the team’s scoring and opponent’s allowed points per attempt to rank shot types and zones."""
    from application.api_coordination.shot_data_guard import require_valid_shot_data
    require_valid_shot_data()
    w_def = float(1.0 - w_off)
    rec_shot = _get_shot_rec()
    our_n = _normalize_shot_team_abbr(our)
    opp_n = _normalize_shot_team_abbr(opp)
    try:
        result = rec_shot.rank(season=season, our_team=our_n, opp_team=opp_n, k=int(k), w_off=float(w_off))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return jsonable_encoder(
        {
            "season": season,
            "our_team": our_n,
            "opp_team": opp_n,
            "k": int(k),
            "w_off": float(w_off),
            "w_def": float(w_def),
            "best_shooter": None,
            "top_shot_types": result.get("top_shot_types", []),
            "top_zones": result.get("top_zones", []),
            "metadata": {
                "data_source": rec_shot.agg_df.attrs.get("source_file"),
                "league_source": rec_shot.league_df.attrs.get("source_file"),
                "dataset_versions": {
                    "shot_aggregates": rec_shot.agg_df.attrs.get("dataset_version"),
                    "shot_league": rec_shot.league_df.attrs.get("dataset_version"),
                },
            },
        }
    )

@app.get("/viz/shot-heatmap", dependencies=[Depends(require_role("shot_tools"))])
def viz_shot_heatmap(
    season: str = Query(...),
    our: str = Query(...),
    opp: str = Query(...),
    shot_type: Optional[str] = Query(None),
    zone: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """Plot where the selected team attempted shots against this opponent in the chosen season."""
    from application.api_coordination.shot_data_guard import require_valid_shot_data
    require_valid_shot_data()
    # Lazy import to avoid SportyPy import issues at startup
    try:
        from infrastructure.visualization_and_export.viz_shot_heatmap import render_shot_heatmap_png, png_bytes_to_base64
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "Shot heatmap import failed. Install backend deps:\n"
                "  python3 -m pip install sportypy matplotlib pillow\n"
                f"Import error: {e}"
            ),
        )

    shots_df = _get_shots_clean_df()
    title = f"{our} vs {opp} • {season}"
    png = render_shot_heatmap_png(
        shots_df=shots_df,
        season=season,
        our_team=our,
        opp_team=opp,
        shot_type=shot_type,
        zone=zone,
        title=title,
    )
    caption = f"Shot Heatmap • {our} vs {opp} • {season}"
    return {"caption": caption, "image_base64": png_bytes_to_base64(png)}

@app.get("/export/shotplan.pdf", dependencies=[Depends(require_role("export"))])
def export_shotplan_pdf(
    season: str = Query(...),
    our: str = Query(...),
    opp: str = Query(...),
    k: int = Query(5, ge=1, le=10),
    w_off: float = Query(0.7, ge=0, le=1),
    shot_type: Optional[str] = Query(None),
    zone: Optional[str] = Query(None),
    max_shots: int = Query(35000, ge=1000, le=250000),
) -> StreamingResponse:
    """Download the matchup’s ranked shots and court map. Shot-type and zone filters apply to the map."""
    from application.api_coordination.shot_data_guard import require_valid_shot_data
    require_valid_shot_data()
    try:
        from application.recommendation_services.export_shotplan_pdf import build_shotplan_pdf
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"export_shotplan_pdf.py missing or failed to import. Error: {e}",
        )

    our_n = _normalize_shot_team_abbr(our)
    opp_n = _normalize_shot_team_abbr(opp)

    try:
        pdf_bytes, filename = build_shotplan_pdf(
            season=season,
            our=our_n,
            opp=opp_n,
            k=int(k),
            w_off=float(w_off),
            shot_type=shot_type,
            zone=zone,
            max_shots=max_shots,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return StreamingResponse(
        pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

# Routers (must be registered AFTER app/rec/meta are defined)

app.include_router(create_pdf_router(rec, VALID_SEASONS, VALID_TEAMS, TEAM_NAMES))
if rec is not None:
    app.include_router(create_export_report_router(rec, VALID_SEASONS, VALID_TEAMS, SYNERGY_CSV))

# SCRUM-627: analysts browse and export the play-by-play shot dataset in the Data Explorer.
app.include_router(create_shot_explorer_router(ShotExplorerService(default_shot_loader)))

# SCRUM-629: analysts build a late-game (clutch) report for a matchup from the same shots.
app.include_router(create_clutch_report_router(default_shot_loader))

# SCRUM-825: coaches see where a player made shots against the opponent.
app.include_router(create_player_shots_router(lambda: _get_shots_clean_df()))


def _after_synergy_reload(loaded: BaselineRecommender, predictions: Optional[pd.DataFrame]) -> None:
    """SCRUM-490: refresh what was derived from the old tables, in place."""
    global ML_PRED_DF
    VALID_SEASONS[:] = sorted(loaded.team_df["SEASON"].dropna().unique().tolist())
    RECOMMENDATION_SEASONS[:] = recommendation_seasons(VALID_SEASONS)
    VALID_TEAMS[:] = sorted(loaded.team_df["TEAM_ABBREVIATION"].dropna().unique().tolist())
    VALID_PLAYTYPES[:] = sorted(loaded.team_df["PLAY_TYPE"].dropna().unique().tolist())
    names = loaded.team_df[["TEAM_ABBREVIATION", "TEAM_NAME"]].dropna().drop_duplicates()
    TEAM_NAMES.clear()
    TEAM_NAMES.update({r["TEAM_ABBREVIATION"]: r["TEAM_NAME"] for _, r in names.iterrows()})
    ML_PRED_DF = predictions
    # Context ML keeps its own references; point them at the reloaded data.
    from domain.context_ml_recommendation import ml_context_recommender

    ml_context_recommender._rec = loaded
    ml_context_recommender._ML_PRED_DF = None
    data_quality_gate.refresh()


def _after_pbp_reload() -> None:
    """SCRUM-491: shot views that read the cleaned file pick up the checked one."""
    from domain.shot_analysis.shot_ml_models import clear_shots_clean_cache
    from domain.shot_analysis.shot_quality import clear_shot_data_quality
    from infrastructure.data_access.shot_plot_data import clear_shot_plot_cache

    clear_shot_plot_cache()
    clear_shots_clean_cache()
    clear_shot_data_quality()


# SCRUM-490/491: analysts reload the Synergy source or the shot data without a restart.
app.include_router(create_data_reload_router(
    SynergyReloadService(rec, ML_PRED_CSV, EXPECTED_SEASONS, EXPECTED_TEAMS, _after_synergy_reload)
    if rec is not None else None,
    PbpReloadService(on_reloaded=_after_pbp_reload),
))

# SCRUM-494: analysts search endpoint activity; every signed-in call is recorded.
app.include_router(create_request_log_router())
install_request_logging(app)

# Install last so preflight and early readiness/auth errors keep their CORS
# headers. Browser clients can then read the actual service error.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Data-Quality", "X-Dataset-Version", "X-Dataset-Versions", "X-Aggregation-Version", "X-Season-Phase"],
)
