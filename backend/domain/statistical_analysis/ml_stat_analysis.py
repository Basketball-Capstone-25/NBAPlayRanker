"""Measure play-type distributions, correlations and model results across seasons."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import RFE, SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from domain.baseline_recommendation import baseline_recommender
from infrastructure.model_management import FEATURE_COLS, TARGET_COL


@dataclass
class _Cache:
    n_splits: int
    min_poss: int
    payload: Dict[str, Any]
    input_signature: str


_CACHE: Optional[_Cache] = None

ANALYSIS_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "cache" / "ml_analysis_cache.json"
SCHEMA_VERSION = "ml_analysis_v3_regular_season"


@lru_cache(maxsize=1)
def _analysis_build_id() -> str:
    """Identify the aggregation, analysis recipe and numerical libraries that produced a result."""
    recipe = hashlib.sha256(Path(__file__).read_bytes())
    recipe.update(Path(baseline_recommender.__file__).read_bytes())
    recipe.update(json.dumps([FEATURE_COLS, TARGET_COL, np.__version__, pd.__version__,
                              sklearn.__version__, scipy.__version__]).encode())
    return recipe.hexdigest()


def _analysis_signature(team_df: pd.DataFrame, league_df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for frame in (team_df, league_df):
        metadata = {key: frame.attrs.get(key) for key in ("dataset_version", "aggregation_version", "season_phase")}
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        digest.update(json.dumps(list(frame.columns)).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def _read_disk_cache(n_splits: int, min_poss: int, input_signature: str) -> Optional[Dict[str, Any]]:
    # A custom query can replace the runtime cache. The default packaged with
    # the image stays available until it no longer matches the loaded tables.
    for path in (ANALYSIS_CACHE_PATH, ANALYSIS_CACHE_PATH.with_name("ml_analysis_default.json")):
        payload = _read_cached_result(path, n_splits, min_poss, input_signature)
        if payload is not None:
            return payload
    return None


def _read_record(path: Path, n_splits: int, min_poss: int) -> Optional[dict]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("payload"), dict):
        return None
    if (raw.get("schema_version"), raw.get("build_id"), raw.get("n_splits"), raw.get("min_poss")) != (
        SCHEMA_VERSION, _analysis_build_id(), n_splits, min_poss
    ):
        return None
    return raw


def _read_cached_result(path: Path, n_splits: int, min_poss: int, input_signature: str) -> Optional[Dict[str, Any]]:
    raw = _read_record(path, n_splits, min_poss)
    return raw["payload"] if raw is not None and raw.get("input_signature") == input_signature else None


def load_api_analysis_tables(csv: Path) -> Tuple[baseline_recommender.BaselineRecommender, Optional[_Cache]]:
    """Bind the image default to the exact local tables when loading a verified CSV at startup."""
    tables = baseline_recommender.BaselineRecommender(str(csv))
    raw = _read_record(ANALYSIS_CACHE_PATH.with_name("ml_analysis_default.json"), 5, 25)
    if raw is None:
        return tables, None
    payload = raw["payload"]
    dataset = payload.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(payload.get("model_selection"), dict):
        return tables, None
    # Fresh tables were built here from these exact source bytes. Hardware may round a
    # derived float differently. Bind once, before any caller can change either table.
    origin = (dataset.get("dataset_version"), dataset.get("aggregation_version"),
              dataset.get("season_phase"), dataset.get("min_poss_filter"))
    if origin != (
        tables.raw_df.attrs["dataset_version"], baseline_recommender.AGGREGATION_VERSION,
        baseline_recommender.SEASON_PHASE, 25
    ):
        return tables, None
    return tables, _Cache(5, 25, payload, _analysis_signature(tables.team_df, tables.league_df))


def _write_disk_cache(n_splits: int, min_poss: int, payload: Dict[str, Any], input_signature: str) -> None:
    try:
        ANALYSIS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ANALYSIS_CACHE_PATH.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "build_id": _analysis_build_id(),
                    "input_signature": input_signature,
                    "n_splits": int(n_splits),
                    "min_poss": int(min_poss),
                    "payload": payload,
                }
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def _summary_stats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: float("nan") for k in ["min", "p25", "median", "p75", "max", "mean", "std"]}
    return {
        "min": float(np.min(x)),
        "p25": float(np.quantile(x, 0.25)),
        "median": float(np.quantile(x, 0.50)),
        "p75": float(np.quantile(x, 0.75)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
    }


def _histogram(x: np.ndarray, bins: int = 20) -> Dict[str, Any]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(x, bins=bins)
    return {"bins": [float(e) for e in edges.tolist()], "counts": [int(c) for c in counts.tolist()]}


def _corr_matrix(df: pd.DataFrame, cols: List[str]) -> Dict[str, Any]:
    sub = df[cols].astype(float)
    corr = sub.corr(method="pearson").fillna(0.0)
    return {"labels": cols, "matrix": [[float(v) for v in row] for row in corr.to_numpy().tolist()]}


def _feature_target_corr(df: pd.DataFrame, feature_cols: List[str], target_col: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    y = df[target_col].astype(float)
    for c in feature_cols:
        x = df[c].astype(float)
        v = float(x.corr(y)) if x.notna().any() and y.notna().any() else 0.0
        out.append({"feature": c, "corr": v, "abs": abs(v)})
    out.sort(key=lambda r: r["abs"], reverse=True)
    return out


def _correlation_prune(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_corr: List[Dict[str, Any]],
    threshold: float = 0.90,
) -> Dict[str, Any]:
    abs_target = {r["feature"]: float(r["abs"]) for r in target_corr}
    corr = df[feature_cols].astype(float).corr().abs().fillna(0.0)

    kept = set(feature_cols)
    dropped: List[str] = []

    while True:
        cols = [c for c in feature_cols if c in kept]
        if len(cols) < 2:
            break
        cmat = corr.loc[cols, cols].to_numpy(copy=True)
        np.fill_diagonal(cmat, 0.0)
        max_val = float(cmat.max())
        if max_val <= threshold:
            break
        idx = np.unravel_index(np.argmax(cmat),cmat.shape)
        f1, f2 = cols[idx[0]], cols[idx[1]]
        drop = f2 if abs_target.get(f1, 0.0) >= abs_target.get(f2, 0.0) else f1
        if drop in kept:
            kept.remove(drop)
            dropped.append(drop)

    return {"threshold": float(threshold), "kept": sorted(list(kept)), "dropped": dropped}


def _walk_forward_folds(seasons: List[str], n_splits: int) -> List[Tuple[List[str], str]]:
    seasons = sorted(seasons)
    start = max(1, len(seasons) - n_splits)
    folds: List[Tuple[List[str], str]] = []
    for j in range(start, len(seasons)):
        test_season = seasons[j]
        train_seasons = seasons[:j]
        if train_seasons:
            folds.append((train_seasons, test_season))
    return folds


def compute_ml_analysis(
    team_df: pd.DataFrame,
    league_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    min_poss: int = 25,
    force_refresh: bool = False,
    features_only: bool = False,
    packaged_default: Optional[_Cache] = None,
) -> Dict[str, Any]:
    """Analyze qualified offensive play-type rows and reuse results for matching source data, possession cutoff and fold count."""
    global _CACHE
    input_signature = _analysis_signature(team_df, league_df)

    if not features_only and not force_refresh:
        requested = (n_splits, min_poss, input_signature)
        for entry in (_CACHE, packaged_default):
            if entry is not None and (entry.n_splits, entry.min_poss, entry.input_signature) == requested:
                return entry.payload
        disk_payload = _read_disk_cache(n_splits=n_splits, min_poss=min_poss, input_signature=input_signature)
        if disk_payload:
            _CACHE = _Cache(n_splits=n_splits, min_poss=min_poss, payload=disk_payload, input_signature=input_signature)
            return disk_payload

    off = team_df[team_df["SIDE"] == "offense"].copy()

    league_off = (
        league_df[league_df["SIDE"] == "offense"][["SEASON", "PLAY_TYPE", "PPP", "RELIABILITY_WEIGHT"]]
        .rename(columns={"PPP": "PPP_LEAGUE", "RELIABILITY_WEIGHT": "REL_LEAGUE"})
        .copy()
    )

    df = off.merge(league_off, on=["SEASON", "PLAY_TYPE"], how="left")
    df = df[df["POSS"].astype(float) >= float(min_poss)].copy()

    needed = ["SEASON", TARGET_COL, "PPP_LEAGUE"] + FEATURE_COLS
    df = df.dropna(subset=needed).reset_index(drop=True)

    dataset = {
        "dataset_version": team_df.attrs.get("dataset_version"),
        "aggregation_version": team_df.attrs.get("aggregation_version"),
        "season_phase": team_df.attrs.get("season_phase"),
        "rows_after_filters": int(len(df)),
        "min_poss_filter": int(min_poss),
        "n_seasons": int(df["SEASON"].nunique()),
        "seasons": sorted(df["SEASON"].unique().tolist()),
        "n_teams": int(df["TEAM_ABBREVIATION"].nunique()),
        "n_play_types": int(df["PLAY_TYPE"].nunique()),
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
    }

    eda = {
        "poss": _summary_stats(df["POSS"].to_numpy(dtype=float)),
        "ppp": _summary_stats(df[TARGET_COL].to_numpy(dtype=float)),
        "hist_poss": _histogram(df["POSS"].to_numpy(dtype=float), bins=20),
        "hist_ppp": _histogram(df[TARGET_COL].to_numpy(dtype=float), bins=20),
        "missing_counts": {c: int(df[c].isna().sum()) for c in needed},
    }

    corr_cols = FEATURE_COLS + [TARGET_COL, "PPP_LEAGUE"]
    correlations = _corr_matrix(df, corr_cols)
    target_corr = _feature_target_corr(df, FEATURE_COLS, TARGET_COL)
    corr_prune = _correlation_prune(df, FEATURE_COLS, target_corr, threshold=0.90)

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=float)
    groups = df["SEASON"].astype(str).to_numpy()

    n_unique_seasons = int(df["SEASON"].nunique())
    actual_splits = min(n_splits, n_unique_seasons)

    summary = {
        "dataset": dataset,
        "eda": eda,
        "correlations": correlations,
        "target_feature_corr": target_corr,
    }
    if actual_splits < 2:
        summary["feature_selection"] = {
            "correlation_filter": corr_prune,
            "select_k_best": {"k": 0, "selected": [], "scores": []},
            "rfe": {"selected": [], "ranking": []},
        }
        if features_only:
            return summary
        payload = {
            **summary,
            "model_selection": {
                "tuning": {
                    "cv": "Not enough distinct seasons for GroupKFold tuning.",
                    "features_used": corr_prune["kept"] if corr_prune.get("kept") else FEATURE_COLS,
                    "ridge": None,
                    "random_forest": None,
                    "gradient_boosting": None,
                },
                "notes": [
                    "Statistical analysis loaded, but tuning was skipped because fewer than 2 distinct seasons were available after filtering.",
                ],
            },
        }
        _write_disk_cache(n_splits=n_splits, min_poss=min_poss, payload=payload, input_signature=input_signature)
        _CACHE = _Cache(n_splits=n_splits, min_poss=min_poss, payload=payload, input_signature=input_signature)
        return payload

    skb = SelectKBest(score_func=f_regression, k=min(6, X.shape[1]))
    skb.fit(X, y)
    skb_scores = [{"feature": FEATURE_COLS[i], "score": float(skb.scores_[i])} for i in range(len(FEATURE_COLS))]
    skb_scores.sort(key=lambda r: r["score"], reverse=True)
    skb_selected = [FEATURE_COLS[i] for i, keep in enumerate(skb.get_support()) if keep]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    rfe = RFE(estimator=Ridge(alpha=1.0), n_features_to_select=min(6, len(FEATURE_COLS)))
    rfe.fit(Xs, y)
    rfe_selected = [FEATURE_COLS[i] for i, keep in enumerate(rfe.get_support()) if keep]
    rfe_ranking = [{"feature": FEATURE_COLS[i], "rank": int(rfe.ranking_[i])} for i in range(len(FEATURE_COLS))]

    summary["feature_selection"] = {
        "correlation_filter": corr_prune,
        "select_k_best": {"k": int(skb.k), "selected": skb_selected, "scores": skb_scores},
        "rfe": {"selected": rfe_selected, "ranking": sorted(rfe_ranking, key=lambda r: r["rank"])},
    }

    # The analyst's feature charts do not use model tuning scores.
    if features_only:
        return summary

    gkf = GroupKFold(n_splits=actual_splits)
    model_features = corr_prune["kept"] if corr_prune.get("kept") else FEATURE_COLS
    X_m = df[model_features].to_numpy(dtype=float)

    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
    ridge_search = GridSearchCV(
        ridge_pipe,
        param_grid={"model__alpha": [0.1, 1.0, 10.0, 50.0]},
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        n_jobs=1,
        pre_dispatch=1,
    )
    ridge_search.fit(X_m, y, groups=groups)

    rf_search = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=1),
        param_grid={"n_estimators": [150], "min_samples_leaf": [2, 5], "max_depth": [None, 10]},
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        n_jobs=1,
        pre_dispatch=1,
    )
    rf_search.fit(X_m, y, groups=groups)

    gbr_search = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid={"n_estimators": [150, 250], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        n_jobs=1,
        pre_dispatch=1,
    )
    gbr_search.fit(X_m, y, groups=groups)

    tuning = {
        "cv": "GroupKFold by season (prevents leakage)",
        "features_used": model_features,
        "ridge": {
            "best_params": {"alpha": float(ridge_search.best_params_["model__alpha"])},
            "best_rmse": float(-ridge_search.best_score_),
        },
        "random_forest": {
            "best_params": {
                "n_estimators": int(rf_search.best_params_["n_estimators"]),
                "min_samples_leaf": int(rf_search.best_params_["min_samples_leaf"]),
                "max_depth": None if rf_search.best_params_["max_depth"] is None else int(rf_search.best_params_["max_depth"]),
            },
            "best_rmse": float(-rf_search.best_score_),
        },
        "gradient_boosting": {
            "best_params": {
                "n_estimators": int(gbr_search.best_params_["n_estimators"]),
                "learning_rate": float(gbr_search.best_params_["learning_rate"]),
                "max_depth": int(gbr_search.best_params_["max_depth"]),
            },
            "best_rmse": float(-gbr_search.best_score_),
        },
    }

    payload = {
        **summary,
        "model_selection": {
            "tuning": tuning,
            "notes": [
                "Tuning RMSE is from GroupKFold cross-validation during hyperparameter search.",
                "Holdout RMSE (Model Performance page) is a stricter test: train on earlier seasons, test on later seasons.",
                "Because holdout is harder, its RMSE can be higher than the tuning RMSE (this is expected).",
                "We choose the deployed model using holdout generalization, not the tuning score.",
            ],
        },
    }

    _write_disk_cache(n_splits=n_splits, min_poss=min_poss, payload=payload, input_signature=input_signature)
    _CACHE = _Cache(n_splits=n_splits, min_poss=min_poss, payload=payload, input_signature=input_signature)
    return payload
