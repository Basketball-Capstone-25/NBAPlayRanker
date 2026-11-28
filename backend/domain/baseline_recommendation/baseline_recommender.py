"""Prepare regular-season play-type tables and rank a team’s options against a defensive profile."""

import pandas as pd
from infrastructure.data_access.dataset_metadata import read_versioned_csv
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Tuple

from domain.baseline_recommendation.interfaces import IBaselineRecommender

AGGREGATION_VERSION = "synergy_regular_season_v2"
SEASON_PHASE = "regular_season"

# These possession-based rates overlap. They are not mutually exclusive outcomes.
POSSESSION_RATE_COLS = [
    "SCORE_POSS_PCT", "TOV_POSS_PCT", "SF_POSS_PCT", "FT_POSS_PCT", "PLUSONE_POSS_PCT",
]
WEIGHT_COLS = [
    "PPP",
    "FG_PCT",
    "EFG_PCT",
    "SCORE_POSS_PCT",
    "TOV_POSS_PCT",
    "SF_POSS_PCT",
    "FT_POSS_PCT",
    "PLUSONE_POSS_PCT",
]


def regular_season_rows(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Select an identified regular season before counting player-ending plays."""
    required = {
        "SEASON", "SEASON_ID", "PLAYER_ID", "TEAM_ABBREVIATION", "TEAM_NAME",
        "PLAY_TYPE", "TYPE_GROUPING", "GP", "POSS", "PTS", "FGM", "FGA", "EFG_PCT",
        *POSSESSION_RATE_COLS,
    }
    missing = sorted(required - set(raw_df.columns))
    if missing:
        raise ValueError(f"Play-type source is missing columns: {', '.join(missing)}")
    phase = raw_df["SEASON_ID"].astype(str)
    frame = raw_df.loc[phase.str.fullmatch(r"2\d{4}")].copy()
    if frame.empty:
        raise ValueError("Play-type source has no regular-season rows.")
    years = frame["SEASON_ID"].astype(str).str[1:].astype(int)
    labels = years.map(lambda year: f"{year}-{(year + 1) % 100:02d}")
    if not frame["SEASON"].eq(labels).all():
        raise ValueError("SEASON and regular-season SEASON_ID must agree.")
    keys = ["SEASON", "PLAYER_ID", "TEAM_ABBREVIATION", "PLAY_TYPE", "TYPE_GROUPING"]
    if frame[keys].isna().any().any():
        raise ValueError("Play-type source requires known player, team, season and play-type keys.")
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate player / team / play-type rows would double-count possessions.")
    if "ENTITY_TYPE" in frame and not frame["ENTITY_TYPE"].eq("Player").all():
        raise ValueError("Play-type aggregation requires player rows without team-total duplicates.")
    if not frame["TYPE_GROUPING"].isin(["Offensive", "Defensive"]).all():
        raise ValueError("Play-type source contains an unknown offense/defense grouping.")
    counts = frame[["GP", "POSS", "PTS", "FGM", "FGA"]].to_numpy(dtype=float)
    rates = frame[["EFG_PCT", *POSSESSION_RATE_COLS]].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or not np.isfinite(rates).all():
        raise ValueError("Play-type counts and rates must be finite.")
    if (counts < 0).any() or not np.equal(counts, np.floor(counts)).all() or (frame["POSS"] <= 0).any() or (frame["FGM"] > frame["FGA"]).any():
        raise ValueError("Play-type counts must be valid and possessions positive.")
    if (rates < 0).any() or (rates[:, 0] > 1.5).any() or (rates[:, 1:] > 1).any():
        raise ValueError("Play-type source contains an invalid rate.")
    return frame


def _grouped_rates(frame: pd.DataFrame, group_cols: list) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sum counts per group and keep each rate's denominator; rounded eFG is weighted by attempts.

    Column sums replace a per-group Python function (SCRUM-989); the results are
    the same, but building the tables takes a fraction of the time.
    """
    work = frame[group_cols].copy()
    for column in ("GP", "POSS", "PTS", "FGM", "FGA"):
        if column in frame:
            work[column] = frame[column].astype(float)
    work["_EFG_X_FGA"] = frame["EFG_PCT"] * frame["FGA"]
    for column in POSSESSION_RATE_COLS:
        work[f"_{column}_X_POSS"] = frame[column] * frame["POSS"]
    sums = work.groupby(group_cols, as_index=False).sum()
    poss, fga = sums["POSS"], sums["FGA"]
    rates = pd.DataFrame(index=sums.index)
    rates["PPP"] = (sums["PTS"] / poss).where(poss > 0)
    rates["FG_PCT"] = (sums["FGM"] / fga).where(fga > 0)
    rates["EFG_PCT"] = (sums["_EFG_X_FGA"] / fga).where(fga > 0)
    for column in POSSESSION_RATE_COLS:
        rates[column] = (sums[f"_{column}_X_POSS"] / poss).where(poss > 0)
    return sums, rates


def build_team_playtype_tables(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate regular-season player rows without mixing playoff samples."""
    df = regular_season_rows(raw_df)

    # Map Synergy's TYPE_GROUPING to a simple SIDE flag.
    df["SIDE"] = df["TYPE_GROUPING"].str.lower().map(
        {"offensive": "offense", "defensive": "defense"}
    )

    group_cols = ["SEASON", "TEAM_ABBREVIATION", "TEAM_NAME", "PLAY_TYPE", "SIDE"]
    sums, rates = _grouped_rates(df, group_cols)
    team_df = sums[group_cols].copy()
    # GP is retained for older exports: it is player appearances, NOT team games.
    team_df["GP"] = sums["GP"]
    team_df["POSS"] = sums["POSS"]
    team_df["POSS_PCT"] = np.nan  # recomputed below
    team_df = pd.concat([team_df, rates], axis=1)
    # Raw sums for simple context/debug
    team_df["PTS"] = sums["PTS"]
    team_df["FGM"] = sums["FGM"]
    team_df["FGA"] = sums["FGA"]

    # Recompute POSS_PCT as the fraction of a team's total possessions
    # that go to each play type (per season/team/side).
    team_totals = team_df.groupby(["SEASON", "TEAM_ABBREVIATION", "SIDE"])["POSS"].transform("sum")
    team_df["POSS_PCT"] = team_df["POSS"] / team_totals
    team_df.attrs.update(raw_df.attrs)
    team_df.attrs.update(aggregation_version=AGGREGATION_VERSION, season_phase=SEASON_PHASE)

    return team_df

def add_team_reliability_weights(team_df: pd.DataFrame) -> pd.DataFrame:
    """Add RELIABILITY_WEIGHT in [0, 1] based on log1p(POSS)."""
    result = team_df.copy()
    max_log = np.log1p(result["POSS"]).max()
    result["RELIABILITY_WEIGHT"] = np.log1p(result["POSS"]) / max_log if max_log > 0 else 0.0
    return result

# Shrinkage strength k is estimated from the data (SCRUM-980). Bounds keep a
# play type with very few teams or almost no between-team spread usable.
SHRINK_K_MIN = 50.0
SHRINK_K_MAX = 5000.0
MIN_TEAMS_PER_SEASON = 10


def _possession_variance(team_df: pd.DataFrame) -> pd.Series:
    """Approximate the variance of points on one possession.

    Season totals have no possession-level points, so assume every scoring
    possession is worth PPP / SCORE_POSS_PCT points. Then E[points^2] is
    PPP^2 / SCORE_POSS_PCT and the variance is PPP^2 * (1 / SCORE_POSS_PCT - 1).
    """
    score_rate = pd.to_numeric(team_df["SCORE_POSS_PCT"], errors="coerce").clip(lower=1e-6)
    ppp = pd.to_numeric(team_df["PPP"], errors="coerce")
    return ppp ** 2 * (1.0 / score_rate - 1.0)


def estimate_shrinkage_k(team_df: pd.DataFrame) -> pd.DataFrame:
    """Estimate k for possessions / (possessions + k), per play type and side.

    k = average per-possession variance / between-team variance. The
    between-team variance is the possession-weighted spread of team PPP in a
    season minus the spread expected from sampling noise alone, averaged over
    seasons. This is the method-of-moments empirical Bayes estimate.
    """
    frame = team_df.assign(_VAR=_possession_variance(team_df))
    frame = frame[(frame["POSS"] > 0) & frame["_VAR"].notna() & frame["PPP"].notna()]
    rows = []
    for (play_type, side), group in frame.groupby(["PLAY_TYPE", "SIDE"]):
        spreads = []
        for _, season in group.groupby("SEASON"):
            if len(season) < MIN_TEAMS_PER_SEASON:
                continue
            weights = season["POSS"]
            mean = np.average(season["PPP"], weights=weights)
            observed = np.average((season["PPP"] - mean) ** 2, weights=weights)
            noise = np.average(season["_VAR"] / season["POSS"], weights=weights)
            spreads.append(observed - noise)
        sigma2 = float(np.average(group["_VAR"], weights=group["POSS"]))
        tau2 = float(np.mean(spreads)) if spreads else 0.0
        k = SHRINK_K_MAX if tau2 <= 0 else float(np.clip(sigma2 / tau2, SHRINK_K_MIN, SHRINK_K_MAX))
        rows.append({"PLAY_TYPE": play_type, "SIDE": side, "SHRINK_K": k})
    return pd.DataFrame(rows, columns=["PLAY_TYPE", "SIDE", "SHRINK_K"])


def add_shrinkage_weights(team_df: pd.DataFrame) -> pd.DataFrame:
    """Add SHRINK_K and SHRINK_WEIGHT = POSS / (POSS + SHRINK_K) to each team row.

    RELIABILITY_WEIGHT is kept as it is: the saved ML model uses it as a feature.
    """
    k = estimate_shrinkage_k(team_df)
    result = team_df.drop(columns=["SHRINK_K", "SHRINK_WEIGHT"], errors="ignore").merge(
        k, on=["PLAY_TYPE", "SIDE"], how="left"
    )
    result["SHRINK_K"] = result["SHRINK_K"].fillna(SHRINK_K_MAX)
    result["SHRINK_WEIGHT"] = result["POSS"] / (result["POSS"] + result["SHRINK_K"])
    result.attrs.update(team_df.attrs)
    return result

def build_league_averages(team_df: pd.DataFrame) -> pd.DataFrame:
    """Build league-average stats per (SEASON, PLAY_TYPE, SIDE)."""
    group_cols = ["SEASON", "PLAY_TYPE", "SIDE"]
    sums, rates = _grouped_rates(team_df, group_cols)
    league_df = sums[group_cols].copy()
    league_df["LEAGUE_POSS"] = sums["POSS"]
    league_df["PTS"] = sums["PTS"]
    league_df["FGA"] = sums["FGA"]
    league_df = pd.concat([league_df, rates], axis=1)

    max_log = np.log1p(league_df["LEAGUE_POSS"]).max()
    league_df["RELIABILITY_WEIGHT"] = np.log1p(league_df["LEAGUE_POSS"]) / max_log if max_log > 0 else 0.0
    league_df.attrs.update(team_df.attrs)
    return league_df

def prepare_baseline_tables(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Full baseline ETL pipeline:"""
    team_df = build_team_playtype_tables(raw_df)
    team_df = add_team_reliability_weights(team_df)
    team_df = add_shrinkage_weights(team_df)
    league_df = build_league_averages(team_df)
    return team_df, league_df

def with_shrink_weight(frame: pd.DataFrame) -> pd.DataFrame:
    """Return team rows that carry SHRINK_WEIGHT.

    Tables built without add_shrinkage_weights (for example in small tests)
    fall back to their RELIABILITY_WEIGHT and an unknown k.
    """
    if "SHRINK_WEIGHT" in frame.columns:
        return frame
    return frame.assign(SHRINK_WEIGHT=frame["RELIABILITY_WEIGHT"], SHRINK_K=np.nan)


RANK_BY_OPTIONS = ("ppp", "edge")


def validate_rank_by(rank_by: str) -> str:
    """Return a supported ranking order, or raise ValueError."""
    value = str(rank_by or "ppp").strip().lower()
    if value not in RANK_BY_OPTIONS:
        raise ValueError(f"Unknown rank_by '{rank_by}'. Use one of {list(RANK_BY_OPTIONS)}.")
    return value


def rank_playtypes_baseline(
    team_df: pd.DataFrame,
    league_df: pd.DataFrame,
    season: str,
    our_team: str,
    opp_team: str,
    k: int = 5,
    w_off: float = 0.5,
    w_def: float = 0.5,
    rank_by: str = "ppp",
) -> pd.DataFrame:
    """Rank play types for a matchup using an explainable baseline model.

    rank_by="ppp" (default) orders by predicted PPP; rank_by="edge" orders by
    how far the prediction sits above the league average for that play type.
    """
    rank_by = validate_rank_by(rank_by)
    valid_seasons = set(team_df["SEASON"].unique())
    # SCRUM-987: several seasons ("2023-24,2024-25") are pooled by possessions.
    from domain.baseline_recommendation.season_pooling import parse_seasons, pool_seasons

    seasons = parse_seasons(season)
    unknown = [s for s in seasons if s not in valid_seasons]
    if not seasons or unknown:
        raise ValueError(f"Unknown season '{season}'. Valid seasons: {sorted(valid_seasons)}")
    if len(seasons) > 1:
        team_df, league_df = pool_seasons(team_df, seasons)
    season = team_df["SEASON"].iloc[0] if len(seasons) > 1 else seasons[0]

    valid_teams = set(team_df["TEAM_ABBREVIATION"].unique())
    if our_team not in valid_teams:
        raise ValueError(f"Unknown our_team '{our_team}'.")
    if opp_team not in valid_teams:
        raise ValueError(f"Unknown opp_team '{opp_team}'.")
    if our_team == opp_team:
        raise ValueError("Our team and opponent must be different.")
    if not np.isfinite([w_off, w_def]).all() or min(w_off, w_def) < 0 or not np.isclose(w_off + w_def, 1):
        raise ValueError("Offense and defense weights must be nonnegative and sum to one.")
    if not (1 <= k <= 10):
        raise ValueError("k must be between 1 and 10.")
    off = team_df.query(
        "SEASON == @season and TEAM_ABBREVIATION == @our_team and SIDE == 'offense'"
    ).copy()

    deff = team_df.query(
        "SEASON == @season and TEAM_ABBREVIATION == @opp_team and SIDE == 'defense'"
    ).copy()

    if off.empty or deff.empty:
        raise ValueError("No data for this matchup (offense or defense table is empty).")
    league_off = league_df.query(
        "SEASON == @season and SIDE == 'offense'"
    )[["PLAY_TYPE", "PPP"]].rename(columns={"PPP": "PPP_LEAGUE_OFF"})

    league_def = league_df.query(
        "SEASON == @season and SIDE == 'defense'"
    )[["PLAY_TYPE", "PPP"]].rename(columns={"PPP": "PPP_LEAGUE_DEF"})

    off = with_shrink_weight(off)
    deff = with_shrink_weight(deff)

    # Keep only the defense columns we need (makes merge cleaner)
    deff_subset = deff[
        [
            "PLAY_TYPE",
            "PPP",
            "POSS",
            "POSS_PCT",
            "RELIABILITY_WEIGHT",
            "SHRINK_WEIGHT",
            "SHRINK_K",
            "FG_PCT",
            "EFG_PCT",
            "SCORE_POSS_PCT",
            "TOV_POSS_PCT",
        ]
    ].copy()
    merged = off.merge(
        deff_subset,
        on="PLAY_TYPE",
        suffixes=("_OFF", "_DEF"),
    )

    # "FG_PCT" from offense becomes FG_PCT_OFF explicitly (the merge won't suffix it
    # if the defense subset also contains FG_PCT — so we force clarity).
    if "FG_PCT" in merged.columns:
        merged = merged.rename(columns={"FG_PCT": "FG_PCT_OFF"})

    # Add league anchors per play type
    merged = merged.merge(league_off, on="PLAY_TYPE", how="left")
    merged = merged.merge(league_def, on="PLAY_TYPE", how="left")
    #
    # PPP_SHRUNK = W * PPP_TEAM + (1-W) * PPP_LEAGUE, with W = POSS / (POSS + k)
    rel_off = merged["SHRINK_WEIGHT_OFF"]
    rel_def = merged["SHRINK_WEIGHT_DEF"]

    merged["PPP_OFF_SHRUNK"] = rel_off * merged["PPP_OFF"] + (1 - rel_off) * merged["PPP_LEAGUE_OFF"]
    merged["PPP_DEF_SHRUNK"] = rel_def * merged["PPP_DEF"] + (1 - rel_def) * merged["PPP_LEAGUE_DEF"]
    #
    # A defense that allows more points should raise, not lower, the offensive score.
    # This weighted historical estimate is not a validated pre-game forecast.
    merged["PPP_PRED"] = (
        float(w_off) * merged["PPP_OFF_SHRUNK"]
        + float(w_def) * merged["PPP_DEF_SHRUNK"]
    )

    # League reference: what a typical team gets from this play type with the
    # same offence/defence weights. Edge is how far this matchup sits above it.
    merged["PPP_LEAGUE_REF"] = (
        float(w_off) * merged["PPP_LEAGUE_OFF"]
        + float(w_def) * merged["PPP_LEAGUE_DEF"]
    )
    merged["EDGE"] = merged["PPP_PRED"] - merged["PPP_LEAGUE_REF"]

    # A descriptive difference between historical profiles, not a matchup advantage.
    merged["PPP_GAP"] = merged["PPP_OFF_SHRUNK"] - merged["PPP_DEF_SHRUNK"]
    # Predicted PPP is the default order. Edge is an option that shows which
    # play types beat the league average the most in this matchup.
    sort_cols = ["PPP_PRED", "EDGE", "POSS_OFF"] if rank_by == "ppp" else ["EDGE", "PPP_PRED", "POSS_OFF"]
    merged = merged.sort_values(sort_cols, ascending=[False, False, False])

    def build_rationale(row: pd.Series) -> str:
        gap = float(row["PPP_GAP"])
        gap_str = f"+{gap:.3f}" if gap >= 0 else f"{gap:.3f}"
        rel_off = float(row["SHRINK_WEIGHT_OFF"])
        rel_def = float(row["SHRINK_WEIGHT_DEF"])
        edge = float(row["EDGE"])
        return (
            f"{row['PLAY_TYPE']}: Edge {edge:+.3f} vs the league average of {row['PPP_LEAGUE_REF']:.3f}. "
            f"Pred {row['PPP_PRED']:.3f} PPP. "
            f"Our(off) {row['PPP_OFF_SHRUNK']:.3f} vs Opp(allowed) {row['PPP_DEF_SHRUNK']:.3f} ({gap_str}). "
            f"Shrink weight off={rel_off:.2f}, def={rel_def:.2f}. "
            "Regular-season historical estimate. "
            "Game context was not used: score margin, period and clock do not affect this baseline ranking."
        )

    merged["RATIONALE"] = merged.apply(build_rationale, axis=1)
    #
    # These columns are used by the updated frontend Matchup/Baseline page to show a full breakdown.
    cols = [
        "PLAY_TYPE",
        "PPP_PRED",
        "EDGE",
        "PPP_LEAGUE_REF",
        "PPP_OFF_SHRUNK",
        "PPP_DEF_SHRUNK",
        "PPP_GAP",
        "PPP_LEAGUE_OFF",
        "PPP_LEAGUE_DEF",
        "SHRINK_WEIGHT_OFF",
        "SHRINK_WEIGHT_DEF",
        "SHRINK_K_OFF",
        "SHRINK_K_DEF",
        "RELIABILITY_WEIGHT_OFF",
        "RELIABILITY_WEIGHT_DEF",
        "POSS_OFF",
        "POSS_DEF",
        "POSS_PCT_OFF",
        "POSS_PCT_DEF",
        "FG_PCT_OFF",
        "EFG_PCT_OFF",
        "EFG_PCT_DEF",
        "SCORE_POSS_PCT_OFF",
        "SCORE_POSS_PCT_DEF",
        "TOV_POSS_PCT_OFF",
        "TOV_POSS_PCT_DEF",
        "RATIONALE",
    ]

    cols = [c for c in cols if c in merged.columns]
    return merged.head(k)[cols].reset_index(drop=True)

class BaselineRecommender(IBaselineRecommender):
    """Serve matchup rankings from precomputed team and league tables."""

    def __init__(self, synergy_csv_path: str):
        """Load the versioned Synergy CSV and prepare the team and league tables once."""
        synergy_csv_path = Path(synergy_csv_path)
        if not synergy_csv_path.exists():
            raise FileNotFoundError(synergy_csv_path)

        self.source_path = synergy_csv_path
        self.raw_df = read_versioned_csv(synergy_csv_path)
        self.team_df, self.league_df = prepare_baseline_tables(self.raw_df)

    def adopt(self, other: "BaselineRecommender") -> None:
        """Take another, fully loaded copy's tables (SCRUM-490).

        Routers keep a reference to this object, so a reload swaps the tables
        here instead of replacing the object. The new copy is built and checked
        first; the previous tables stay in use until this call.
        """
        self.source_path = other.source_path
        self.raw_df, self.team_df, self.league_df = other.raw_df, other.team_df, other.league_df

    def rank(self, season: str, our_team: str, opp_team: str, k: int = 5, rank_by: str = "ppp") -> pd.DataFrame:
        """Score this matchup against the loaded season tables and return up to k play types."""
        return rank_playtypes_baseline(
            self.team_df, self.league_df, season, our_team, opp_team, k=k, rank_by=rank_by
        )
