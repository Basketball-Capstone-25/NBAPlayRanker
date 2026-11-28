"""Combine several seasons into one table by pooling possessions (SCRUM-987).

A coach can base a recommendation on more than one past season. Counts are
added across the chosen seasons and every rate is recomputed from the pooled
counts, so PPP = total points / total possessions. A season with more
possessions therefore counts more.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from domain.baseline_recommendation.baseline_recommender import (
    POSSESSION_RATE_COLS,
    add_team_reliability_weights,
    build_league_averages,
)

SEASON_SEPARATOR = "+"
KEYS = ["TEAM_ABBREVIATION", "PLAY_TYPE", "SIDE"]


def parse_seasons(value: Union[str, Iterable[str]]) -> List[str]:
    """Return the distinct seasons in a comma- or plus-separated string or a list, in order."""
    if isinstance(value, str):
        parts = value.replace(SEASON_SEPARATOR, ",").split(",")
    else:
        parts = list(value)
    return sorted({p.strip() for p in parts if p and p.strip()})


def pooled_label(seasons: Sequence[str]) -> str:
    """Label for a pooled table, e.g. '2023-24+2024-25'."""
    return SEASON_SEPARATOR.join(sorted(seasons))


def pool_team_seasons(team_df: pd.DataFrame, seasons: Sequence[str]) -> pd.DataFrame:
    """Pool team play-type rows over the given seasons by summing possessions and counts."""
    rows = team_df[team_df["SEASON"].isin(seasons)].copy()
    if rows.empty:
        raise ValueError(f"No team rows for seasons {list(seasons)}.")
    for column in POSSESSION_RATE_COLS:
        rows[f"_{column}_W"] = rows[column] * rows["POSS"]
    rows["_EFG_W"] = rows["EFG_PCT"] * rows["FGA"]
    sums = ["POSS", "PTS", "FGM", "FGA", "GP", "_EFG_W", *[f"_{c}_W" for c in POSSESSION_RATE_COLS]]
    pooled = rows.groupby(KEYS, as_index=False)[sums].sum()
    names = rows.sort_values("SEASON").groupby("TEAM_ABBREVIATION")["TEAM_NAME"].last()
    pooled["TEAM_NAME"] = pooled["TEAM_ABBREVIATION"].map(names)
    poss = pooled["POSS"].where(pooled["POSS"] > 0)
    fga = pooled["FGA"].where(pooled["FGA"] > 0)
    pooled["PPP"] = pooled["PTS"] / poss
    pooled["FG_PCT"] = pooled["FGM"] / fga
    pooled["EFG_PCT"] = pooled["_EFG_W"] / fga
    for column in POSSESSION_RATE_COLS:
        pooled[column] = pooled[f"_{column}_W"] / poss
    pooled = pooled.drop(columns=[c for c in pooled.columns if c.startswith("_")])
    pooled["POSS_PCT"] = pooled["POSS"] / pooled.groupby(["TEAM_ABBREVIATION", "SIDE"])["POSS"].transform("sum")
    pooled.insert(0, "SEASON", pooled_label(seasons))
    pooled = add_team_reliability_weights(pooled)
    if "SHRINK_K" in team_df.columns:
        k = team_df[["PLAY_TYPE", "SIDE", "SHRINK_K"]].drop_duplicates(["PLAY_TYPE", "SIDE"])
        pooled = pooled.merge(k, on=["PLAY_TYPE", "SIDE"], how="left")
        pooled["SHRINK_WEIGHT"] = pooled["POSS"] / (pooled["POSS"] + pooled["SHRINK_K"])
    pooled.attrs.update(team_df.attrs)
    return pooled


def pool_seasons(team_df: pd.DataFrame, seasons: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return pooled team rows and league averages for the given seasons."""
    pooled = pool_team_seasons(team_df, seasons)
    return pooled, build_league_averages(pooled)
