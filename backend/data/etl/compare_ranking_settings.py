"""Compare baseline top picks before and after the SCRUM-979 changes.

Old: 70/30 offence/defence and the log1p reliability weight.
New: 50/50 and the estimated shrink weight n / (n + k).
Both are ordered by predicted PPP; the new settings are also shown ordered by edge.
Run from backend/:  python data/etl/compare_ranking_settings.py
"""
from __future__ import annotations

import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

BACKEND = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from domain.baseline_recommendation.baseline_recommender import (  # noqa: E402
    prepare_baseline_tables,
    rank_playtypes_baseline,
)

DATA = BACKEND / "data" / "synergy_playtypes_2019_2025_players.csv"
SEASONS = ("2024-25", "2025-26")


def compare(team: pd.DataFrame, league: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per ordered matchup with the old, new and edge top picks."""
    old_team = team.drop(columns=[c for c in ("SHRINK_WEIGHT", "SHRINK_K") if c in team.columns])
    teams = sorted(team.loc[team.SEASON == season, "TEAM_ABBREVIATION"].unique())
    rows = []
    for our, opp in itertools.permutations(teams, 2):
        old = rank_playtypes_baseline(old_team, league, season, our, opp, k=10, w_off=0.7, w_def=0.3)
        new = rank_playtypes_baseline(team, league, season, our, opp, k=10, w_off=0.5, w_def=0.5)
        edge = rank_playtypes_baseline(team, league, season, our, opp, k=10, w_off=0.5, w_def=0.5, rank_by="edge")
        old_pos = dict(zip(old.PLAY_TYPE, range(len(old))))
        rho = pd.Series(range(len(new))).corr(pd.Series([old_pos.get(p, np.nan) for p in new.PLAY_TYPE]), method="spearman")
        rows.append({
            "our": our, "opp": opp, "old_top": old.PLAY_TYPE.iloc[0], "new_top": new.PLAY_TYPE.iloc[0],
            "edge_top": edge.PLAY_TYPE.iloc[0], "same_top3": set(old.PLAY_TYPE[:3]) == set(new.PLAY_TYPE[:3]), "rho": rho,
        })
    return pd.DataFrame(rows)


def report(d: pd.DataFrame, season: str, n_teams: int) -> str:
    share = pd.concat(
        [d[c].value_counts(normalize=True) for c in ("old_top", "new_top", "edge_top")],
        axis=1, keys=["old PPP", "new PPP", "new edge"],
    ).fillna(0).round(3).sort_values("new PPP", ascending=False)
    per_team = d.groupby("our")[["old_top", "new_top", "edge_top"]].nunique().mean().round(2)
    return "\n".join([
        f"=== {season}: {len(d)} matchups, {n_teams} teams ===",
        "Share of matchups where each play type is #1",
        share.to_string(),
        f"Top pick changed (old vs new, PPP order): {(d.old_top != d.new_top).mean():.3f}",
        f"Same top-3 set: {d.same_top3.mean():.3f}",
        f"Mean Spearman, old vs new order: {d.rho.mean():.3f}",
        f"Distinct #1 picks per team: old {per_team.old_top}, new {per_team.new_top}, new by edge {per_team.edge_top}",
        "",
    ])


def main() -> None:
    team, league = prepare_baseline_tables(pd.read_csv(DATA))
    parts = []
    for season in SEASONS:
        d = compare(team, league, season)
        parts.append(report(d, season, d.our.nunique()))
    text = "\n".join(parts)
    out = BACKEND.parent / "docs" / "model" / "ranking-settings-comparison.txt"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
