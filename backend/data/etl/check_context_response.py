"""How much the game situation changes Context ML rankings (SCRUM-988).

For a sample of matchups in the latest completed season, rank the play types in
several situations and compare each with a neutral situation (Q2, 6:00, tied).
Run from backend/:  python data/etl/check_context_response.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from domain.baseline_recommendation.season_scope import recommendation_seasons  # noqa: E402
from domain.context_ml_recommendation import ml_context_recommender as context  # noqa: E402

OUT = BACKEND.parent / "docs" / "model" / "context-response.json"
SITUATIONS = {
    "Q2 6:00, tied (neutral)": (0, 2, 360),
    "Q4 0:30, down 3": (-3, 4, 30),
    "Q4 0:30, down 1": (-1, 4, 30),
    "Q4 2:00, up 5": (5, 4, 120),
    "Q4 4:00, down 10": (-10, 4, 240),
    "OT 0:20, tied": (0, 5, 20),
}
EVERY_NTH_MATCHUP = 7


def main() -> None:
    team_df = context._rec.team_df if context._rec else None
    if team_df is None:
        from domain.baseline_recommendation.baseline_recommender import BaselineRecommender
        context._rec = BaselineRecommender(str(context.SYNERGY_CSV_PATH))
        team_df = context._rec.team_df
    season = recommendation_seasons(team_df["SEASON"].unique())[-1]
    teams = sorted(team_df.loc[team_df["SEASON"].eq(season), "TEAM_ABBREVIATION"].unique())
    matchups = list(itertools.permutations(teams, 2))[::EVERY_NTH_MATCHUP]
    rows = []
    for our, opp in matchups:
        neutral = None
        for name, (margin, period, clock) in SITUATIONS.items():
            ranked = context.rank_ml_with_context(season, our, opp, margin, period, clock, k=10)
            order = ranked["PLAY_TYPE"].tolist()
            neutral = neutral or order
            rows.append({"situation": name, "top_pick_changed": order[0] != neutral[0],
                         "top3_changed": set(order[:3]) != set(neutral[:3]), "order_changed": order != neutral,
                         "mult_min": float(ranked["CONTEXT_MULT"].min()), "mult_max": float(ranked["CONTEXT_MULT"].max())})
    frame = pd.DataFrame(rows)
    summary = frame.groupby("situation", sort=False).agg(
        top_pick_changed=("top_pick_changed", "mean"), top3_changed=("top3_changed", "mean"),
        order_changed=("order_changed", "mean"), context_mult_min=("mult_min", "min"),
        context_mult_max=("mult_max", "max"),
    ).round(3)
    result = {"season": season, "matchups": len(matchups), "compared_with": next(iter(SITUATIONS)),
              "share_of_matchups": summary.reset_index().to_dict("records")}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
