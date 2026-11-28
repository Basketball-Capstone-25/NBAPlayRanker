"""Stage 2 of the stacked Context ML model: game context through shot make probability (SCRUM-988).

Stage 1 predicts a play type's points per possession for the matchup. Stage 2
is a gradient-boosting model of whether a shot is made, given its type and
location and the game situation (period, clock, score margin). It is trained
offline on earlier seasons (backend/data/etl/build_context_shot_model.py) and
saved as a lookup table of expected points per shot class on a grid of game
situations, so a request only reads the table.

A play type reaches the shot model through its shot mix: the shot types its
Synergy definition allows, weighted by how often those shots occur in the
play-by-play data, with the share of threes taken from the Synergy rows. The
context multiplier for a play type is its expected points per shot in the
chosen situation divided by its expected points over the situations it was
actually played in.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "context_model"
GRID_PATH = DATA_DIR / "shot_context_grid.parquet"
MIX_PATH = DATA_DIR / "play_type_shot_mix.csv"

# Shot types each Synergy play type can end in, from the Synergy definitions.
# This is a classification of play types, not a tuned weight: how much each
# shot type counts comes from the shot data.
PLAY_TYPE_SHOT_TYPES: Dict[str, Tuple[str, ...]] = {
    "Spotup": ("Jump Shot",),
    "OffScreen": ("Jump Shot", "Pullup"),
    "Handoff": ("Jump Shot", "Pullup", "Floater", "Layup"),
    "PRBallHandler": ("Pullup", "Stepback", "Floater", "Layup"),
    "PRRollMan": ("Dunk", "Layup", "Floater", "Jump Shot"),
    "Isolation": ("Pullup", "Stepback", "Fadeaway", "Layup"),
    "Postup": ("Hook Shot", "Fadeaway", "Bank Shot", "Layup"),
    "Cut": ("Dunk", "Layup"),
    "Transition": ("Layup", "Dunk", "Jump Shot", "Pullup"),
    "OffRebound": ("Tip Shot", "Dunk", "Layup"),
}
ALL_SHOT_TYPES: Tuple[str, ...] = (
    "Bank Shot", "Dunk", "Fadeaway", "Floater", "Hook Shot", "Jump Shot", "Layup", "Pullup", "Stepback", "Tip Shot",
)

# Grid the lookup table is computed on.
GRID_MARGIN = np.arange(-15, 16, 1)
GRID_CLOCK_REG = np.arange(0, 721, 15)
GRID_CLOCK_OT = np.arange(0, 301, 15)
NEUTRAL = {"period": 2, "clock": 360, "margin": 0}


def shot_class(shot_type: str, three: bool) -> str:
    """Key for a shot class, e.g. 'Jump Shot|3'."""
    return f"{shot_type}|{3 if three else 2}"


def play_type_shot_mix(shots: pd.DataFrame, synergy_team: pd.DataFrame, three_make_rate: float) -> pd.DataFrame:
    """Weights of each shot class within each play type.

    The share of threes is estimated from the Synergy offence rows: made threes
    = 2 x (eFG% - FG%) x FGA, and attempts = made threes / league three-point
    make rate. Twos and threes are then split over the play type's shot types
    by how often each occurs in the play-by-play data.
    """
    shots = shots[shots["SHOT_TYPE"].isin(ALL_SHOT_TYPES)]
    counts = shots.groupby(["SHOT_TYPE", "THREE"]).size()
    off = synergy_team[synergy_team["SIDE"].eq("offense")]
    rows = []
    for play_type, types in PLAY_TYPE_SHOT_TYPES.items():
        group = off[off["PLAY_TYPE"].eq(play_type)]
        fga = float(group["FGA"].sum())
        fgm = float(group["FGM"].sum())
        efg_made = float((group["EFG_PCT"] * group["FGA"]).sum())
        made_threes = max(0.0, 2.0 * (efg_made - fgm))
        three_share = float(np.clip(made_threes / three_make_rate / fga, 0.0, 1.0)) if fga > 0 else 0.0
        for three, share in ((True, three_share), (False, 1.0 - three_share)):
            freq = pd.Series({t: float(counts.get((t, three), 0.0)) for t in types})
            if freq.sum() <= 0:
                continue
            for shot_type, n in (freq / freq.sum()).items():
                if n > 0:
                    rows.append({"PLAY_TYPE": play_type, "SHOT_CLASS": shot_class(shot_type, three),
                                 "THREE": three, "WEIGHT": share * n})
    mix = pd.DataFrame(rows)
    mix["WEIGHT"] = mix["WEIGHT"] / mix.groupby("PLAY_TYPE")["WEIGHT"].transform("sum")
    return mix


def snap_context(period: int, clock: float, margin: float) -> Tuple[int, int, int]:
    """Nearest grid point for a game situation."""
    period = int(min(max(period, 1), 5))
    clocks = GRID_CLOCK_OT if period == 5 else GRID_CLOCK_REG
    clock = int(clocks[np.abs(clocks - float(clock)).argmin()])
    margin = int(np.clip(round(float(margin)), GRID_MARGIN.min(), GRID_MARGIN.max()))
    return period, clock, margin


class ShotContextModel:
    """Reads the precomputed grid and shot mix and turns a situation into play-type multipliers."""

    def __init__(self, grid: pd.DataFrame, mix: pd.DataFrame):
        self.mix = mix
        index = grid.set_index(["PERIOD", "CLOCK_SEC", "MARGIN", "SHOT_CLASS"])
        self._ep = index["EP"]
        self._p = index["P_MAKE"]
        reference = grid[grid["PERIOD"].eq(0)].set_index("SHOT_CLASS")
        self._ref_ep = reference["EP"]
        self._ref_p = reference["P_MAKE"]

    @classmethod
    def load(cls, grid_path: Path = GRID_PATH, mix_path: Path = MIX_PATH) -> "ShotContextModel":
        return cls(pd.read_parquet(grid_path), pd.read_csv(mix_path))

    def class_values(self, period: int, clock: float, margin: float) -> pd.DataFrame:
        """Expected points and make probability per shot class in this situation and on average."""
        p, c, m = snap_context(period, clock, margin)
        ep = self._ep.xs((p, c, m), level=["PERIOD", "CLOCK_SEC", "MARGIN"])
        pm = self._p.xs((p, c, m), level=["PERIOD", "CLOCK_SEC", "MARGIN"])
        return pd.DataFrame({"EP": ep, "P_MAKE": pm, "EP_REF": self._ref_ep, "P_MAKE_REF": self._ref_p})

    def play_type_effects(self, period: int, clock: float, margin: float) -> pd.DataFrame:
        """Per play type: context multiplier on expected points, and on the chance of a made three."""
        values = self.class_values(period, clock, margin)
        frame = self.mix.merge(values, left_on="SHOT_CLASS", right_index=True, how="inner")
        frame["W_EP"] = frame["WEIGHT"] * frame["EP"]
        frame["W_EP_REF"] = frame["WEIGHT"] * frame["EP_REF"]
        threes = frame[frame["THREE"].astype(bool)].assign(
            W_P3=lambda f: f["WEIGHT"] * f["P_MAKE"], W_P3_REF=lambda f: f["WEIGHT"] * f["P_MAKE_REF"]
        )
        out = frame.groupby("PLAY_TYPE")[["W_EP", "W_EP_REF"]].sum()
        out["CONTEXT_MULT"] = out["W_EP"] / out["W_EP_REF"]
        p3 = threes.groupby("PLAY_TYPE")[["W_P3", "W_P3_REF"]].sum()
        out["THREE_MULT"] = (p3["W_P3"] / p3["W_P3_REF"]).reindex(out.index)
        out["THREE_SHARE"] = frame[frame["THREE"].astype(bool)].groupby("PLAY_TYPE")["WEIGHT"].sum().reindex(out.index).fillna(0.0)
        return out[["CONTEXT_MULT", "THREE_MULT", "THREE_SHARE"]].reset_index()


    def shot_options(self, period: int, clock: float, margin: float, min_share: float = 0.05,
                     per_play: int = 3) -> Dict[str, List[dict]]:
        """Best shots for each play type in this situation (SCRUM-991).

        Each play type's shot classes that make up at least min_share of its
        shots, ordered by expected points (make probability x shot value) from
        the shot model in this situation. Make probabilities are league-wide for
        that shot class, not specific to one team.
        """
        values = self.class_values(period, clock, margin)
        frame = self.mix[self.mix["WEIGHT"] >= min_share].merge(values, left_on="SHOT_CLASS", right_index=True, how="inner")
        options: Dict[str, List[dict]] = {}
        for play_type, group in frame.sort_values("EP", ascending=False).groupby("PLAY_TYPE", sort=False):
            options[play_type] = [
                {"shot_type": cls.split("|")[0], "points": int(cls.split("|")[1]),
                 "share": round(float(w), 3), "make_prob": round(float(pm), 3),
                 "expected_points": round(float(ep), 3), "change_vs_usual": round(float(ep / ref - 1.0), 3)}
                for cls, w, pm, ep, ref in group[["SHOT_CLASS", "WEIGHT", "P_MAKE", "EP", "EP_REF"]].itertuples(index=False)
            ][:per_play]
        return options


@lru_cache(maxsize=1)
def load_shot_context_model() -> ShotContextModel:
    """Load the saved model once per process."""
    return ShotContextModel.load()
