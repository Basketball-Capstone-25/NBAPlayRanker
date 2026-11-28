import numpy as np
import pandas as pd
import pytest

from domain.context_ml_recommendation.shot_context import (
    ShotContextModel,
    play_type_shot_mix,
    shot_class,
    snap_context,
)


def _grid(late_jumper_ep=0.8):
    rows = []
    for cls, ref_ep, ref_p in [("Jump Shot|3", 1.08, 0.36), ("Dunk|2", 1.6, 0.8)]:
        rows.append({"PERIOD": 0, "CLOCK_SEC": 0, "MARGIN": 0, "SHOT_CLASS": cls, "EP": ref_ep, "P_MAKE": ref_p})
        rows.append({"PERIOD": 2, "CLOCK_SEC": 360, "MARGIN": 0, "SHOT_CLASS": cls, "EP": ref_ep, "P_MAKE": ref_p})
    rows.append({"PERIOD": 4, "CLOCK_SEC": 30, "MARGIN": -3, "SHOT_CLASS": "Jump Shot|3", "EP": late_jumper_ep, "P_MAKE": late_jumper_ep / 3})
    rows.append({"PERIOD": 4, "CLOCK_SEC": 30, "MARGIN": -3, "SHOT_CLASS": "Dunk|2", "EP": 1.6, "P_MAKE": 0.8})
    return pd.DataFrame(rows)


MIX = pd.DataFrame([
    {"PLAY_TYPE": "Spotup", "SHOT_CLASS": "Jump Shot|3", "THREE": True, "WEIGHT": 1.0},
    {"PLAY_TYPE": "Cut", "SHOT_CLASS": "Dunk|2", "THREE": False, "WEIGHT": 1.0},
])


def test_snap_context_uses_the_nearest_grid_point():
    assert snap_context(4, 37, -3.4) == (4, 30, -3)
    assert snap_context(7, 400, 40) == (5, 300, 15)
    assert shot_class("Jump Shot", True) == "Jump Shot|3"


def test_multiplier_is_situation_over_average_expected_points():
    effects = ShotContextModel(_grid(), MIX).play_type_effects(4, 30, -3).set_index("PLAY_TYPE")
    assert effects.loc["Spotup", "CONTEXT_MULT"] == pytest.approx(0.8 / 1.08)
    assert effects.loc["Cut", "CONTEXT_MULT"] == pytest.approx(1.0)
    assert effects.loc["Spotup", "THREE_MULT"] == pytest.approx((0.8 / 3) / 0.36)
    assert np.isnan(effects.loc["Cut", "THREE_MULT"])


def test_a_neutral_situation_leaves_play_types_unchanged():
    effects = ShotContextModel(_grid(), MIX).play_type_effects(2, 360, 0)
    assert effects["CONTEXT_MULT"].tolist() == pytest.approx([1.0, 1.0])


def test_shot_mix_splits_threes_using_the_synergy_rates():
    shots = pd.DataFrame({"SHOT_TYPE": ["Jump Shot"] * 4 + ["Layup", "Dunk"], "THREE": [True, True, False, False, False, False]})
    # 100 FGA, 40 FGM, eFG 0.5 -> 2 x (50 - 40) = 20 made threes; at 40% that is 50 attempts.
    team = pd.DataFrame([{"SIDE": "offense", "PLAY_TYPE": "Spotup", "FGA": 100, "FGM": 40, "EFG_PCT": 0.5}])
    mix = play_type_shot_mix(shots, team, three_make_rate=0.4)
    spot = mix[mix.PLAY_TYPE.eq("Spotup")].set_index("SHOT_CLASS")["WEIGHT"]
    assert spot["Jump Shot|3"] == pytest.approx(0.5)
    assert spot["Jump Shot|2"] == pytest.approx(0.5)


def test_shot_options_rank_a_plays_shots_by_expected_points_in_the_situation():
    mix = pd.DataFrame([
        {"PLAY_TYPE": "Handoff", "SHOT_CLASS": "Jump Shot|3", "THREE": True, "WEIGHT": 0.6},
        {"PLAY_TYPE": "Handoff", "SHOT_CLASS": "Dunk|2", "THREE": False, "WEIGHT": 0.4},
    ])
    options = ShotContextModel(_grid(), mix).shot_options(4, 30, -3)["Handoff"]
    assert [o["shot_type"] for o in options] == ["Dunk", "Jump Shot"]
    assert options[0] == {"shot_type": "Dunk", "points": 2, "share": 0.4, "make_prob": 0.8,
                          "expected_points": 1.6, "change_vs_usual": 0.0}
    assert options[1]["points"] == 3
    assert options[1]["change_vs_usual"] == pytest.approx(round(0.8 / 1.08 - 1, 3))


def test_rare_shots_are_not_offered():
    mix = pd.DataFrame([
        {"PLAY_TYPE": "Handoff", "SHOT_CLASS": "Jump Shot|3", "THREE": True, "WEIGHT": 0.98},
        {"PLAY_TYPE": "Handoff", "SHOT_CLASS": "Dunk|2", "THREE": False, "WEIGHT": 0.02},
    ])
    options = ShotContextModel(_grid(), mix).shot_options(4, 30, -3)["Handoff"]
    assert [o["shot_type"] for o in options] == ["Jump Shot"]
