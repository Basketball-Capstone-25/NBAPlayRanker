from datetime import date

from domain.baseline_recommendation.season_scope import (
    in_progress_season,
    recommendation_seasons,
    season_label,
)

LOADED = ["2024-25", "2025-26", "2026-27"]


def test_season_label_wraps_the_century():
    assert season_label(2026) == "2026-27"
    assert season_label(2099) == "2099-00"


def test_the_season_in_progress_follows_the_calendar():
    assert in_progress_season(date(2026, 11, 28)) == "2026-27"
    assert in_progress_season(date(2027, 4, 10)) == "2026-27"
    assert in_progress_season(date(2027, 8, 1)) is None


def test_recommendations_leave_out_the_season_in_progress():
    assert recommendation_seasons(LOADED, date(2026, 11, 28)) == ["2024-25", "2025-26"]


def test_all_loaded_seasons_are_offered_between_seasons():
    assert recommendation_seasons(LOADED, date(2027, 8, 1)) == LOADED
