"""The weekly refresh replaces only the season in progress (SCRUM-990)."""
import pytest

from infrastructure.data_access.season_refresh import merge_season_lines, season_end_year

HEADER = "SEASON,SEASON_ID,PLAYER_ID,POSS\r\n"
MAIN = HEADER + "2025-26,22025,1,10\r\n2026-27,22026,1,3\r\n2025-26,22025,2,12\r\n2026-27,22026,2,4\r\n"


def test_only_the_season_in_progress_is_replaced():
    pulled = "SEASON,SEASON_ID,PLAYER_ID,POSS\n2026-27,22026,1,8\n2026-27,22026,3,5\n"
    merged = merge_season_lines(MAIN, pulled, "2026-27")
    assert merged == HEADER + "2025-26,22025,1,10\r\n2025-26,22025,2,12\r\n2026-27,22026,1,8\r\n2026-27,22026,3,5\r\n"


def test_completed_seasons_keep_their_exact_bytes():
    merged = merge_season_lines(MAIN, "SEASON,SEASON_ID,PLAYER_ID,POSS\n2026-27,22026,1,8\n", "2026-27")
    assert [line for line in merged.splitlines(keepends=True) if line.startswith("2025-26")] == \
        [line for line in MAIN.splitlines(keepends=True) if line.startswith("2025-26")]


@pytest.mark.parametrize("pulled", [
    "SEASON,SEASON_ID,PLAYER_ID,POSS\n",                        # empty pull
    "SEASON,SEASON_ID,PLAYER_ID\n2026-27,22026,1\n",           # different columns
    "SEASON,SEASON_ID,PLAYER_ID,POSS\n2025-26,22025,1,99\n",   # a completed season
])
def test_a_bad_pull_changes_nothing(pulled):
    with pytest.raises(ValueError):
        merge_season_lines(MAIN, pulled, "2026-27")


def test_hoopr_files_a_season_under_its_end_year():
    assert season_end_year("2026-27") == 2027
