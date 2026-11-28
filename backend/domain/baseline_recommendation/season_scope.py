"""Which seasons the recommenders may use (SCRUM-986).

A season that is still being played has too few games to recommend from, so
Baseline and Context ML offer completed seasons only. The season in progress
stays loaded for accuracy checks.
"""
from __future__ import annotations

from datetime import date
from typing import Iterable, List, Optional

# NBA regular seasons start in October and finish (with playoffs) by June.
SEASON_START_MONTH = 10
SEASON_END_MONTH = 6


def season_label(start_year: int) -> str:
    """Return the label for the season that starts in start_year, e.g. 2026 -> '2026-27'."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def in_progress_season(today: Optional[date] = None) -> Optional[str]:
    """Return the season being played on this date, or None between seasons (July to September)."""
    today = today or date.today()
    if today.month >= SEASON_START_MONTH:
        return season_label(today.year)
    if today.month <= SEASON_END_MONTH:
        return season_label(today.year - 1)
    return None


def recommendation_seasons(loaded: Iterable[str], today: Optional[date] = None) -> List[str]:
    """Return the loaded seasons that are complete, in order."""
    current = in_progress_season(today)
    return sorted(s for s in set(loaded) if s != current)
