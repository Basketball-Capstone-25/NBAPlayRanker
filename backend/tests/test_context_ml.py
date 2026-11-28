"""Tests for context-aware ML recommendation pipeline."""
from __future__ import annotations

import pytest

from domain.context_ml_recommendation.ml_context_recommender import total_time_remaining


def test_total_time_remaining_start_of_game():
    assert total_time_remaining(1, 720.0) == 2880.0


def test_total_time_remaining_end_of_regulation():
    assert total_time_remaining(4, 0.0) == 0.0


def test_total_time_remaining_overtime_returns_zero():
    assert total_time_remaining(5, 120.0) == 0.0


def test_total_time_remaining_mid_third_quarter():
    result = total_time_remaining(3, 360.0)
    assert result == pytest.approx(1080.0, abs=1.0)

