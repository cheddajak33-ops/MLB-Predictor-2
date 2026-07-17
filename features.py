"""
Feature engineering.

Converts team-level season stats + Elo ratings into the inputs the
simulation and logistic regression need: each team's *expected runs*
in this specific matchup, adjusted for opponent quality, home/away,
and (if available) starting pitcher.
"""

from __future__ import annotations
from dataclasses import dataclass

LEAGUE_AVG_RUNS_PER_GAME = 4.4  # MLB historical rule-of-thumb; update per season


@dataclass
class TeamRunProfile:
    """Season-level scoring profile for one team."""
    team: str
    runs_scored_per_game: float
    runs_allowed_per_game: float


def expected_runs(
    offense: TeamRunProfile,
    defense: TeamRunProfile,
    is_home: bool,
    park_factor: float = 1.0,
    pitcher_era_plus: float | None = None,
    home_field_run_bonus: float = 0.15,
) -> float:
    """
    Log5-style run expectation: blend a team's own scoring rate with the
    opponent's rate of runs allowed, both relative to league average.

    Example: a good offense (5.2 rpg) facing a bad pitching staff
    (5.5 runs allowed/g) should expect to score above both, not the
    simple average -- this formula captures that.
    """
    off_factor = offense.runs_scored_per_game / LEAGUE_AVG_RUNS_PER_GAME
    def_factor = defense.runs_allowed_per_game / LEAGUE_AVG_RUNS_PER_GAME

    base_expected = LEAGUE_AVG_RUNS_PER_GAME * off_factor * def_factor
    base_expected *= park_factor

    if is_home:
        base_expected += home_field_run_bonus

    if pitcher_era_plus is not None:
        # ERA+ of 150 (ace) suppresses runs; 70 (weak) inflates them.
        pitcher_multiplier = 100.0 / pitcher_era_plus
        base_expected *= pitcher_multiplier

    return max(0.5, base_expected)  # floor so simulation never gets a zero/negative mean


def build_matchup_features(
    home: TeamRunProfile,
    away: TeamRunProfile,
    home_elo_win_prob: float,
    home_pitcher_era_plus: float | None = None,
    away_pitcher_era_plus: float | None = None,
    park_factor: float = 1.0,
) -> dict:
    """Bundle everything the model + simulator need for one game."""
    home_exp_runs = expected_runs(
        home, away, is_home=True, park_factor=park_factor,
        pitcher_era_plus=away_pitcher_era_plus,  # away pitcher suppresses home runs
    )
    away_exp_runs = expected_runs(
        away, home, is_home=False, park_factor=park_factor,
        pitcher_era_plus=home_pitcher_era_plus,
    )
    return {
        "home_team": home.team,
        "away_team": away.team,
        "home_expected_runs": home_exp_runs,
        "away_expected_runs": away_exp_runs,
        "elo_home_win_prob": home_elo_win_prob,
        "run_diff_expected": home_exp_runs - away_exp_runs,
    }
