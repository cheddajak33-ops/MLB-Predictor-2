"""
Elo rating engine for MLB teams.

Standard baseball Elo (following the FiveThirtyEight approach, simplified):
- All teams start at 1500.
- After each game, ratings update based on the result vs. expectation.
- Home field advantage is added as a fixed Elo bonus.
- Starting pitcher quality adjusts the effective rating for that game only
  (it does not permanently change the team's Elo).
- Margin of victory (runs) mildly amplifies the K-factor update, since a
  10-2 win is stronger evidence than a 3-2 win.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict


HOME_FIELD_ELO = 24.0     # ~54% win prob boost for home team, in line with MLB history
BASE_K = 4.0               # MLB Elo moves slowly; baseball has 162 games/season
PITCHER_ELO_SWING = 60.0   # max Elo adjustment for a great vs. replacement-level starter


@dataclass
class EloEngine:
    ratings: Dict[str, float] = field(default_factory=dict)

    def get(self, team: str) -> float:
        return self.ratings.get(team, 1500.0)

    def expected_win_prob(self, elo_a: float, elo_b: float) -> float:
        """Standard Elo expectation formula."""
        return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))

    def pitcher_adjustment(self, pitcher_era_plus: float | None) -> float:
        """
        Convert a starting pitcher's ERA+ (100 = league average) into an Elo
        adjustment. ERA+ of 150 (ace) -> +Elo; ERA+ of 70 (replacement) -> -Elo.
        If unknown, return 0 (no adjustment).
        """
        if pitcher_era_plus is None:
            return 0.0
        delta = (pitcher_era_plus - 100.0) / 100.0  # e.g. +0.5 for ERA+ 150
        return max(-PITCHER_ELO_SWING, min(PITCHER_ELO_SWING, delta * PITCHER_ELO_SWING))

    def game_probability(
        self,
        home_team: str,
        away_team: str,
        home_pitcher_era_plus: float | None = None,
        away_pitcher_era_plus: float | None = None,
    ) -> dict:
        """
        Return effective Elo ratings and home win probability for a single game,
        folding in home field advantage and starting pitcher quality.
        """
        home_elo = self.get(home_team) + HOME_FIELD_ELO
        away_elo = self.get(away_team)

        home_elo += self.pitcher_adjustment(home_pitcher_era_plus)
        away_elo += self.pitcher_adjustment(away_pitcher_era_plus)

        home_win_prob = self.expected_win_prob(home_elo, away_elo)
        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_elo_effective": home_elo,
            "away_elo_effective": away_elo,
            "home_win_prob": home_win_prob,
            "away_win_prob": 1 - home_win_prob,
        }

    def update(self, home_team: str, away_team: str, home_runs: int, away_runs: int) -> None:
        """
        Update permanent team Elo ratings after a game result.
        Uses margin-of-victory multiplier, a standard technique to stop
        blowouts and 1-run games from moving ratings by the same amount.
        """
        home_elo = self.get(home_team) + HOME_FIELD_ELO
        away_elo = self.get(away_team)

        expected_home = self.expected_win_prob(home_elo, away_elo)
        actual_home = 1.0 if home_runs > away_runs else 0.0

        margin = abs(home_runs - away_runs)
        elo_diff_winner = (home_elo - away_elo) if actual_home == 1.0 else (away_elo - home_elo)
        mov_multiplier = ((margin + 1) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)
        mov_multiplier = max(0.5, min(mov_multiplier, 3.0))  # clamp to avoid runaway swings

        k = BASE_K * mov_multiplier
        change = k * (actual_home - expected_home)

        self.ratings[home_team] = self.get(home_team) + change
        self.ratings[away_team] = self.get(away_team) - change

    def regress_to_mean(self, factor: float = 0.33) -> None:
        """
        Call once between seasons. Pulls every team's rating partway back
        toward 1500 to reflect roster turnover -- a team's talent doesn't
        fully carry over year to year.
        """
        for team in list(self.ratings.keys()):
            self.ratings[team] = 1500.0 + (self.ratings[team] - 1500.0) * (1 - factor)
