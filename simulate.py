"""
Monte Carlo game simulation.

Runs are simulated using a Negative Binomial distribution rather than
plain Poisson. Baseball run-scoring is over-dispersed (variance > mean --
you get more 0-1 run games AND more 8+ run blowouts than Poisson alone
predicts), so Negative Binomial fits real MLB scoring distributions
better. Poisson is offered as a fallback/comparison.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass

# Overdispersion parameter fit to historical MLB team scoring (variance ~= mean * 1.3-1.5)
NEG_BINOM_DISPERSION = 1.4


def _neg_binom_params(mean: float, dispersion: float = NEG_BINOM_DISPERSION):
    """
    Convert a target mean + dispersion factor into (n, p) parameters for
    numpy's negative_binomial, which expects (num_successes, prob_success).
    variance = mean * dispersion
    """
    variance = mean * dispersion
    p = mean / variance
    n = mean * p / (1 - p)
    return max(n, 0.01), min(max(p, 1e-6), 0.999999)


@dataclass
class SimulationResult:
    home_team: str
    away_team: str
    n_sims: int
    home_win_pct: float
    away_win_pct: float
    push_pct: float
    home_runs_mean: float
    away_runs_mean: float
    total_runs_range: tuple[float, float]   # 10th-90th percentile
    total_runs_median: float
    spread_home: float                       # negative = home favored by that many runs
    home_cover_pct_at_spread: float
    raw_home_runs: np.ndarray
    raw_away_runs: np.ndarray


def simulate_game(
    home_team: str,
    away_team: str,
    home_expected_runs: float,
    away_expected_runs: float,
    n_sims: int = 10_000,
    market_spread_home: float | None = None,
    use_negative_binomial: bool = True,
    random_seed: int | None = None,
) -> SimulationResult:
    rng = np.random.default_rng(random_seed)

    if use_negative_binomial:
        n_h, p_h = _neg_binom_params(home_expected_runs)
        n_a, p_a = _neg_binom_params(away_expected_runs)
        home_runs = rng.negative_binomial(n_h, p_h, size=n_sims)
        away_runs = rng.negative_binomial(n_a, p_a, size=n_sims)
    else:
        home_runs = rng.poisson(home_expected_runs, size=n_sims)
        away_runs = rng.poisson(away_expected_runs, size=n_sims)

    home_runs = home_runs.astype(np.int64)
    away_runs = away_runs.astype(np.int64)

    # MLB games can't end in a tie -- resolve ties with simulated extra innings
    # (~0.5 expected runs per team per extra half-inning is a reasonable historical rate)
    tied = home_runs == away_runs
    n_tied = int(tied.sum())
    if n_tied > 0:
        extra_home = rng.poisson(0.5, size=n_tied)
        extra_away = rng.poisson(0.5, size=n_tied)
        # if still tied after one extra inning, give it another round (rare, recursive-ish loop)
        still_tied = extra_home == extra_away
        max_rounds = 10
        rounds = 0
        while still_tied.any() and rounds < max_rounds:
            n_still = int(still_tied.sum())
            extra_home[still_tied] = rng.poisson(0.5, size=n_still)
            extra_away[still_tied] = rng.poisson(0.5, size=n_still)
            still_tied = extra_home == extra_away
            rounds += 1
        if still_tied.any():
            # last resort after max_rounds: home field tiebreak (walk-off edge)
            extra_home[still_tied] += 1

        home_runs[tied] += extra_home
        away_runs[tied] += extra_away

    home_wins = home_runs > away_runs
    away_wins = away_runs > home_runs
    ties = home_runs == away_runs  # should now be ~0

    home_win_pct = 100 * home_wins.sum() / n_sims
    away_win_pct = 100 * away_wins.sum() / n_sims
    push_pct = 100 * ties.sum() / n_sims

    totals = home_runs + away_runs
    diffs = home_runs - away_runs  # positive = home won by this many

    model_spread_home = -float(np.median(diffs))  # naive market convention: favorite's spread is negative

    cover_pct = None
    if market_spread_home is not None:
        # Home team "covers" if their run differential beats the spread they're laying/getting
        covers = (diffs + market_spread_home) > 0
        cover_pct = 100 * covers.sum() / n_sims

    return SimulationResult(
        home_team=home_team,
        away_team=away_team,
        n_sims=n_sims,
        home_win_pct=home_win_pct,
        away_win_pct=away_win_pct,
        push_pct=push_pct,
        home_runs_mean=float(home_runs.mean()),
        away_runs_mean=float(away_runs.mean()),
        total_runs_range=(float(np.percentile(totals, 10)), float(np.percentile(totals, 90))),
        total_runs_median=float(np.median(totals)),
        spread_home=model_spread_home,
        home_cover_pct_at_spread=cover_pct if cover_pct is not None else float("nan"),
        raw_home_runs=home_runs,
        raw_away_runs=away_runs,
    )


def print_simulation_report(result: SimulationResult, market_total: float | None = None):
    print(f"\n{'='*60}")
    print(f"  {result.away_team} @ {result.home_team}  ({result.n_sims:,} simulations)")
    print(f"{'='*60}")
    print(f"  Win probability:")
    print(f"    {result.home_team:<25} {result.home_win_pct:5.1f}%")
    print(f"    {result.away_team:<25} {result.away_win_pct:5.1f}%")
    if result.push_pct > 0.01:
        print(f"    (push/tie in sim)         {result.push_pct:5.2f}%")
    print(f"\n  Projected runs (mean):   {result.home_team} {result.home_runs_mean:.2f}  -  "
          f"{result.away_team} {result.away_runs_mean:.2f}")
    print(f"  Model run line:          {result.home_team} {result.spread_home:+.1f}")
    print(f"  Total runs (median):     {result.total_runs_median:.1f}")
    print(f"  Total runs (10th-90th):  {result.total_runs_range[0]:.1f} - {result.total_runs_range[1]:.1f}")
    if market_total is not None:
        over_pct = 100 * (result.raw_home_runs + result.raw_away_runs > market_total).mean()
        print(f"  P(Over {market_total}):          {over_pct:.1f}%")
    if not np.isnan(result.home_cover_pct_at_spread):
        print(f"  P({result.home_team} covers market spread): {result.home_cover_pct_at_spread:.1f}%")
