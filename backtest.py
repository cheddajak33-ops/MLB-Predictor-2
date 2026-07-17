"""
Backtesting.

This is the module that tells you whether the model is worth anything.
A model that isn't validated out-of-sample against real market lines is
just an opinion with extra math -- this is where we find out if it has
an actual edge, and how well-calibrated its probabilities are.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


def backtest_calibration(df: pd.DataFrame, prob_col: str, outcome_col: str) -> dict:
    """
    df needs a predicted probability column (prob home wins) and an
    actual outcome column (1 if home won, 0 if not).
    Lower Brier score / log loss = better calibrated. Compare your
    model's score against the market's implied-probability score to see
    if you're actually adding anything.
    """
    probs = df[prob_col].values
    outcomes = df[outcome_col].values
    return {
        "brier_score": brier_score_loss(outcomes, probs),
        "log_loss": log_loss(outcomes, probs),
        "n_games": len(df),
    }


def calibration_buckets(df: pd.DataFrame, prob_col: str, outcome_col: str, n_buckets: int = 10) -> pd.DataFrame:
    """
    Groups games into probability buckets (e.g. 'model said 60-70% home win')
    and reports the actual home win rate in each bucket. A well-calibrated
    model's actual rate should track closely with the bucket's midpoint.
    """
    df = df.copy()
    df["bucket"] = pd.cut(df[prob_col], bins=np.linspace(0, 1, n_buckets + 1))
    summary = df.groupby("bucket", observed=True).agg(
        n_games=(outcome_col, "count"),
        predicted_avg=(prob_col, "mean"),
        actual_win_rate=(outcome_col, "mean"),
    )
    return summary


def flat_bet_roi(
    df: pd.DataFrame,
    model_prob_col: str,
    market_moneyline_col: str,
    outcome_col: str,
    edge_threshold: float = 0.03,
    stake: float = 1.0,
) -> dict:
    """
    Simulates flat-staking $1 on every game where the model's probability
    exceeds the market's implied probability (from moneyline) by more
    than edge_threshold. This is the real test: does finding an "edge"
    actually make money over a large sample, or does it just look good
    in a small one?

    market_moneyline_col: American odds for the home team, e.g. -150 or +130
    """
    from model import implied_prob_from_moneyline

    bets_placed = 0
    total_staked = 0.0
    total_return = 0.0

    for _, row in df.iterrows():
        model_prob = row[model_prob_col]
        ml = row[market_moneyline_col]
        implied = implied_prob_from_moneyline(ml)
        edge = model_prob - implied

        if edge > edge_threshold:
            bets_placed += 1
            total_staked += stake
            won = row[outcome_col] == 1
            if won:
                payout = stake * (ml / 100) if ml > 0 else stake * (100 / -ml)
                total_return += stake + payout
            # if lost, total_return += 0 (stake is gone)

    roi_pct = ((total_return - total_staked) / total_staked * 100) if total_staked > 0 else 0.0
    return {
        "bets_placed": bets_placed,
        "total_staked": total_staked,
        "total_return": total_return,
        "net_profit": total_return - total_staked,
        "roi_pct": roi_pct,
    }
