"""
Win probability model.

Rather than trusting Elo *or* the run-expectation formula alone, we train
a logistic regression on historical games that blends both signals plus
a couple of situational features. This lets the data tell us how much to
trust each signal, and produces a calibrated probability we can validate
with a Brier score / log loss in backtest.py.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import joblib

FEATURE_COLUMNS = [
    "elo_diff",              # home effective Elo - away effective Elo
    "run_diff_expected",     # home_expected_runs - away_expected_runs
    "rest_advantage",        # home days rest - away days rest
    "is_division_game",      # 1/0, division games trend slightly different
]


class WinProbabilityModel:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)
        self.calibrated = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, target_col: str = "home_win"):
        """
        df must contain FEATURE_COLUMNS + target_col (1 if home team won).
        Uses Platt-scaling calibration (via CalibratedClassifierCV) so
        predicted probabilities are trustworthy, not just rank-ordered.
        """
        X = df[FEATURE_COLUMNS].values
        y = df[target_col].values

        X_train, X_cal, y_train, y_cal = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model.fit(X_train, y_train)
        try:
            # scikit-learn >= 1.6: prefit models must be wrapped with FrozenEstimator
            from sklearn.frozen import FrozenEstimator
            self.calibrated = CalibratedClassifierCV(FrozenEstimator(self.model), method="sigmoid")
        except ImportError:
            # scikit-learn < 1.6: cv="prefit" was the old API
            self.calibrated = CalibratedClassifierCV(self.model, method="sigmoid", cv="prefit")
        self.calibrated.fit(X_cal, y_cal)
        self.is_fitted = True

        # Report in-sample-ish calibration metrics on the held-out calibration split
        probs = self.calibrated.predict_proba(X_cal)[:, 1]
        return {
            "brier_score": brier_score_loss(y_cal, probs),
            "log_loss": log_loss(y_cal, probs),
            "auc": roc_auc_score(y_cal, probs),
            "n_train": len(X_train),
            "n_cal": len(X_cal),
        }

    def predict_proba(self, features: dict) -> float:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet. Call .fit() with historical data first.")
        x = np.array([[features[c] for c in FEATURE_COLUMNS]])
        return float(self.calibrated.predict_proba(x)[:, 1][0])

    def save(self, path: str):
        joblib.dump({"model": self.model, "calibrated": self.calibrated}, path)

    def load(self, path: str):
        obj = joblib.load(path)
        self.model = obj["model"]
        self.calibrated = obj["calibrated"]
        self.is_fitted = True


def implied_prob_from_moneyline(moneyline: int) -> float:
    """Convert American odds to implied probability (still includes the vig)."""
    if moneyline > 0:
        return 100 / (moneyline + 100)
    else:
        return -moneyline / (-moneyline + 100)


def remove_vig(prob_a: float, prob_b: float) -> tuple[float, float]:
    """Normalize two implied probabilities that sum to >1 (the vig) back to 100%."""
    total = prob_a + prob_b
    return prob_a / total, prob_b / total
