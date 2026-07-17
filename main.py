"""
End-to-end demo using SYNTHETIC data.

This proves the pipeline (Elo -> features -> logistic regression ->
Monte Carlo simulation -> backtest) actually works, without needing
live internet access. Swap in real data.py output when you run this
on your own machine.

Run: python main.py
"""

import numpy as np
import pandas as pd

from elo import EloEngine
from features import TeamRunProfile, build_matchup_features
from model import WinProbabilityModel, implied_prob_from_moneyline
from simulate import simulate_game, print_simulation_report
from backtest import backtest_calibration, calibration_buckets, flat_bet_roi

np.random.seed(7)

TEAMS = ["Yankees", "Red Sox", "Dodgers", "Giants", "Astros", "Braves", "Mets", "Cubs"]

# ---------------------------------------------------------------------------
# 1. Build a synthetic season of historical games to train/calibrate on.
#    In production, this comes from data.py's get_schedule() over several
#    real seasons.
# ---------------------------------------------------------------------------
print("Generating synthetic historical season for demo purposes...")
true_strength = {t: np.random.normal(0, 60) for t in TEAMS}  # hidden "true" team quality

elo = EloEngine()
rows = []
for _ in range(1500):  # ~ a few seasons worth of games
    home, away = np.random.choice(TEAMS, size=2, replace=False)
    home_elo_pre = elo.get(home)
    away_elo_pre = elo.get(away)

    # simulate a "true" outcome using hidden strength + home field, then let Elo learn it
    true_home_edge = true_strength[home] - true_strength[away] + 24
    home_win_true_prob = 1 / (1 + 10 ** (-true_home_edge / 400))
    home_win = np.random.random() < home_win_true_prob

    home_runs = max(0, int(np.random.negative_binomial(6, 0.58)))
    away_runs = max(0, int(np.random.negative_binomial(6, 0.60)))
    if home_win and home_runs <= away_runs:
        home_runs = away_runs + 1
    if not home_win and away_runs <= home_runs:
        away_runs = home_runs + 1

    rest_adv = np.random.choice([-1, 0, 0, 0, 1])
    division_game = np.random.choice([0, 1], p=[0.7, 0.3])

    rows.append({
        "home_team": home, "away_team": away,
        "home_elo_pre": home_elo_pre, "away_elo_pre": away_elo_pre,
        "elo_diff": (home_elo_pre + 24) - away_elo_pre,
        "run_diff_expected": (home_runs - away_runs) + np.random.normal(0, 1.5),  # noisy proxy
        "rest_advantage": rest_adv,
        "is_division_game": division_game,
        "home_runs": home_runs, "away_runs": away_runs,
        "home_win": int(home_win),
    })

    elo.update(home, away, home_runs, away_runs)

history_df = pd.DataFrame(rows)
print(f"Generated {len(history_df)} synthetic historical games.")
print("\nFinal synthetic Elo ratings:")
for team, rating in sorted(elo.ratings.items(), key=lambda x: -x[1]):
    print(f"  {team:<12} {rating:6.1f}")

# ---------------------------------------------------------------------------
# 2. Train the win probability model on that history
# ---------------------------------------------------------------------------
print("\nTraining logistic regression win probability model...")
wp_model = WinProbabilityModel()
metrics = wp_model.fit(history_df)
print(f"  Brier score: {metrics['brier_score']:.4f}  (lower is better; 0.25 = coin flip)")
print(f"  Log loss:    {metrics['log_loss']:.4f}")
print(f"  AUC:         {metrics['auc']:.4f}  (0.5 = no skill, 1.0 = perfect)")

# ---------------------------------------------------------------------------
# 3. Build team run profiles (in production, from data.py season stats)
# ---------------------------------------------------------------------------
profiles = {
    t: TeamRunProfile(
        team=t,
        runs_scored_per_game=np.clip(4.4 + true_strength[t] / 150, 3.2, 5.8),
        runs_allowed_per_game=np.clip(4.4 - true_strength[t] / 150, 3.2, 5.8),
    )
    for t in TEAMS
}

# ---------------------------------------------------------------------------
# 4. Predict one upcoming game
# ---------------------------------------------------------------------------
home_team, away_team = "Dodgers", "Yankees"
elo_prob = elo.game_probability(home_team, away_team, home_pitcher_era_plus=135, away_pitcher_era_plus=110)

matchup = build_matchup_features(
    home=profiles[home_team],
    away=profiles[away_team],
    home_elo_win_prob=elo_prob["home_win_prob"],
    home_pitcher_era_plus=135,
    away_pitcher_era_plus=110,
)

model_features = {
    "elo_diff": elo_prob["home_elo_effective"] - elo_prob["away_elo_effective"],
    "run_diff_expected": matchup["run_diff_expected"],
    "rest_advantage": 0,
    "is_division_game": 0,
}
final_home_win_prob = wp_model.predict_proba(model_features)

print(f"\n{'#'*60}")
print(f"  PREDICTION: {away_team} @ {home_team}")
print(f"{'#'*60}")
print(f"  Elo-only home win prob:            {elo_prob['home_win_prob']*100:.1f}%")
print(f"  Model (Elo + run + situational):   {final_home_win_prob*100:.1f}%")
print(f"  Away team win prob:                {(1-final_home_win_prob)*100:.1f}%")

# example market lines for comparison (you'd pull these from a real odds feed)
market_ml_home, market_ml_away = -140, +120
market_spread_home = -1.5
market_total = 8.5

implied_home = implied_prob_from_moneyline(market_ml_home)
implied_away = implied_prob_from_moneyline(market_ml_away)
print(f"\n  Market implied prob (with vig):    {home_team} {implied_home*100:.1f}% / {away_team} {implied_away*100:.1f}%")
edge = final_home_win_prob - implied_home
print(f"  Model edge vs. market on {home_team}:  {edge*100:+.1f} percentage points")

# ---------------------------------------------------------------------------
# 5. Run the 10,000-simulation Monte Carlo for spread/total
# ---------------------------------------------------------------------------
sim_result = simulate_game(
    home_team=home_team,
    away_team=away_team,
    home_expected_runs=matchup["home_expected_runs"],
    away_expected_runs=matchup["away_expected_runs"],
    n_sims=10_000,
    market_spread_home=market_spread_home,
    random_seed=42,
)
print_simulation_report(sim_result, market_total=market_total)

# ---------------------------------------------------------------------------
# 6. Backtest: how calibrated was the model on the synthetic history?
# ---------------------------------------------------------------------------
history_df["model_prob"] = history_df.apply(
    lambda r: wp_model.predict_proba({
        "elo_diff": r["elo_diff"],
        "run_diff_expected": r["run_diff_expected"],
        "rest_advantage": r["rest_advantage"],
        "is_division_game": r["is_division_game"],
    }),
    axis=1,
)

cal = backtest_calibration(history_df, "model_prob", "home_win")
print(f"\n{'='*60}")
print("  BACKTEST ON HISTORICAL (SYNTHETIC) DATA")
print(f"{'='*60}")
print(f"  Games: {cal['n_games']}   Brier: {cal['brier_score']:.4f}   Log loss: {cal['log_loss']:.4f}")

buckets = calibration_buckets(history_df, "model_prob", "home_win")
print("\n  Calibration by probability bucket (predicted vs. actual home win rate):")
print(buckets.to_string())

print("\nDone. This confirms the pipeline runs end-to-end.")
print("Next: point data.py at real games and re-run with actual history.")
