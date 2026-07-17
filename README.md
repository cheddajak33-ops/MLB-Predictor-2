# MLB Prediction Model

A real, evidence-based MLB prediction pipeline: Elo ratings → run-scoring
features → calibrated logistic regression win probability → Monte Carlo
simulation for spread/total → backtesting against market lines.

No numerology, gematria, or date-digit-sum inputs. Every number in here
either comes from actual game data or is a documented statistical
technique (Elo, negative binomial run modeling, Platt calibration).

## Why these choices

- **Elo** captures team strength as a single number that updates game by
  game — well-validated in baseball (FiveThirtyEight ran this for years).
- **Negative binomial**, not plain Poisson, for run scoring — MLB scoring
  is over-dispersed (more shutouts *and* more blowouts than Poisson
  predicts).
- **Logistic regression with calibration**, not a black box — lets you see
  exactly how much weight Elo vs. run-expectation vs. situational factors
  get, and CalibratedClassifierCV keeps the output probabilities honest
  (a "70%" prediction should be right about 70% of the time).
- **Backtesting is not optional.** `backtest.py` is what tells you if the
  model has a real edge over the market or if it's just noise that
  happened to look good.

## Files

| File | Purpose |
|---|---|
| `elo.py` | Team Elo ratings, home field, starting pitcher adjustment |
| `data.py` | Pulls real historical/upcoming games from MLB's free Stats API |
| `features.py` | Converts team stats into matchup-specific expected runs |
| `model.py` | Logistic regression win probability model + calibration |
| `simulate.py` | 10,000-run Monte Carlo simulation for spread/total |
| `backtest.py` | Calibration checking + flat-bet ROI simulation vs. market |
| `main.py` | End-to-end demo (synthetic data, proves the pipeline works) |

## Setup

```bash
pip install pandas numpy scikit-learn scipy requests joblib
# optional, for pitcher ERA+ lookups:
pip install pybaseball
```

## Quick start (synthetic demo — runs anywhere, no internet needed)

```bash
python main.py
```

This proves the full pipeline works: it generates a fake season, trains
the model, predicts a game, runs 10,000 simulations, and backtests
calibration. **Do not use these particular numbers for real decisions —
it's synthetic data.**

## Using it for real

1. **Pull real historical games** (run this on a machine with normal
   internet access — my sandbox here can't reach external sports APIs):

   ```python
   from data import get_schedule
   games = get_schedule("2023-04-01", "2024-10-01")
   ```

2. **Build Elo history** by feeding each game through `EloEngine.update()`
   in chronological order. Call `.regress_to_mean()` between seasons.

3. **Get team season stats** for the run-expectation model:
   ```python
   from data import get_team_season_stats
   stats = get_team_season_stats(2025)
   ```

4. **Train the win probability model** on several seasons of history
   (aim for 2,000+ games minimum — `WinProbabilityModel.fit()`).

5. **Predict today's games**:
   ```python
   from data import get_upcoming_games
   today = get_upcoming_games()
   # for each game: build EloEngine.game_probability(), features.build_matchup_features(),
   # then wp_model.predict_proba() and simulate.simulate_game()
   ```

6. **Get real market lines** (moneyline, spread, total) from an odds API
   — The Odds API, Action Network, or your sportsbook — and run
   `backtest.py`'s `flat_bet_roi()` over a full season before trusting
   any of this with real money.

## Honest limitations

- **Elo + season stats won't catch bullpen fatigue, lineup changes, or
  weather on a given day** unless you feed those in as extra features.
  The `features.py` structure is built to accept more inputs — add them
  as you get comfortable with the pipeline.
- **A model that doesn't beat the closing line over a large sample
  (100+ games, ideally a full season) doesn't have a real edge.** Sports
  books are professionally priced; beating them consistently is hard.
  Treat any early "edge" you see with skepticism until backtested widely.
- **Never bet based on a single day's output.** Even a well-calibrated
  model will be "wrong" on any individual game — the value is in the
  probabilities being accurate *on average across hundreds of games*.
- This is a decision-support tool. It is not a lock, it is not guaranteed
  income, and no formula (numerology-based or evidence-based) can predict
  individual random events like a single baseball game with certainty.

## Extending it

- Swap logistic regression for XGBoost/LightGBM once you have enough
  historical data (5,000+ games) — `model.py`'s `FEATURE_COLUMNS` list is
  the place to add features like bullpen ERA, recent form, weather, or
  betting-line movement.
- Add park factors (`features.py` already accepts a `park_factor` arg).
- Track your own predictions over a season in a CSV and re-run
  `backtest.py` against it monthly — that's the real proof of concept.
