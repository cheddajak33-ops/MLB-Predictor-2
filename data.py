"""
Data ingestion for the MLB model.

IMPORTANT: This module makes real HTTP requests to MLB's public Stats API
and (optionally) pybaseball for advanced stats. It will NOT run inside a
sandboxed environment with restricted network access -- run it on your own
machine where you have normal internet access.

Install dependencies first:
    pip install requests pandas pybaseball

MLB Stats API is free, public, and requires no API key:
    https://statsapi.mlb.com/api/v1/...
"""

from __future__ import annotations
import requests
import pandas as pd
from datetime import date, timedelta

MLB_API = "https://statsapi.mlb.com/api/v1"


def get_schedule(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull completed games (date, teams, final score) between two dates
    (format YYYY-MM-DD). Used to build/backtest the Elo history.
    """
    url = f"{MLB_API}/schedule"
    params = {
        "sportId": 1,
        "startDate": start_date,
        "endDate": end_date,
        "gameType": "R",  # regular season; use "P" for playoffs
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            if g.get("status", {}).get("abstractGameState") != "Final":
                continue
            teams = g["teams"]
            rows.append({
                "game_pk": g["gamePk"],
                "date": date_block["date"],
                "home_team": teams["home"]["team"]["name"],
                "away_team": teams["away"]["team"]["name"],
                "home_runs": teams["home"].get("score"),
                "away_runs": teams["away"].get("score"),
            })
    return pd.DataFrame(rows)


def get_upcoming_games(target_date: str | None = None) -> pd.DataFrame:
    """Pull today's (or a given date's) scheduled games with probable pitchers."""
    if target_date is None:
        target_date = date.today().isoformat()
    url = f"{MLB_API}/schedule"
    params = {
        "sportId": 1,
        "date": target_date,
        "hydrate": "probablePitcher,team",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            teams = g["teams"]
            rows.append({
                "game_pk": g["gamePk"],
                "date": date_block["date"],
                "home_team": teams["home"]["team"]["name"],
                "away_team": teams["away"]["team"]["name"],
                "home_pitcher": teams["home"].get("probablePitcher", {}).get("fullName"),
                "away_pitcher": teams["away"].get("probablePitcher", {}).get("fullName"),
            })
    return pd.DataFrame(rows)


def get_team_season_stats(season: int) -> pd.DataFrame:
    """
    Pull team-level batting/pitching rates for a season (runs/game,
    runs allowed/game, OBP, ERA, etc.) -- used as fallback features
    when Elo alone isn't enough, and to seed the run-scoring simulation.
    """
    url = f"{MLB_API}/teams/stats"
    rows = []
    for group in ["hitting", "pitching"]:
        params = {"sportId": 1, "season": season, "group": group, "stats": "season"}
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        for stat_block in data.get("stats", []):
            for split in stat_block.get("splits", []):
                team = split["team"]["name"]
                stat = split["stat"]
                stat["team"] = team
                stat["group"] = group
                rows.append(stat)
    return pd.DataFrame(rows)


def get_pitcher_era_plus(pitcher_name: str, season: int) -> float | None:
    """
    Optional: look up a starting pitcher's ERA+ for the season.
    Requires pybaseball (pip install pybaseball) since MLB Stats API
    doesn't expose ERA+ directly.
    """
    try:
        from pybaseball import pitching_stats
    except ImportError:
        return None
    df = pitching_stats(season, season, qual=1)
    match = df[df["Name"] == pitcher_name]
    if match.empty:
        return None
    return float(match.iloc[0]["ERA+"])


if __name__ == "__main__":
    # Example usage once you run this with real internet access:
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    today = date.today().isoformat()
    print("Fetching recent completed games...")
    games = get_schedule(yesterday, yesterday)
    print(games)

    print("\nFetching today's probable starters...")
    upcoming = get_upcoming_games(today)
    print(upcoming)
