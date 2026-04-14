import os
import requests
import pandas as pd

API_KEY = "72e556d4e7c8bd392145742eee778b7df8b876a59a36632940cb9dcc9a6ea214"
BASE_URL = "https://api.odds-api.io/sports"

SPORT = "basketball_nba"

def get_odds():
    url = f"{BASE_URL}/{SPORT}/odds?apiKey={API_KEY}"
    resp = requests.get(url)
    resp.raise_for_status()
    data = resp.json()

    games = []
    for event in data.get("events", []):
        game_id = event.get("id")
        # find best odds for totals
        over_odds = None
        under_odds = None
        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market["key"] == "totals":
                    for outcome in market["outcomes"]:
                        if outcome["name"].lower().startswith("over"):
                            over_odds = outcome.get("price")
                        elif outcome["name"].lower().startswith("under"):
                            under_odds = outcome.get("price")

        games.append({
            "game_id": game_id,
            "over_odds": over_odds,
            "under_odds": under_odds
        })
    return pd.DataFrame(games)