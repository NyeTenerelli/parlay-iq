"""
PIPELINE — Fixed Version
Fixes:
- PlayerModel.predict receives a properly built feature DataFrame, not a raw dict
- TeamModel.predict called via predict_from_players() wrapper
- All DataFrames validated for column consistency before predict calls
- Order of operations: players → teams → games → parlays (enforced)
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pipeline.player_model import PlayerModel
from pipeline.team_model import TeamModel
from pipeline.game_model import GameModel
from pipeline.parlay_engine import ParlayEngine
import requests


class ParlayIQPipeline:
    # Add this lookup dict as a class constant at the top of ParlayIQPipeline
    NBA_TEAM_NAMES = {
        1610612737: 'Atlanta Hawks',
        1610612738: 'Boston Celtics',
        1610612739: 'Cleveland Cavaliers',
        1610612740: 'New Orleans Pelicans',
        1610612741: 'Chicago Bulls',
        1610612742: 'Dallas Mavericks',
        1610612743: 'Denver Nuggets',
        1610612744: 'Golden State Warriors',
        1610612745: 'Houston Rockets',
        1610612746: 'Los Angeles Clippers',
        1610612747: 'Los Angeles Lakers',
        1610612748: 'Miami Heat',
        1610612749: 'Milwaukee Bucks',
        1610612750: 'Minnesota Timberwolves',
        1610612751: 'Brooklyn Nets',
        1610612752: 'New York Knicks',
        1610612753: 'Orlando Magic',
        1610612754: 'Indiana Pacers',
        1610612755: 'Philadelphia 76ers',
        1610612756: 'Phoenix Suns',
        1610612757: 'Portland Trail Blazers',
        1610612758: 'Sacramento Kings',
        1610612759: 'San Antonio Spurs',
        1610612760: 'Oklahoma City Thunder',
        1610612761: 'Toronto Raptors',
        1610612762: 'Utah Jazz',
        1610612763: 'Memphis Grizzlies',
        1610612764: 'Washington Wizards',
        1610612765: 'Detroit Pistons',
        1610612766: 'Charlotte Hornets',
    }

    def fetch_all_odds(self, api_key: str) -> list:
        url = "https://therundown-therundown-v1.p.rapidapi.com/sports/4/odds"  # 4 = NBA
        headers = {
            "X-RapidAPI-Key": api_key,
            "X-RapidAPI-Host": "therundown-therundown-v1.p.rapidapi.com"
        }
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data.get('events', [])
        except Exception as e:
            print(f"Failed to fetch odds: {e}")
            return []

    def match_odds_by_teams(self, odds_data: list, home_team_id: int, away_team_id: int) -> dict:
        home_name = self.NBA_TEAM_NAMES.get(home_team_id, '').lower()
        away_name = self.NBA_TEAM_NAMES.get(away_team_id, '').lower()

        for event in odds_data:
            teams = event.get('teams_normalized', [])
            home = next((t for t in teams if t.get('is_home') == 1), None)
            away = next((t for t in teams if t.get('is_home') == 0), None)

            if not home or not away:
                continue

            if home['name'].lower() == home_name and away['name'].lower() == away_name:
                lines = event.get('lines', {})
                for bookmaker_id, line in lines.items():
                    total = line.get('total', {})
                    over = total.get('over', -110)
                    under = total.get('under', -110)
                    return {'over': int(over), 'under': int(under)}

        print(f"No odds found for {home_name} vs {away_name}")
        return {'over': -110, 'under': -110}

    def __init__(self):
        self.player_model = PlayerModel()
        self.team_model   = TeamModel()
        self.game_model   = GameModel()
        self.parlay_engine = ParlayEngine()

    # ── LOAD MODELS ───────────────────────────────────────────────────────────
    def load_models(self):
        self.player_model  = PlayerModel.load('player_model.pkl')
        self.team_model    = TeamModel.load('team_model.pkl')
        self.game_model    = GameModel.load('game_model.pkl')
        print("All models loaded")

    # ── STEP 1: BUILD PLAYER FEATURES ────────────────────────────────────────
    def build_player_features_for_roster(
        self,
        player_logs_df: pd.DataFrame,
        roster: list,
        game_date: str,
        opp_defrtg: float = 112.0
    ) -> list:
        """
        FIX: Build a proper feature DataFrame for each player before
        calling player_model.predict(). Never pass raw dicts.

        player_logs_df: historical game logs for all players
        roster: list of player_ids to predict for
        game_date: the upcoming game date (string)
        opp_defrtg: opponent defensive rating (from team stats)
        """
        predictions = []

        for player_id in roster:
            # Filter to this player's history only
            player_df = player_logs_df[
                player_logs_df['PLAYER_ID'] == player_id
            ].copy()

            if len(player_df) < 3:
                print(f"Skipping player {player_id} — not enough history")
                continue

            # Build features using the model's own feature builder
            player_df = self.player_model.build_features(player_df)

            # Add opponent defensive context
            player_df['OPP_DEFRTG_L10'] = opp_defrtg
            player_df['OPP_PTS_ALLOWED_PG_L10'] = opp_defrtg  # approximation

            # FIX: Use the most recent row as the feature row for prediction
            # This represents "going into the next game"
            latest_row = player_df.sort_values('GAME_DATE').tail(1).copy()
            latest_row = latest_row.reset_index(drop=True)

            # Validate all required feature columns exist
            for col in self.player_model.feature_columns or []:
                if col not in latest_row.columns:
                    latest_row[col] = 0

            # FIX: pass DataFrame directly, not dict
            try:
                pred = self.player_model.predict(latest_row)
                pred['player_id'] = player_id

                # Estimate minutes weight from rolling average
                if 'MIN_L10' in latest_row.columns:
                    pred['minutes_weight'] = float(latest_row['MIN_L10'].iloc[0])
                else:
                    pred['minutes_weight'] = 20.0  # default

                predictions.append(pred)
            except Exception as e:
                print(f"Player {player_id} prediction failed: {e}")
                continue

        return predictions

    # ── STEP 2: BUILD TEAM FEATURES ───────────────────────────────────────────
    def build_team_context(
        self,
        team_stats_df: pd.DataFrame,
        team_id: int,
        is_home: int,
        rest_days: float,
        opponent_id: int = None
    ) -> dict:
        """
        Build team context dict from historical stats.
        Returns the most recent rolling averages for this team.
        """
        team_df = team_stats_df[team_stats_df['TEAM_ID'] == team_id].copy()

        if len(team_df) == 0:
            print(f"Warning: no stats found for team {team_id}")
            return {'IS_HOME': is_home, 'REST_DAYS': rest_days, 'IS_B2B': int(rest_days == 1)}

        team_df = self.team_model.build_features(team_df)
        latest = team_df.sort_values('GAME_DATE').tail(1).iloc[0].to_dict()

        # Override with known upcoming game context
        latest['IS_HOME'] = is_home
        latest['REST_DAYS'] = rest_days
        latest['IS_B2B'] = int(rest_days == 1)

        return latest

    # ── STEP 3: RUN DAILY PREDICTIONS ─────────────────────────────────────────
    def run_daily_predictions(
        self,
        todays_games: list,
        team_stats_df: pd.DataFrame,
        player_logs_df: pd.DataFrame,
        rosters: dict,
        bankroll: float = 1000.0
    ) -> pd.DataFrame:
        """
        Full pipeline: players → teams → games → parlays

        todays_games: list of dicts:
            { game_id, home_team_id, away_team_id,
              home_rest_days, away_rest_days,
              book_total, book_spread,
              home_defrtg, away_defrtg }

        rosters: dict { team_id: [player_id, ...] }
        """
        all_game_predictions = []

        for game in todays_games:
            print(f"\nProcessing game {game['game_id']}...")

            # ── STEP 1: Player predictions ──────────────────────────────────
            home_roster = rosters.get(game['home_team_id'], [])
            away_roster = rosters.get(game['away_team_id'], [])

            # FIX: build feature DataFrames for each player, not raw dicts
            home_player_preds = self.build_player_features_for_roster(
                player_logs_df=player_logs_df,
                roster=home_roster,
                game_date=game.get('game_date', str(datetime.today().date())),
                opp_defrtg=game.get('away_defrtg', 112.0)
            )
            away_player_preds = self.build_player_features_for_roster(
                player_logs_df=player_logs_df,
                roster=away_roster,
                game_date=game.get('game_date', str(datetime.today().date())),
                opp_defrtg=game.get('home_defrtg', 112.0)
            )

            # ── STEP 2: Team predictions ─────────────────────────────────────
            home_context = self.build_team_context(
                team_stats_df=team_stats_df,
                team_id=game['home_team_id'],
                is_home=1,
                rest_days=game.get('home_rest_days', 2),
                opponent_id=game['away_team_id']
            )
            away_context = self.build_team_context(
                team_stats_df=team_stats_df,
                team_id=game['away_team_id'],
                is_home=0,
                rest_days=game.get('away_rest_days', 2),
                opponent_id=game['home_team_id']
            )

            # FIX: Use predict_from_players wrapper — aggregates player list
            # into team feature row, then calls predict()
            home_team_pred = self.team_model.predict_from_players(
                player_predictions=home_player_preds,
                team_context=home_context
            )
            away_team_pred = self.team_model.predict_from_players(
                player_predictions=away_player_preds,
                team_context=away_context
            )

            # ── STEP 3: Game prediction ──────────────────────────────────────
            # Build game feature row from both teams
            game_features = self._build_game_features(
                home_context=home_context,
                away_context=away_context,
                home_team_pred=home_team_pred,
                away_team_pred=away_team_pred,
                game=game
            )

            game_pred = self.game_model.predict(game_features)

            predicted_total = home_team_pred['predicted_score'] + away_team_pred['predicted_score']
            book_total = game.get('book_total', 224.5)
            gap = predicted_total - book_total
            over_prob = 1 / (1 + np.exp(-gap / 8))
            over_prob = max(0.05, min(0.95, over_prob))
            game_pred['over_probability'] = round(over_prob, 4)
            game_pred['under_probability'] = round(1 - over_prob, 4)
            game_pred['over_pick'] = 'OVER' if over_prob > 0.5 else 'UNDER'
            game_pred['confidence'] = round(max(over_prob, 1 - over_prob), 4)

            # EV vs book line
            book_total_odds = game.get('book_total_odds', -110)
            ev_result = self.game_model.calculate_ev(
                your_probability=game_pred['over_probability'],
                american_odds=book_total_odds,
                bet_type='total'
            )

            # Spread EV
            book_spread_odds = game.get('book_spread_odds', -110)
            spread = game_pred['predicted_spread']
            spread_prob = 1 / (1 + np.exp(-spread / 6))
            spread_prob = max(0.01, min(0.99, spread_prob))
            spread_ev = self.game_model.calculate_ev(
                your_probability=spread_prob,
                american_odds=book_spread_odds,
                bet_type='spread'
            )

            all_game_predictions.append({
                'game_id':            game['game_id'],
                'matchup':            f"{self.NBA_TEAM_NAMES.get(game['away_team_id'], game['away_team_id'])} @ {self.NBA_TEAM_NAMES.get(game['home_team_id'], game['home_team_id'])}",  # ADD THIS
                'home_team_id':       game['home_team_id'],
                'away_team_id':       game['away_team_id'],
                'predicted_home_pts': home_team_pred['predicted_score'],
                'predicted_away_pts': away_team_pred['predicted_score'],
                'predicted_total':    home_team_pred['predicted_score'] + away_team_pred['predicted_score'],
                'book_total':         game.get('book_total', 224.5),
                'over_probability':   game_pred['over_probability'],
                'over_pick':          game_pred['over_pick'],
                'total_ev':           ev_result['ev_per_100'],
                'total_edge':         ev_result['edge'],
                'spread_prediction':  game_pred['predicted_spread'],
                'spread_ev':          spread_ev['ev_per_100'],
                'is_positive_ev':     ev_result['is_positive_ev'],
                'confidence':         game_pred['confidence'],
                'home_player_preds':  home_player_preds,
                'away_player_preds':  away_player_preds,
            })

        predictions_df = pd.DataFrame(all_game_predictions)


        API_KEY = "c6004fa67cms597414a4a22109350116557jsn2803bee0c172"
        
        odds_data = self.fetch_all_odds(API_KEY)  # one API call total

        predictions_df['over_odds'] = -110
        predictions_df['under_odds'] = -110

        for i, row in predictions_df.iterrows():
            odds = self.match_odds_by_teams(
                odds_data,
                home_team_id=row['home_team_id'],
                away_team_id=row['away_team_id']
            )
            predictions_df.at[i, 'over_odds'] = odds['over']
            predictions_df.at[i, 'under_odds'] = odds['under']

        # ── STEP 4: Generate parlays from positive EV games ──────────────────
        parlays = self._generate_parlays(predictions_df, bankroll)

        return predictions_df, parlays

    # ── GAME FEATURE BUILDER ──────────────────────────────────────────────────
    def _build_game_features(
        self,
        home_context: dict,
        away_context: dict,
        home_team_pred: dict,
        away_team_pred: dict,
        game: dict
    ) -> pd.DataFrame:
        """
        Combine home + away context into a single game feature row.
        FIX: Ensures consistent columns that game_model.predict() expects.
        """
        features = {
            'IS_HOME':             1,
            'REST_DAYS':           home_context.get('REST_DAYS', 2),
            'book_total':   game.get('book_total', 224.5),
            'IS_B2B':              home_context.get('IS_B2B', 0),
            'TEAM_PTS_L10':        home_context.get('PTS_L10', 112.0),
            'TEAM_FG_PCT_L10':     home_context.get('FG_PCT_L10', 0.46),
            'TEAM_FG3_PCT_L10':    home_context.get('FG3_PCT_L10', 0.35),
            'TEAM_PTS_ALLOWED_L10': home_context.get('PTS_ALLOWED_L10', 112.0),
            'OPP_PTS_L10':         away_context.get('PTS_L10', 112.0),
            'OPP_FG_PCT_L10':      away_context.get('FG_PCT_L10', 0.46),
            'OPP_PTS_ALLOWED_L10': away_context.get('PTS_ALLOWED_L10', 112.0),
            'EXPECTED_TOTAL':      home_team_pred['predicted_score'] + away_team_pred['predicted_score'],
            'REST_ADVANTAGE':      home_context.get('REST_DAYS', 2) - away_context.get('REST_DAYS', 2),
            'PACE_DIFFERENTIAL':   home_context.get('EST_PACE_L10', 100) - away_context.get('EST_PACE_L10', 100),
            'B2B_ADVANTAGE':       away_context.get('IS_B2B', 0) - home_context.get('IS_B2B', 0),
            'DAYS_INTO_SEASON':    home_context.get('DAYS_INTO_SEASON', 90),
            'IS_SECOND_HALF':      home_context.get('IS_SECOND_HALF', 0),
            'IS_LATE_SEASON':      home_context.get('IS_LATE_SEASON', 0),
            'circadian_advantage': game.get('circadian_advantage', 0),
            'TIMEZONE_CROSSINGS':  game.get('TIMEZONE_CROSSINGS', 0),
            'TRAVEL_MILES':        game.get('travel_miles', 500),
            'IS_PLAYOFF_RACE':     home_context.get('IS_PLAYOFF_RACE', 0),
            'GAMES_L7':            home_context.get('GAMES_L7', 3),
            'ROAD_TRIP_LENGTH':    away_context.get('ROAD_TRIP_LENGTH', 1),
            'LINE_MOVEMENT':       game.get('LINE_MOVEMENT', 0),
            'REVERSE_LINE_MOVEMENT': game.get('REVERSE_LINE_MOVEMENT', 0),
            'PINNACLE_IMPLIED_PROB': game.get('PINNACLE_IMPLIED_PROB', 0.5),
            'public_pct_over':     game.get('public_pct_over', 50),
        }
        return pd.DataFrame([features])

    # ── PARLAY GENERATOR ──────────────────────────────────────────────────────
    def _generate_parlays(
        self,
        predictions_df: pd.DataFrame,
        bankroll: float
    ) -> list:
        """
        Build correlated 2-3 leg parlays from positive EV games.
        """
        parlays = []

        # Only use games with positive EV
        positive_ev = predictions_df[predictions_df['is_positive_ev'] == True]

        if len(positive_ev) < 2:
            print("Not enough positive EV games for parlays today")
            return parlays

        # Generate 2-leg parlays from top confident picks
        top_picks = positive_ev.nlargest(6, 'confidence')

        for i in range(len(top_picks)):
            for j in range(i + 1, len(top_picks)):
                row_i = top_picks.iloc[i]
                row_j = top_picks.iloc[j]
                if row_i["game_id"] == row_j["game_id"]:
                    continue
                
                if row_i['over_probability'] < 0.54:
                    continue
                if row_i['total_edge'] < 0.03:
                    continue
                if row_i['total_ev'] < 2:
                    continue

                if row_j['over_probability'] < 0.54:
                    continue
                if row_j['total_edge'] < 0.03:
                    continue
                if row_j['total_ev'] < 2:
                    continue
                # Build leg dicts
                leg1 = {
                    'type':        'total_over' if row_i['over_pick'] == 'OVER' else 'total_under',
                    'probability': row_i['over_probability'] if row_i['over_pick'] == 'OVER' else 1 - row_i['over_probability'],
                    'odds': int(row_i['over_odds']) if row_i['over_pick'] == 'OVER' else int(row_i['under_odds']),
                    'label':       f"Game {row_i['matchup']} {row_i['over_pick']}"
                }
                leg2 = {
                    'type':        'total_over' if row_j['over_pick'] == 'OVER' else 'total_under',
                    'probability': row_j['over_probability'] if row_j['over_pick'] == 'OVER' else 1 - row_j['over_probability'],
                    'odds': int(row_j['over_odds']) if row_j['over_pick'] == 'OVER' else int(row_j['under_odds']),
                    'label':       f"Game {row_j['matchup']} {row_j['over_pick']}"
                    # i TO j ON odds
                }

                parlay = self.parlay_engine.build_parlay(
                    legs=[leg1, leg2],
                    bankroll=bankroll
                )
                
                if parlay.get('is_positive_ev'):
                        parlays.append(parlay)

        # Sort by EV
        parlays.sort(key=lambda x: x.get('ev_per_100', 0), reverse=True)
        return parlays[:10]  # return top 10 parlays


# ── USAGE EXAMPLE ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    pipeline = ParlayIQPipeline()
    pipeline.load_models()

    # Example game
    todays_games = [{
        'game_id':          'GAME001',
        'home_team_id':     1610612747,  # Lakers
        'away_team_id':     1610612738,  # Celtics
        'home_rest_days':   3,
        'away_rest_days':   1,           # Celtics on B2B
        'book_total':       224.5,
        'book_total_odds':  -110,
        'book_spread':      -3.5,
        'book_spread_odds': -110,
        'home_defrtg':      109.1,
        'away_defrtg':      112.4,
        'circadian_advantage': 2,        # West hosts East
        'TIMEZONE_CROSSINGS':  3,
        'travel_miles':        2600,
        'public_pct_over':     62,
        'LINE_MOVEMENT':       -1.0,     # total moved down
        'REVERSE_LINE_MOVEMENT': 1,      # public on over but line dropped
    }]

    # These would come from your data pipeline
    team_stats_df  = pd.read_csv('cleaned_games.csv')
    player_logs_df = pd.read_csv('player_logs.csv')
    rosters = {
        1610612747: [2544, 1629029],  # Lakers: LeBron, AD
        1610612738: [1628369, 1627759]  # Celtics: Tatum, Brown
    }

    predictions, parlays = pipeline.run_daily_predictions(
        todays_games=todays_games,
        team_stats_df=team_stats_df,
        player_logs_df=player_logs_df,
        rosters=rosters,
        bankroll=1000.0
    )

    print("\n=== PREDICTIONS ===")
    print(predictions[['game_id', 'predicted_total', 'book_total', 'over_pick', 'total_ev', 'confidence']])

    print("\n=== TOP PARLAYS ===")
    for p in parlays[:3]:
        print(f"Legs: {p['legs']}")
        print(f"Odds: {p['combined_odds']} | EV: ${p['ev_per_100']:.2f} per $100 | Bet: ${p['recommended_bet']}")
        print(f"Tier: {p['tier']}")
        print()


