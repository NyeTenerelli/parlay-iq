"""
FEATURE ENGINEERING
Shared feature builder used by player_model, team_model, and game_model.
Centralizes all rolling averages, pace, matchup features, and context flags.

Usage:
    from pipeline.feature_engineering import FeatureEngineer
    fe = FeatureEngineer()
    player_df = fe.build_player_features(raw_logs_df)
    team_df   = fe.build_team_features(raw_teams_df)
    game_df   = fe.build_game_features(home_row, away_row, game_context)
"""

import pandas as pd
import numpy as np
from datetime import datetime


class FeatureEngineer:
    """
    Builds all ML-ready features for the ParlayIQ pipeline.

    Three main methods:
        build_player_features(df)  →  adds rolling PTS/REB/AST/MIN features
        build_team_features(df)    →  adds pace, off/def rating, rest
        build_game_features(...)   →  merges two team rows into one game row
    """

    # Season start date used for "days into season" feature
    SEASON_START = '2024-10-22'

    # League averages used as fallbacks when data is missing
    LEAGUE_AVG = {
        'DEFRTG':          112.0,
        'PACE':            100.0,
        'PTS_PG':          112.0,
        'FG_PCT':          0.46,
        'FG3_PCT':         0.355,
        'TRAVEL_MILES':    500.0,
    }

    # ── PLAYER FEATURES ───────────────────────────────────────────────────────
    def build_player_features(
        self,
        df: pd.DataFrame,
        opp_defrtg_map: dict = None
    ) -> pd.DataFrame:
        """
        Builds all player-level features from a game-log DataFrame.

        Args:
            df:              Raw player game logs. Must have columns:
                             PLAYER_ID, GAME_DATE, MATCHUP,
                             PTS, REB, AST, MIN, FGA, FG3A, FTA
            opp_defrtg_map:  Optional dict { TEAM_ABBREVIATION: defrtg_float }
                             used to look up opponent defensive rating.

        Returns:
            df with all feature columns added (original rows preserved).
        """
        df = df.copy()
        df = df.sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

        # ── Rolling averages ──────────────────────────────────────────────────
        for stat in ['PTS', 'REB', 'AST', 'MIN', 'FGA', 'FG3A', 'FTA']:
            if stat not in df.columns:
                continue
            grp = df.groupby('PLAYER_ID')[stat].shift(1)  # exclude current game
            # Rolling averages for past 5, 10, and 20 games (with min_periods to allow early-season rows)
            df[f'{stat}_L5']  = grp.rolling(5,  min_periods=2).mean().reset_index(level=0, drop=True)
            df[f'{stat}_L10'] = grp.rolling(10, min_periods=3).mean().reset_index(level=0, drop=True)
            df[f'{stat}_L20'] = grp.rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)

        # ── Composite: PRA ────────────────────────────────────────────────────
        for window, col_suffix in [(5, 'L5'), (10, 'L10')]:
            pts_col = f'PTS_{col_suffix}'
            reb_col = f'REB_{col_suffix}'
            ast_col = f'AST_{col_suffix}'
            # Only compute PRA if all three components are present
            if all(c in df.columns for c in [pts_col, reb_col, ast_col]):
                df[f'PRA_{col_suffix}'] = df[pts_col] + df[reb_col] + df[ast_col]

        # ── Trend: recent vs longer average ──────────────────────────────────
        for stat in ['PTS', 'MIN', 'AST', 'REB']:
            l5  = f'{stat}_L5'
            l10 = f'{stat}_L10'
            if l5 in df.columns and l10 in df.columns:
                df[f'{stat}_TREND'] = df[l5] - df[l10]

        # ── Usage rate proxy ──────────────────────────────────────────────────
        if 'FGA_L10' in df.columns and 'MIN_L10' in df.columns:
            df['USG_PROXY_L10'] = df['FGA_L10'] / df['MIN_L10'].replace(0, 1)

        # ── Context features ──────────────────────────────────────────────────
        if 'MATCHUP' in df.columns:
            df['IS_HOME'] = df['MATCHUP'].str.contains('vs\\.', na=False).astype(int)

            # Extract opponent abbreviation from matchup (e.g. "BOS @ LAL" → "LAL")
            df['OPP_ABBR'] = df['MATCHUP'].str.extract(r'(?:vs\.|@)\s+([A-Z]+)')

        df['REST_DAYS'] = (
            df.groupby('PLAYER_ID')['GAME_DATE']
            .diff().dt.days.fillna(3)
            .clip(1, 10)
        )
        df['IS_B2B'] = (df['REST_DAYS'] == 1).astype(int)

        # Days into season
        season_start = pd.to_datetime(self.SEASON_START)
        df['DAYS_INTO_SEASON'] = (df['GAME_DATE'] - season_start).dt.days.clip(0)

        # ── Opponent defensive rating ─────────────────────────────────────────
        if opp_defrtg_map and 'OPP_ABBR' in df.columns:
            df['OPP_DEFRTG_L10'] = df['OPP_ABBR'].map(opp_defrtg_map).fillna(self.LEAGUE_AVG['DEFRTG'])
        else:
            df['OPP_DEFRTG_L10'] = self.LEAGUE_AVG['DEFRTG']

        df['OPP_PTS_ALLOWED_PG_L10'] = df.get('OPP_DEFRTG_L10', self.LEAGUE_AVG['DEFRTG'])

        return df

    # ── TEAM FEATURES ─────────────────────────────────────────────────────────
    def build_team_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Builds team-level rolling features from a team game-log DataFrame.

        Args:
            df:  Team game logs. Expected columns:
                 TEAM_ID, GAME_DATE, MATCHUP,
                 PTS, FG_PCT, FG3_PCT, FG3A, FTA,
                 AST, TOV, OREB, DREB, PF, PLUS_MINUS, WL

        Returns:
            df with rolling averages, pace estimate, rest flags.
        """
        df = df.copy()
        df = df.sort_values(['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

        stat_cols = ['PTS', 'FG_PCT', 'FG3_PCT', 'FG3A', 'FTA',
                     'AST', 'TOV', 'OREB', 'DREB', 'PF', 'PLUS_MINUS']

        for stat in stat_cols:
            if stat not in df.columns:
                continue
            grp = df.groupby('TEAM_ID')[stat].shift(1)
            df[f'{stat}_L5']  = grp.rolling(5,  min_periods=2).mean().reset_index(level=0, drop=True)
            df[f'{stat}_L10'] = grp.rolling(10, min_periods=3).mean().reset_index(level=0, drop=True)

        # ── Pace estimate (possessions proxy) ─────────────────────────────────
        # Formula: possessions ≈ FGA + 0.44*FTA - OREB + TOV
        if all(c in df.columns for c in ['FG3A', 'FTA']):
            df['EST_PACE'] = df['FG3A'] + 0.44 * df['FTA']
            df['EST_PACE_L10'] = (
                df.groupby('TEAM_ID')['EST_PACE']
                .shift(1).rolling(10, min_periods=3).mean()
                .reset_index(level=0, drop=True)
            )

        # ── Points allowed (opponent PTS) ─────────────────────────────────────
        # Derived by pairing rows with same GAME_ID
        if 'GAME_ID' in df.columns:
            pts_allowed = (
                df[['GAME_ID', 'TEAM_ID', 'PTS']]
                .copy()
                .rename(columns={'PTS': 'OPP_PTS', 'TEAM_ID': 'OPP_TEAM_ID'})
            )
            df = df.merge(
                pts_allowed,
                on='GAME_ID',
                how='left'
            )
            # Keep only rows where OPP_TEAM_ID != TEAM_ID
            df = df[df['OPP_TEAM_ID'] != df['TEAM_ID']].copy()
            df['PTS_ALLOWED_L10'] = (
                df.groupby('TEAM_ID')['OPP_PTS']
                .shift(1).rolling(10, min_periods=3).mean()
                .reset_index(level=0, drop=True)
            )

        # ── Win/loss streak ───────────────────────────────────────────────────
        if 'WL' in df.columns:
            df['WIN'] = (df['WL'] == 'W').astype(int)
            df['WIN_RATE_L10'] = (
                df.groupby('TEAM_ID')['WIN']
                .shift(1).rolling(10, min_periods=3).mean()
                .reset_index(level=0, drop=True)
            )

        # ── Context flags ─────────────────────────────────────────────────────
        if 'MATCHUP' in df.columns:
            df['IS_HOME'] = df['MATCHUP'].str.contains('vs\\.', na=False).astype(int)

        df['REST_DAYS'] = (
            df.groupby('TEAM_ID')['GAME_DATE']
            .diff().dt.days.fillna(3)
            .clip(1, 10)
        )
        df['IS_B2B'] = (df['REST_DAYS'] == 1).astype(int)

        season_start = pd.to_datetime(self.SEASON_START)
        df['DAYS_INTO_SEASON'] = (df['GAME_DATE'] - season_start).dt.days.clip(0)
        df['IS_SECOND_HALF']   = (df['DAYS_INTO_SEASON'] > 90).astype(int)
        df['IS_LATE_SEASON']   = (df['DAYS_INTO_SEASON'] > 140).astype(int)

        return df

    # ── GAME FEATURES ─────────────────────────────────────────────────────────
    def build_game_features(
        self,
        home_row: dict,
        away_row: dict,
        game_context: dict = None
    ) -> pd.DataFrame:
        """
        Merges home and away team feature rows into a single game feature row
        for GameModel.predict().

        Args:
            home_row:      Dict of home team's latest feature values
                           (output of build_team_features().tail(1).to_dict())
            away_row:      Dict of away team's latest feature values
            game_context:  Optional dict with extra context:
                           { book_total, book_spread, LINE_MOVEMENT,
                             REVERSE_LINE_MOVEMENT, PINNACLE_IMPLIED_PROB,
                             public_pct_over, circadian_advantage,
                             TIMEZONE_CROSSINGS, travel_miles }

        Returns:
            Single-row DataFrame ready for GameModel.predict()
        """
        ctx = game_context or {}

        def _get(row, key, fallback):
            val = row.get(key, fallback)
            return fallback if pd.isna(val) else val

        features = {
            # Home team stats
            'IS_HOME':              1,
            'REST_DAYS':            _get(home_row, 'REST_DAYS', 2),
            'IS_B2B':               _get(home_row, 'IS_B2B', 0),
            'TEAM_PTS_L10':         _get(home_row, 'PTS_L10', self.LEAGUE_AVG['PTS_PG']),
            'TEAM_FG_PCT_L10':      _get(home_row, 'FG_PCT_L10', self.LEAGUE_AVG['FG_PCT']),
            'TEAM_FG3_PCT_L10':     _get(home_row, 'FG3_PCT_L10', self.LEAGUE_AVG['FG3_PCT']),
            'TEAM_PTS_ALLOWED_L10': _get(home_row, 'PTS_ALLOWED_L10', self.LEAGUE_AVG['PTS_PG']),

            # Away (opponent) team stats
            'OPP_PTS_L10':          _get(away_row, 'PTS_L10', self.LEAGUE_AVG['PTS_PG']),
            'OPP_FG_PCT_L10':       _get(away_row, 'FG_PCT_L10', self.LEAGUE_AVG['FG_PCT']),
            'OPP_PTS_ALLOWED_L10':  _get(away_row, 'PTS_ALLOWED_L10', self.LEAGUE_AVG['PTS_PG']),

            # Derived matchup features
            'EXPECTED_TOTAL': (
                _get(home_row, 'PTS_L10', self.LEAGUE_AVG['PTS_PG']) +
                _get(away_row, 'PTS_L10', self.LEAGUE_AVG['PTS_PG'])
            ),
            'REST_ADVANTAGE': (
                _get(home_row, 'REST_DAYS', 2) - _get(away_row, 'REST_DAYS', 2)
            ),
            'PACE_DIFFERENTIAL': (
                _get(home_row, 'EST_PACE_L10', self.LEAGUE_AVG['PACE']) -
                _get(away_row, 'EST_PACE_L10', self.LEAGUE_AVG['PACE'])
            ),
            'B2B_ADVANTAGE': (
                _get(away_row, 'IS_B2B', 0) - _get(home_row, 'IS_B2B', 0)
            ),

            # Season context (from home team row)
            'DAYS_INTO_SEASON': _get(home_row, 'DAYS_INTO_SEASON', 90),
            'IS_SECOND_HALF':   _get(home_row, 'IS_SECOND_HALF', 0),
            'IS_LATE_SEASON':   _get(home_row, 'IS_LATE_SEASON', 0),

            # External context (from game_context dict)
            'circadian_advantage':   ctx.get('circadian_advantage', 0),
            'TIMEZONE_CROSSINGS':    ctx.get('TIMEZONE_CROSSINGS', 0),
            'TRAVEL_MILES':          ctx.get('travel_miles', self.LEAGUE_AVG['TRAVEL_MILES']),
            'IS_PLAYOFF_RACE':       ctx.get('IS_PLAYOFF_RACE', 0),
            'GAMES_L7':              ctx.get('GAMES_L7', 3),
            'ROAD_TRIP_LENGTH':      _get(away_row, 'ROAD_TRIP_LENGTH', 1),
            'HOME_STAND_LENGTH':     _get(home_row, 'HOME_STAND_LENGTH', 1),
            'LINE_MOVEMENT':         ctx.get('LINE_MOVEMENT', 0),
            'REVERSE_LINE_MOVEMENT': ctx.get('REVERSE_LINE_MOVEMENT', 0),
            'PINNACLE_IMPLIED_PROB': ctx.get('PINNACLE_IMPLIED_PROB', 0.5),
            'public_pct_over':       ctx.get('public_pct_over', 50),
        }

        return pd.DataFrame([features])

    # ── OPPONENT DEFRTG MAP BUILDER ───────────────────────────────────────────
    @staticmethod
    def build_opp_defrtg_map(team_advanced_df: pd.DataFrame) -> dict:
        """
        Builds { TEAM_ABBREVIATION: defensive_rating } dict
        from team_advanced.csv for use in build_player_features().

        Args:
            team_advanced_df: DataFrame loaded from data/team_advanced.csv

        Returns:
            dict mapping team abbreviation to defensive rating float
        """
        if 'TEAM_ABBREVIATION' not in team_advanced_df.columns:
            return {}
        if 'DEF_RATING' not in team_advanced_df.columns:
            return {}

        return dict(zip(
            team_advanced_df['TEAM_ABBREVIATION'],
            team_advanced_df['DEF_RATING']
        ))
    
    # ── QUICK VALIDATION ──────────────────────────────────────────────────────
    @staticmethod
    def validate_player_features(df: pd.DataFrame) -> dict:
        """
        Checks that all PlayerModel feature columns are present and non-null.
        Returns a report dict.
        """
        required = [
            'PTS_L10', 'PTS_L5', 'PTS_TREND',
            'REB_L10', 'REB_L5', 'AST_L10', 'AST_L5',
            'MIN_L10', 'MIN_L5', 'MIN_TREND',
            'FGA_L10', 'FG3A_L10', 'FTA_L10',
            'PRA_L10', 'IS_HOME', 'REST_DAYS', 'IS_B2B',
            'OPP_DEFRTG_L10', 'OPP_PTS_ALLOWED_PG_L10',
        ]
        report = {}
        for col in required:
            if col not in df.columns:
                report[col] = 'MISSING COLUMN'
            else:
                null_pct = df[col].isna().mean()
                report[col] = f'{null_pct:.1%} null' if null_pct > 0 else 'OK'
        return report


# ── STANDALONE USAGE ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os

    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

    player_path = os.path.join(DATA_DIR, 'player_logs.csv')
    team_path   = os.path.join(DATA_DIR, 'teams_raw.csv')
    adv_path    = os.path.join(DATA_DIR, 'team_advanced.csv')

    fe = FeatureEngineer()

    if os.path.exists(player_path):
        player_df = pd.read_csv(player_path, parse_dates=['GAME_DATE'])

        opp_map = {}
        if os.path.exists(adv_path):
            adv_df = pd.read_csv(adv_path)
            opp_map = FeatureEngineer.build_opp_defrtg_map(adv_df)

        player_features = fe.build_player_features(player_df, opp_defrtg_map=opp_map)
        print("Player features built:", player_features.shape)

        report = FeatureEngineer.validate_player_features(player_features)
        print("\nFeature validation:")
        for col, status in report.items():
            icon = '✓' if status == 'OK' else '✗'
            print(f"  {icon} {col}: {status}")

    if os.path.exists(team_path):
        team_df = pd.read_csv(team_path, parse_dates=['GAME_DATE'])
        team_features = fe.build_team_features(team_df)
        print("\nTeam features built:", team_features.shape)
