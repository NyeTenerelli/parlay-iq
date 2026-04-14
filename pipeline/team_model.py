"""
TEAM MODEL — Fixed Version
Fixes:
- pace_model is now trained properly
- minutes_weight is actually applied in aggregation
- player_predictions list is converted to DataFrame and summed per team
- predict() accepts correctly formatted team feature row
"""

import pandas as pd
import numpy as np
import pickle
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
EXPECTED_ROSTER_SIZE = 10



class TeamModel:
    def __init__(self):
        self.score_model = XGBRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=4, subsample=0.8, random_state=42
        )
        # FIX: pace_model now initialized AND will be trained
        self.pace_model = XGBRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, subsample=0.8, random_state=42
        )
        self.feature_columns = None

    # ── AGGREGATE PLAYER PREDICTIONS INTO TEAM ROW ───────────────────────────
    def aggregate_player_predictions(self, player_predictions: list) -> dict:
        """
        FIX 1: Convert list of dicts to DataFrame first.
        FIX 2: Apply minutes_weight when summing stats.

        player_predictions: list of dicts, each containing:
            { player_id, predicted_pts, predicted_reb, predicted_ast,
              predicted_min, minutes_weight }
        """
        if not player_predictions:
            return {
                'team_pred_pts': 0,
                'team_pred_reb': 0,
                'team_pred_ast': 0,
                'team_pred_pra': 0
            }
        

        # FIX: convert to DataFrame
        pred_df = pd.DataFrame(player_predictions)

        # FIX: apply minutes_weight if it exists, otherwise weight equally
        if 'minutes_weight' in pred_df.columns:
            # Normalize weights so they sum to 1
            pred_df['minutes_weight'] = (
                pred_df['minutes_weight'] /
                pred_df['minutes_weight'].sum()
            )
            # Weighted sum = each player's prediction × their share of minutes
            team_pts = (pred_df['predicted_pts'] * pred_df['minutes_weight']).sum() * len(pred_df)
            team_reb = (pred_df['predicted_reb'] * pred_df['minutes_weight']).sum() * len(pred_df)
            team_ast = (pred_df['predicted_ast'] * pred_df['minutes_weight']).sum() * len(pred_df)
            scale_factor = EXPECTED_ROSTER_SIZE / len(pred_df)
            team_pts = team_pts * scale_factor
        else:
            # Simple sum if no minutes weights available
            team_pts = pred_df['predicted_pts'].sum()
            team_reb = pred_df['predicted_reb'].sum()
            team_ast = pred_df['predicted_ast'].sum()
            scale_factor = EXPECTED_ROSTER_SIZE / len(pred_df)
            team_pts = team_pts * scale_factor

        return {
            
            'team_pred_pts': round(team_pts, 1),
            'team_pred_reb': round(team_reb, 1),
            'team_pred_ast': round(team_ast, 1),
            'team_pred_pra': round(team_pts + team_reb + team_ast, 1),
            'num_players':   len(pred_df)
        }

    # ── FEATURE BUILDER ──────────────────────────────────────────────────────
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values(['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)

        for stat in ['PTS', 'FG_PCT', 'FG3_PCT', 'FG3A', 'FTA',
                     'AST', 'TOV', 'OREB', 'DREB', 'PF', 'PLUS_MINUS']:
            if stat in df.columns:
                df[f'{stat}_L10'] = (
                    df.groupby('TEAM_ID')[stat]
                    .shift(1).rolling(10, min_periods=3).mean()
                    .reset_index(level=0, drop=True)
                )
                df[f'{stat}_L5'] = (
                    df.groupby('TEAM_ID')[stat]
                    .shift(1).rolling(5, min_periods=2).mean()
                    .reset_index(level=0, drop=True)
                )

        # Derived pace approximation
        if 'FGA_L10' in df.columns and 'FTA_L10' in df.columns:
            df['EST_PACE_L10'] = df['FGA_L10'] + 0.44 * df['FTA_L10']

        df['IS_HOME'] = df['MATCHUP'].str.contains('vs').astype(int)
        df['REST_DAYS'] = (
            df.groupby('TEAM_ID')['GAME_DATE']
            .diff().dt.days.fillna(3)
        )
        df['IS_B2B'] = (df['REST_DAYS'] == 1).astype(int)

        return df

    # ── TRAIN ────────────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame):
        df = self.build_features(df)

        self.feature_columns = [
            'PTS_L10', 'PTS_L5', 'FG_PCT_L10', 'FG3_PCT_L10',
            'FG3A_L10', 'FTA_L10', 'AST_L10', 'TOV_L10',
            'OREB_L10', 'DREB_L10', 'PF_L10', 'PLUS_MINUS_L10',
            'EST_PACE_L10', 'IS_HOME', 'REST_DAYS', 'IS_B2B'
        ]

        # Validate columns exist
        self.feature_columns = [c for c in self.feature_columns if c in df.columns]

        # Target for score model
        df['TARGET_PTS'] = df.groupby('TEAM_ID')['PTS'].shift(-1)

        # Target for pace model — next game's estimated pace
        if 'EST_PACE_L10' in df.columns:
            df['TARGET_PACE'] = df.groupby('TEAM_ID')['EST_PACE_L10'].shift(-1)

        required = self.feature_columns + ['TARGET_PTS']
        df_clean = df.dropna(subset=required).reset_index(drop=True)

        split = int(len(df_clean) * 0.8)

        X_train = df_clean[self.feature_columns].iloc[:split]
        X_test  = df_clean[self.feature_columns].iloc[split:]
        y_pts_train = df_clean['TARGET_PTS'].iloc[:split]
        y_pts_test  = df_clean['TARGET_PTS'].iloc[split:]

        days_old = (df_clean['GAME_DATE'].max() - df_clean['GAME_DATE']).dt.days
        sample_weights = np.exp(-days_old / 365)  # games 1yr old = ~37% weight


        # Train score model
        self.score_model.fit(X_train, y_pts_train, sample_weight=sample_weights[:split])
        pts_mae = mean_absolute_error(y_pts_test, self.score_model.predict(X_test))
        print(f"Team Score Model MAE: {pts_mae:.2f} pts")

        # FIX: Train pace model (was instantiated but never fit before)
        if 'TARGET_PACE' in df_clean.columns:
            df_pace = df_clean.dropna(subset=['TARGET_PACE']).reset_index(drop=True)
            split_p = int(len(df_pace) * 0.8)
            X_pace_train = df_pace[self.feature_columns].iloc[:split_p]
            y_pace_train = df_pace['TARGET_PACE'].iloc[:split_p]
            X_pace_test  = df_pace[self.feature_columns].iloc[split_p:]
            y_pace_test  = df_pace['TARGET_PACE'].iloc[split_p:]

            self.pace_model.fit(X_pace_train, y_pace_train, sample_weight=sample_weights[:split_p])
            pace_mae = mean_absolute_error(y_pace_test, self.pace_model.predict(X_pace_test))
            print(f"Team Pace Model MAE: {pace_mae:.2f}")
        else:
            print("Warning: TARGET_PACE not found, pace model not trained")

    # ── PREDICT ──────────────────────────────────────────────────────────────
    def predict(self, team_features: pd.DataFrame) -> dict:
        """
        Accepts a single-row DataFrame of team features.
        Returns predicted score and pace.
        """
        if isinstance(team_features, dict):
            team_features = pd.DataFrame([team_features])

        for col in self.feature_columns:
            if col not in team_features.columns:
                team_features[col] = 0

        row = team_features[self.feature_columns].iloc[[0]]

        predicted_score = float(self.score_model.predict(row)[0])
        predicted_pace = float(self.pace_model.predict(row)[0]) if self.feature_columns else 100.0

        return {
            'predicted_score': round(predicted_score, 1),
            'predicted_pace':  round(predicted_pace, 1)
        }

    # ── WRAPPER: players → team ───────────────────────────────────────────────
    def predict_from_players(
        self,
        player_predictions: list,
        team_context: dict
    ) -> dict:
        """
        FIX: Wrapper that aggregates player predictions into a team
        feature row, then calls predict().

        player_predictions: list of dicts from PlayerModel.predict()
        team_context: dict with context features (IS_HOME, REST_DAYS, etc.)
        """
        aggregated = self.aggregate_player_predictions(player_predictions)

        # Build a combined feature dict
        team_row = {**team_context, **aggregated}

        # Map aggregated fields to model feature names
        if 'team_pred_pts' in team_row and 'PTS_L10' not in team_row:
            team_row['PTS_L10'] = team_row['team_pred_pts']

        return self.predict(pd.DataFrame([team_row]))

    # ── SAVE / LOAD ──────────────────────────────────────────────────────────
    def save(self, path='team_model.pkl'):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Team model saved to {path}")

    @staticmethod
    def load(path='team_model.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f)
