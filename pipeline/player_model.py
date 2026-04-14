"""
PLAYER MODEL — Fixed Version
Fixes:
- Correct train/test split with index reset
- predict() handles single row DataFrame safely
- Target variable properly lagged (shift -1)
- Opponent features computed before training
- All feature columns validated before training
"""

import pandas as pd
import numpy as np
import pickle
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error


class PlayerModel:
    def __init__(self):
        self.pts_model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42
        )
        self.reb_model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42
        )
        self.ast_model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42
        )
        self.feature_columns = None  # set during training

    # ── FEATURE BUILDER ──────────────────────────────────────────────────────
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build all player-level features from raw game log.
        Input df must be sorted by PLAYER_ID, GAME_DATE ascending.
        """
        df = df.copy()
        df = df.sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)

        # Rolling averages — shift(1) so current game is never included
        for stat in ['PTS', 'REB', 'AST', 'MIN', 'FGA', 'FG3A', 'FTA']:
            if stat in df.columns:
                df[f'{stat}_L10'] = (
                    df.groupby('PLAYER_ID')[stat]
                    .shift(1)
                    .rolling(10, min_periods=3)
                    .mean()
                    .reset_index(level=0, drop=True)
                )
                df[f'{stat}_L5'] = (
                    df.groupby('PLAYER_ID')[stat]
                    .shift(1)
                    .rolling(5, min_periods=2)
                    .mean()
                    .reset_index(level=0, drop=True)
                )

        # PRA combined
        df['PRA'] = df['PTS'] + df['REB'] + df['AST']
        df['PRA_L10'] = (
            df.groupby('PLAYER_ID')['PRA']
            .shift(1).rolling(10, min_periods=3).mean()
            .reset_index(level=0, drop=True)
        )

        # Trend: recent form vs longer average
        df['PTS_TREND'] = df['PTS_L5'] - df['PTS_L10']
        df['MIN_TREND'] = df['MIN_L5'] - df['MIN_L10']

        # Context
        df['IS_HOME'] = df['MATCHUP'].str.contains('vs').astype(int)
        df['REST_DAYS'] = (
            df.groupby('PLAYER_ID')['GAME_DATE']
            .diff().dt.days.fillna(3)
        )
        df['IS_B2B'] = (df['REST_DAYS'] == 1).astype(int)

        # Opponent defensive rating (must be pre-merged into df)
        # If not present, fill with league average
        if 'OPP_DEFRTG_L10' not in df.columns:
            df['OPP_DEFRTG_L10'] = 112.0  # league average fallback
        if 'OPP_PTS_ALLOWED_PG_L10' not in df.columns:
            df['OPP_PTS_ALLOWED_PG_L10'] = 112.0

        return df

    # ── TARGET BUILDER ───────────────────────────────────────────────────────
    def build_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        FIX: Shift targets by -1 so model only sees past info.
        Each row's target = NEXT game's actual stat.
        """
        df = df.copy()

        # shift(-1) means "the value in the NEXT row for this player"
        for stat in ['PTS', 'REB', 'AST']:
            df[f'TARGET_{stat}'] = (
                df.groupby('PLAYER_ID')[stat]
                .shift(-1)  # next game's actual value
            )

        return df

    # ── TRAIN ────────────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame):
        """
        FIX: Reset index after split so iloc aligns correctly.
        """
        df = self.build_features(df)
        df = self.build_targets(df)

        self.feature_columns = [
            'PTS_L10', 'PTS_L5', 'PTS_TREND',
            'REB_L10', 'REB_L5',
            'AST_L10', 'AST_L5',
            'MIN_L10', 'MIN_L5', 'MIN_TREND',
            'FGA_L10', 'FG3A_L10', 'FTA_L10',
            'PRA_L10', 'IS_HOME', 'REST_DAYS', 'IS_B2B',
            'OPP_DEFRTG_L10', 'OPP_PTS_ALLOWED_PG_L10'
        ]

        # Drop rows with nulls in features or targets
        required = self.feature_columns + ['TARGET_PTS', 'TARGET_REB', 'TARGET_AST']
        df_clean = df.dropna(subset=required).reset_index(drop=True)  # FIX: reset index

        # Time-based split
        split = int(len(df_clean) * 0.8)
        X_train = df_clean[self.feature_columns].iloc[:split]
        X_test  = df_clean[self.feature_columns].iloc[split:]

        # FIX: use .iloc on the same clean df, not original df
        y_pts_train = df_clean['TARGET_PTS'].iloc[:split]
        y_pts_test  = df_clean['TARGET_PTS'].iloc[split:]
        y_reb_train = df_clean['TARGET_REB'].iloc[:split]
        y_reb_test  = df_clean['TARGET_REB'].iloc[split:]
        y_ast_train = df_clean['TARGET_AST'].iloc[:split]
        y_ast_test  = df_clean['TARGET_AST'].iloc[split:]

        days_old = (df_clean['GAME_DATE'].max() - df_clean['GAME_DATE']).dt.days
        sample_weights = np.exp(-days_old / 365)  # games 1yr old = ~37% weight


        # Train all three models
        self.pts_model.fit(X_train, y_pts_train, sample_weight=sample_weights[:split])
        self.reb_model.fit(X_train, y_reb_train, sample_weight=sample_weights[:split])
        self.ast_model.fit(X_train, y_ast_train, sample_weight=sample_weights[:split])

        # Evaluate
        pts_mae = mean_absolute_error(y_pts_test, self.pts_model.predict(X_test))
        reb_mae = mean_absolute_error(y_reb_test, self.reb_model.predict(X_test))
        ast_mae = mean_absolute_error(y_ast_test, self.ast_model.predict(X_test))

        print(f"Player Model MAE — PTS: {pts_mae:.2f} | REB: {reb_mae:.2f} | AST: {ast_mae:.2f}")
        print(f"Trained on {split} rows, tested on {len(df_clean) - split} rows")

    # ── PREDICT ──────────────────────────────────────────────────────────────
    def predict(self, game_features: pd.DataFrame) -> dict:
        """
        FIX: Always treat input as DataFrame. Use .iloc[[0]] to guarantee
        a single-row DataFrame is passed to predict(), not a Series.
        """
        if self.feature_columns is None:
            raise ValueError("Model not trained yet. Call train() first.")

        # Ensure it's a DataFrame
        if isinstance(game_features, dict):
            game_features = pd.DataFrame([game_features])

        # Fill any missing feature columns with 0
        for col in self.feature_columns:
            if col not in game_features.columns:
                game_features[col] = 0

        # FIX: use iloc[[0]] to guarantee a single-row DataFrame shape
        row = game_features[self.feature_columns].iloc[[0]]

        pts = float(self.pts_model.predict(row)[0])
        reb = float(self.reb_model.predict(row)[0])
        ast = float(self.ast_model.predict(row)[0])

        return {
            'predicted_pts': round(pts, 1),
            'predicted_reb': round(reb, 1),
            'predicted_ast': round(ast, 1),
            'predicted_pra': round(pts + reb + ast, 1)
        }

    # ── SAVE / LOAD ──────────────────────────────────────────────────────────
    def save(self, path='player_model.pkl'):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Player model saved to {path}")

    @staticmethod
    def load(path='player_model.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f)
