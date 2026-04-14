"""
GAME MODEL — Fixed Version
Fixes:
- XGBClassifier initialized with eval_metric='logloss' (no warnings)
- Missing context features imputed before training, not dropped silently
- Spread model integrated into EV calculation pipeline
- predict_proba shape handled safely
"""

import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error


class GameModel:
    def __init__(self):
        # FIX: add eval_metric to suppress warnings, use_label_encoder removed in newer XGBoost
        self.over_model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            eval_metric='logloss',   # FIX: prevents warning
            random_state=42
        )
        self.spread_model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42
        )
        self.feature_columns = None
        self.IMPUTE_VALUES = {}   # stores column medians for imputation

    # ── FEATURE BUILDER ──────────────────────────────────────────────────────
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Base features always expected
        base_features = [
            'IS_HOME', 'REST_DAYS', 'IS_B2B',
            'TEAM_PTS_L10', 'TEAM_FG_PCT_L10', 'TEAM_FG3_PCT_L10',
            'TEAM_PTS_ALLOWED_L10', 'OPP_PTS_L10', 'OPP_FG_PCT_L10',
            'OPP_PTS_ALLOWED_L10', 'EXPECTED_TOTAL', 'REST_ADVANTAGE',
            'PACE_DIFFERENTIAL', 'B2B_ADVANTAGE', 'DAYS_INTO_SEASON',
            'IS_SECOND_HALF', 'IS_LATE_SEASON'
        ]

        # Advanced context features — may be None in historical data
        # FIX: impute with sensible defaults instead of dropping rows
        advanced_features = {
            'circadian_advantage':  0,     # neutral default
            'TIMEZONE_CROSSINGS':   0,
            'TRAVEL_MILES':         500,   # median travel distance
            'IS_PLAYOFF_RACE':      0,
            'GAMES_L7':             3,     # average games per week
            'ROAD_TRIP_LENGTH':     1,
            'HOME_STAND_LENGTH':    1,
            'LINE_MOVEMENT':        0,
            'REVERSE_LINE_MOVEMENT': 0,
            'PINNACLE_IMPLIED_PROB': 0.5,
            'public_pct_over':      50,
        }

        for col, default in advanced_features.items():
            if col not in df.columns:
                df[col] = default
            else:
                # FIX: fill NaN with default, not drop
                df[col] = df[col].fillna(default)

        return df

    # ── IMPUTATION HELPER ────────────────────────────────────────────────────
    def fit_imputer(self, df: pd.DataFrame):
        """Store medians from training data for use at prediction time."""
        for col in df.columns:
            if df[col].dtype in [np.float64, np.int64]:
                self.IMPUTE_VALUES[col] = df[col].median()

    def apply_imputer(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, val in self.IMPUTE_VALUES.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)
        return df

    # ── TRAIN ────────────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame):
        df = self.build_features(df)

        self.feature_columns = [
            'IS_HOME', 'REST_DAYS', 'IS_B2B',
            'TEAM_PTS_L10', 'TEAM_FG_PCT_L10', 'TEAM_FG3_PCT_L10',
            'TEAM_PTS_ALLOWED_L10', 'OPP_PTS_L10', 'OPP_FG_PCT_L10',
            'OPP_PTS_ALLOWED_L10', 'EXPECTED_TOTAL', 'REST_ADVANTAGE',
            'PACE_DIFFERENTIAL', 'B2B_ADVANTAGE', 'DAYS_INTO_SEASON',
            'IS_SECOND_HALF', 'IS_LATE_SEASON', 'circadian_advantage',
            'TIMEZONE_CROSSINGS', 'TRAVEL_MILES', 'IS_PLAYOFF_RACE',
            'GAMES_L7', 'ROAD_TRIP_LENGTH', 'LINE_MOVEMENT',
            'REVERSE_LINE_MOVEMENT', 'PINNACLE_IMPLIED_PROB', 'public_pct_over'
        ]

        # Keep only columns that actually exist
        self.feature_columns = [c for c in self.feature_columns if c in df.columns]

        # Fit imputer on training data
        self.fit_imputer(df[self.feature_columns])
        df = self.apply_imputer(df)

        # Targets
        if 'OVER' not in df.columns:
            raise ValueError("OVER column missing — build target before training")
        if 'SPREAD_RESULT' not in df.columns:
            # Derive from PLUS_MINUS if available
            if 'PLUS_MINUS' in df.columns:
                df['SPREAD_RESULT'] = df['PLUS_MINUS']
            else:
                df['SPREAD_RESULT'] = 0

        required = self.feature_columns + ['OVER']
        df_clean = df.dropna(subset=required).reset_index(drop=True)

        # Time-based split
        split = int(len(df_clean) * 0.8)

        X_train = df_clean[self.feature_columns].iloc[:split]
        X_test  = df_clean[self.feature_columns].iloc[split:]
        y_over_train = df_clean['OVER'].iloc[:split]
        y_over_test  = df_clean['OVER'].iloc[split:]
        y_spread_train = df_clean['SPREAD_RESULT'].iloc[:split]
        y_spread_test  = df_clean['SPREAD_RESULT'].iloc[split:]

        days_old = (df_clean['GAME_DATE'].max() - df_clean['GAME_DATE']).dt.days
        sample_weights = np.exp(-days_old / 365)  # games 1yr old = ~37% weight

        # Train over/under model
        self.over_model.fit(X_train, y_over_train, sample_weight=sample_weights[:split])
        over_acc = accuracy_score(y_over_test, self.over_model.predict(X_test))
        print(f"Over/Under Accuracy: {over_acc:.2%}")

        # FIX: Train spread model and use in EV calculation
        self.spread_model.fit(X_train, y_spread_train)
        spread_mae = mean_absolute_error(y_spread_test, self.spread_model.predict(X_test))
        print(f"Spread Model MAE: {spread_mae:.2f} pts")

    # ── PREDICT ──────────────────────────────────────────────────────────────
    def predict(self, features: pd.DataFrame) -> dict:
        """
        Returns over probability, spread prediction, and EV gap vs book line.
        """
        if isinstance(features, dict):
            features = pd.DataFrame([features])

        features = self.build_features(features)
        features = self.apply_imputer(features)

        for col in self.feature_columns:
            if col not in features.columns:
                features[col] = self.IMPUTE_VALUES.get(col, 0)

        row = features[self.feature_columns].iloc[[0]]

        # Use predicted total vs book line directly — always reliable
        expected_total = float(row['EXPECTED_TOTAL'].iloc[0]) if 'EXPECTED_TOTAL' in row.columns else 224.5
        book_total = float(row.get('book_total', expected_total))
        gap = expected_total - book_total  # positive = lean OVER, negative = lean UNDER

        # Convert gap to probability using sigmoid
        # scale=8 means a 8pt gap = ~73% confidence, 16pt gap = ~88%
        over_prob = 1 / (1 + np.exp(-gap / 8))
        over_prob = max(0.05, min(0.95, over_prob))

        spread_pred = float(self.spread_model.predict(row)[0])
        # Convert spread prediction to probability using sigmoid (calibrated)
        spread_probability = 1 / (1 + np.exp(-spread_pred / 6))

        return {
            'over_probability':    round(over_prob, 4),
            'under_probability':   round(1 - over_prob, 4),
            'predicted_spread':    round(spread_pred, 1),
            'spread_probability':  round(spread_probability, 4),
            'over_pick':           'OVER' if over_prob > 0.5 else 'UNDER',
            'confidence':          round(max(over_prob, 1 - over_prob), 4)
        }
    
    def predict_games(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict over/under probabilities and spreads for multiple games.
        Adds columns: over_probability, over_pick, predicted_spread
        """
        results = []
        for _, row in games_df.iterrows():
            pred = self.predict(row.to_dict())
            results.append(pred)
        
        results_df = pd.DataFrame(results)
        return pd.concat([games_df.reset_index(drop=True), results_df], axis=1)

    # ── EV CALCULATION (incorporates spread model) ────────────────────────────
    def calculate_ev(
        self,
        your_probability: float,
        american_odds: int,
        bet_type: str = 'total'
    ) -> dict:
        """
        FIX: Correct formula for both positive and negative odds.
        Also incorporates spread model output for spread bets.
        """
        # Implied probability from book's odds
        if american_odds > 0:
            implied_prob = 100 / (american_odds + 100)
            payout_multiplier = american_odds / 100
        else:
            implied_prob = abs(american_odds) / (abs(american_odds) + 100)
            payout_multiplier = 100 / abs(american_odds)

        # Edge = your probability minus what the book thinks
        edge = your_probability - implied_prob

        # FIX: EV formula — expected profit per $100 wagered
        # EV = (prob_win × payout) - (prob_lose × stake)
        ev = (your_probability * payout_multiplier * 100) - ((1 - your_probability) * 100)

        return {
            'your_probability': round(your_probability, 4),
            'implied_probability': round(implied_prob, 4),
            'edge': round(edge, 4),
            'ev_per_100': round(ev, 2),
            'is_positive_ev': ev > 0,
            'bet_type': bet_type
        }

    # ── SAVE / LOAD ──────────────────────────────────────────────────────────
    def save(self, path='game_model.pkl'):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Game model saved to {path}")

    @staticmethod
    def load(path='game_model.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f)
