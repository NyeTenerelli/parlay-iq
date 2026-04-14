"""
RUN PIPELINE
Single entry point to run the full ParlayIQ system.

Usage:
    # Single season (collect + predict)
    python run_pipeline.py

    # Multiple seasons for better model training
    python run_pipeline.py --seasons 2022-23 2023-24 2024-25

    # Skip data collection (use existing CSVs)
    python run_pipeline.py --no-collect

    # Force re-pull all data from NBA API
    python run_pipeline.py --force-refresh

    # Re-train models on 3 years of data
    python run_pipeline.py --seasons 2022-23 2023-24 2024-25 --train

    # Use a specific bankroll
    python run_pipeline.py --bankroll 2500
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime


# ── PATH SETUP ────────────────────────────────────────────────────────────────
# Allows running from project root regardless of working directory
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))

from pipeline.data_collector     import DataCollector
from pipeline.feature_engineering import FeatureEngineer
from pipeline.parlayiq_pipeline            import ParlayIQPipeline

DATA_DIR   = os.path.join(ROOT, 'data')
MODELS_DIR = os.path.join(ROOT, 'models')


# ── ARG PARSING ───────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description='ParlayIQ — Run daily prediction pipeline'
    )
    parser.add_argument(
        '--no-collect',
        action='store_true',
        help='Skip data collection and use existing CSVs in data/'
    )
    parser.add_argument(
        '--force-refresh',
        action='store_true',
        help='Force re-pull all data from NBA API (ignores cached CSVs)'
    )
    parser.add_argument(
        '--bankroll',
        type=float,
        default=1000.0,
        help='Your betting bankroll in dollars (default: 1000)'
    )
    parser.add_argument(
        '--seasons',
        type=str,
        nargs='+',
        default=['2024-25'],
        help=(
            'One or more NBA season strings to collect & train on. '
            'Examples: --seasons 2024-25  '
            'or  --seasons 2022-23 2023-24 2024-25'
        )
    )
    parser.add_argument(
        '--train',
        action='store_true',
        help='Re-train all models from collected data before predicting'
    )
    return parser.parse_args()


# ── DATA CHECK ────────────────────────────────────────────────────────────────
def check_data_ready() -> bool:
    required = ['player_logs.csv', 'teams_raw.csv']
    for f in required:
        if not os.path.exists(os.path.join(DATA_DIR, f)):
            return False
    return True


def check_models_ready() -> bool:
    required = ['player_model.pkl', 'team_model.pkl', 'game_model.pkl']
    for f in required:
        if not os.path.exists(os.path.join(MODELS_DIR, f)):
            return False
    return True


# ── TRAIN MODELS ──────────────────────────────────────────────────────────────
def train_all_models(pipeline: ParlayIQPipeline, seasons: list):
    """Trains all three models from local CSV data and saves .pkl files."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"\n── Training models ({', '.join(seasons)}) ─────────────────────")

    fe = FeatureEngineer()

    player_path = os.path.join(DATA_DIR, 'player_logs.csv')
    team_path   = os.path.join(DATA_DIR, 'teams_raw.csv')
    adv_path    = os.path.join(DATA_DIR, 'team_advanced.csv')

    print("\n── Training models ───────────────────────────────")

    # Load data
    player_df = pd.read_csv(player_path, parse_dates=['GAME_DATE'])
    team_df   = pd.read_csv(team_path,   parse_dates=['GAME_DATE'])

    # Build opponent def rtg map
    opp_map = {}
    if os.path.exists(adv_path):
        adv_df  = pd.read_csv(adv_path)
        opp_map = FeatureEngineer.build_opp_defrtg_map(adv_df)

    # Build features
    print("  Building player features...")
    player_feat_df = fe.build_player_features(player_df, opp_defrtg_map=opp_map)

    print("  Building team features...")
    team_feat_df = fe.build_team_features(team_df)

    # Train player model
    print("  Training PlayerModel...")
    pipeline.player_model.train(player_feat_df)
    pipeline.player_model.save(os.path.join(MODELS_DIR, 'player_model.pkl'))

    # Train team model
    print("  Training TeamModel...")
    pipeline.team_model.train(team_feat_df)
    pipeline.team_model.save(os.path.join(MODELS_DIR, 'team_model.pkl'))

    # Train game model — needs games_raw with OVER + SPREAD_RESULT targets
    games_path = os.path.join(DATA_DIR, 'games_raw.csv')
    if os.path.exists(games_path):
        print("  Training GameModel...")
        games_df = pd.read_csv(games_path, parse_dates=['GAME_DATE'])

        # Build OVER target: 1 if total > book line
        # Using home + away PTS as the total
        if 'PTS_HOME' in games_df.columns and 'PTS_AWAY' in games_df.columns:
            games_df['ACTUAL_TOTAL']   = games_df['PTS_HOME'] + games_df['PTS_AWAY']
            games_df['EXPECTED_TOTAL'] = games_df['ACTUAL_TOTAL'].rolling(10, min_periods=3).mean().shift(1)
            if 'TOTAL_LINE' in games_df.columns:
                games_df['OVER'] = (games_df['ACTUAL_TOTAL'] > games_df['TOTAL_LINE']).astype(int)
            else:
                games_df['OVER'] = (games_df['ACTUAL_TOTAL'] > games_df['EXPECTED_TOTAL']).astype(int)
            games_df['SPREAD_RESULT'] = games_df.get('PLUS_MINUS_HOME', games_df['PTS_HOME'] - games_df['PTS_AWAY'])

            game_feat_df = pipeline.game_model.build_features(games_df)
            pipeline.game_model.train(game_feat_df)
            pipeline.game_model.save(os.path.join(MODELS_DIR, 'game_model.pkl'))
        else:
            print("  ⚠ games_raw.csv missing PTS_HOME/PTS_AWAY — skipping GameModel training")
    else:
        print("  ⚠ games_raw.csv not found — skipping GameModel training")

    print("── All models trained ✓ ─────────────────────────\n")


# ── PRINT RESULTS ─────────────────────────────────────────────────────────────
def print_predictions(predictions_df: pd.DataFrame):
    if predictions_df is None or len(predictions_df) == 0:
        print("  No predictions generated.")
        return

    print(f"\n{'═'*60}")
    print(f"  TODAY'S GAME PREDICTIONS  —  {datetime.today().strftime('%a %b %d, %Y')}")
    print(f"{'═'*60}")

    cols = ['matchup', 'predicted_total', 'book_total', 'over_pick',
            'total_ev', 'confidence']
    available = [c for c in cols if c in predictions_df.columns]
    print(predictions_df[available].to_string(index=False))


def print_parlays(parlays: list, max_show: int = 5):
    if not parlays:
        print("\n  No positive EV parlays found today.")
        return

    print(f"\n{'═'*60}")
    print(f"  TOP PARLAYS  ({len(parlays)} found)")
    print(f"{'═'*60}")

    for i, p in enumerate(parlays[:max_show], 1):
        ev    = p.get('ev_per_100', 0)
        odds  = p.get('combined_odds', 'N/A')
        bet   = p.get('recommended_bet', 0)
        tier  = p.get('tier', '')
        legs  = p.get('legs', [])
        prob  = p.get('combined_probability', 0)

        print(f"\n  #{i}  {tier}")
        print(f"  Odds: {odds}  |  EV: +${ev:.2f}/100  |  Bet: ${bet:.2f}")
        print(f"  Win prob: {prob:.1%}")
        for leg in legs:
            print(f"    → {leg}")

    print(f"\n{'─'*60}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print(f"\n{'█'*50}")
    print(f"  PARLAY IQ  //  {datetime.today().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Season(s): {' · '.join(args.seasons)}  |  Bankroll: ${args.bankroll:,.0f}")
    print(f"{'█'*50}\n")

    # ── STEP 1: Collect data ──────────────────────────────────────────────────
    collector = DataCollector(data_dir=DATA_DIR)

    if not args.no_collect:
        print("STEP 1 — Data Collection")
        print("─────────────────────────")
        if len(args.seasons) == 1:
            collector.collect_all(season=args.seasons[0], force_refresh=args.force_refresh)
        else:
            print(f"  Multi-season mode: {', '.join(args.seasons)}")
            collector.collect_multiple_seasons(seasons=args.seasons, force_refresh=args.force_refresh)
    else:
        print("STEP 1 — Skipping data collection (--no-collect)")
        if not check_data_ready():
            print("\n  ✗ ERROR: Required CSVs missing in data/")
            print("    Run without --no-collect first to pull data.\n")
            sys.exit(1)

    # ── STEP 2: Initialize pipeline ───────────────────────────────────────────
    print("\nSTEP 2 — Loading Pipeline")
    print("─────────────────────────")
    pipeline = ParlayIQPipeline()

    if args.train or not check_models_ready():
        if not args.train:
            print("  Models not found — training from scratch...")
        train_all_models(pipeline, args.seasons)
    else:
        print("  Loading saved models from models/")
        try:
            pipeline.player_model = pipeline.player_model.load(os.path.join(MODELS_DIR, 'player_model.pkl'))
            pipeline.team_model   = pipeline.team_model.load(os.path.join(MODELS_DIR, 'team_model.pkl'))
            pipeline.game_model   = pipeline.game_model.load(os.path.join(MODELS_DIR, 'game_model.pkl'))
            print("  ✓ All models loaded")
        except Exception as e:
            print(f"  ✗ Model load failed: {e}")
            print("  Re-training from data...")
            train_all_models(pipeline, args.season)

    # ── STEP 3: Today's games ─────────────────────────────────────────────────
    print("\nSTEP 3 — Fetching Today's Games")
    print("─────────────────────────────────")
    todays_games = collector.get_todays_games()

    if not todays_games:
        print("  No games found today. Exiting.\n")
        sys.exit(0)

    # ── STEP 4: Build rosters ─────────────────────────────────────────────────
    print("\nSTEP 4 — Building Rosters")
    print("──────────────────────────")
    rosters = collector.build_rosters_from_logs()

    # ── STEP 5: Load data frames ──────────────────────────────────────────────
    team_stats_df  = pd.read_csv(os.path.join(DATA_DIR, 'teams_raw.csv'),  parse_dates=['GAME_DATE'])
    player_logs_df = pd.read_csv(os.path.join(DATA_DIR, 'player_logs.csv'), parse_dates=['GAME_DATE'])

    # ── STEP 6: Run predictions ───────────────────────────────────────────────
    print("\nSTEP 5 — Running Predictions")
    print("─────────────────────────────")
    try:
        predictions_df, parlays = pipeline.run_daily_predictions(
            todays_games=todays_games,
            team_stats_df=team_stats_df,
            player_logs_df=player_logs_df,
            rosters=rosters,
            bankroll=args.bankroll,
        )
    
    except Exception as e:
        print(f"\n  ✗ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── STEP 7: Print results ─────────────────────────────────────────────────
    print_predictions(predictions_df)
    print_parlays(parlays)

    # ── STEP 8: Save output ───────────────────────────────────────────────────
    out_dir = os.path.join(ROOT, 'output')
    os.makedirs(out_dir, exist_ok=True)
    date_str = datetime.today().strftime('%Y%m%d')

    if predictions_df is not None and len(predictions_df) > 0:
        pred_path = os.path.join(out_dir, f'predictions_{date_str}.csv')

        teams_path = os.path.join(DATA_DIR, 'teams_raw.csv')
        if os.path.exists(teams_path):
            teams_df = pd.read_csv(teams_path)
            team_map = (
                teams_df[['TEAM_ID', 'TEAM_ABBREVIATION']]
                .drop_duplicates()
                .set_index('TEAM_ID')['TEAM_ABBREVIATION']
                .to_dict()
            )
            predictions_df['home_team'] = predictions_df['home_team_id'].map(team_map)
            predictions_df['away_team'] = predictions_df['away_team_id'].map(team_map)
            predictions_df['matchup'] = predictions_df['away_team'] + ' @ ' + predictions_df['home_team']

        # Drop columns with nested lists before saving
        save_cols = [c for c in predictions_df.columns
                     if not isinstance(predictions_df[c].iloc[0], list)]
        predictions_df[save_cols].to_csv(pred_path, index=False)
        print(f"\n  ✓ Predictions saved → {pred_path}")

    # Save parlays as JSON so the dashboard can load them without re-running the pipeline
    if parlays:
        import json
        parlays_path = os.path.join(out_dir, f'parlays_{date_str}.json')
        with open(parlays_path, 'w') as f:
            json.dump(parlays, f, indent=2, default=str)
        print(f"  ✓ Parlays saved    → {parlays_path}")

    print(f"\n{'█'*50}\n")


if __name__ == '__main__':
    main()
