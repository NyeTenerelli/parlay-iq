"""
DATA COLLECTOR
Pulls player game logs, team stats, and box scores from nba_api.
Saves to data/ folder as CSVs.

Usage:
    from pipeline.data_collector import DataCollector
    dc = DataCollector()
    dc.collect_all(season='2024-25')
"""

import os
import time
import pandas as pd
from datetime import datetime, timedelta

# nba_api endpoints
from nba_api.stats.endpoints import (
    leaguegamelog,
    leaguedashteamstats,
    leaguedashplayerstats,   # used for injury status / future extensions
)
from nba_api.stats.static import players as nba_players

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


class DataCollector:
    """
    Pulls and saves all data needed by the ParlayIQ pipeline.

    Output files (all in data/):
        player_logs.csv   — one row per player per game
        teams_raw.csv     — one row per team per game
        games_raw.csv     — one row per game (both teams merged)
        rosters.csv       — player_id → team_id mapping
    """

    # Polite delay between API calls (nba_api rate-limits aggressively)
    REQUEST_DELAY = 0.7  # seconds

    def __init__(self, data_dir: str = None):
        self.data_dir = data_dir or DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True)
        print(f"DataCollector initialized. Data dir: {self.data_dir}")

    # ── PUBLIC: COLLECT EVERYTHING ────────────────────────────────────────────
    def collect_all(self, season: str = '2024-25', force_refresh: bool = False):
        """
        Master method — runs all collection steps in order for a single season.
        Set force_refresh=True to re-pull even if files already exist.
        """
        print(f"\n{'='*50}")
        print(f"  ParlayIQ Data Collection — {season}")
        print(f"{'='*50}\n")

        self.collect_team_game_logs(season=season, force_refresh=force_refresh)
        self.collect_player_game_logs(season=season, force_refresh=force_refresh)
        self.collect_rosters(force_refresh=force_refresh)
        self.collect_team_advanced_stats(season=season, force_refresh=force_refresh)

        print("\n✓ All data collected successfully.")
        self._print_summary()


    # ── PUBLIC: COLLECT MULTIPLE SEASONS ─────────────────────────────────────
    def collect_multiple_seasons(self, seasons: list, force_refresh: bool = False):
        """
        Pulls data for multiple seasons and merges into single CSVs.
        Use this to build a larger training dataset for better model accuracy.

        Args:
            seasons:       List of season strings, e.g. ['2022-23', '2023-24', '2024-25']
                           Seasons are pulled oldest → newest.
            force_refresh: Re-pull from API even if per-season cache files exist.

        Output files (same as collect_all, but multi-season data merged):
            data/player_logs.csv
            data/teams_raw.csv
            data/games_raw.csv
            data/rosters.csv
            data/team_advanced.csv   ← most recent season only (current ratings)

        Per-season raw files are cached in data/seasons/<season>/ so you can
        re-run without re-hitting the API for seasons already downloaded.
        """
        if not seasons:
            print("  No seasons provided.")
            return

        seasons = sorted(seasons)  # oldest first for chronological concat
        print(f"\n{'='*50}")
        print(f"  ParlayIQ Multi-Season Collection")
        print(f"  Seasons: {', '.join(seasons)}")
        print(f"{'='*50}\n")

        season_frames = {
            'player_logs': [],
            'teams_raw':   [],
            'games_raw':   [],
        }

        for season in seasons:
            print(f"\n── Season: {season} {'─'*30}")
            season_dir = os.path.join(self.data_dir, 'seasons', season.replace('-', '_'))
            os.makedirs(season_dir, exist_ok=True)

            # Use a temporary DataCollector pointed at the season subfolder
            season_dc = DataCollector(data_dir=season_dir)

            season_dc.collect_team_game_logs(season=season,   force_refresh=force_refresh)
            season_dc.collect_player_game_logs(season=season, force_refresh=force_refresh)

            # Load and tag each file with the season
            for key, fname in [('player_logs', 'player_logs.csv'),
                                ('teams_raw',   'teams_raw.csv'),
                                ('games_raw',   'games_raw.csv')]:
                path = os.path.join(season_dir, fname)
                if os.path.exists(path):
                    df = pd.read_csv(path)
                    df['SEASON'] = season
                    season_frames[key].append(df)
                    print(f"    ✓ {fname}: {len(df)} rows")
                else:
                    print(f"    ✗ {fname}: not found (collection may have failed)")

        # ── Merge and save ────────────────────────────────────────────────────
        print(f"\n── Merging {len(seasons)} seasons ──────────────────────────")

        for key, fname in [('player_logs', 'player_logs.csv'),
                            ('teams_raw',   'teams_raw.csv'),
                            ('games_raw',   'games_raw.csv')]:
            frames = season_frames[key]
            if not frames:
                print(f"  ✗ No data for {fname}")
                continue

            merged = pd.concat(frames, ignore_index=True)

            # Sort chronologically
            if 'GAME_DATE' in merged.columns:
                merged['GAME_DATE'] = pd.to_datetime(merged['GAME_DATE'])
                merged = merged.sort_values('GAME_DATE').reset_index(drop=True)

            out_path = os.path.join(self.data_dir, fname)
            merged.to_csv(out_path, index=False)
            print(f"  ✓ {fname}: {len(merged)} total rows across {len(frames)} seasons")

        # Rosters + advanced stats from the most recent season only
        latest_season = seasons[-1]
        self.collect_rosters(force_refresh=force_refresh)
        self.collect_team_advanced_stats(season=latest_season, force_refresh=force_refresh)

        print(f"\n✓ Multi-season collection complete.")
        print(f"  Training data spans: {seasons[0]} → {seasons[-1]}")
        self._print_summary()

    # ── TEAM GAME LOGS ─────────────────────────────────────────────────────────
    def collect_team_game_logs(self, season: str = '2024-25', force_refresh: bool = False):
        """
        Pulls every team's game-by-game log for the season.
        Saves to: data/teams_raw.csv and data/games_raw.csv
        """
        out_path = os.path.join(self.data_dir, 'teams_raw.csv')
        if os.path.exists(out_path) and not force_refresh:
            print(f"  [SKIP] teams_raw.csv already exists (use force_refresh=True to re-pull)")
            return

        print(f"  Pulling team game logs for {season}...")

        frames = []
        for season_type in ['Regular Season', 'Playoffs']:
            try:
                time.sleep(self.REQUEST_DELAY)
                logs = leaguegamelog.LeagueGameLog(
                    season=season,
                    season_type_all_star=season_type,
                    player_or_team_abbreviation='T',
                    direction='ASC',
                )
                df = logs.get_data_frames()[0]
                df['SEASON_TYPE'] = season_type
                frames.append(df)
                print(f"    → {season_type}: {len(df)} rows")
            except Exception as e:
                print(f"    ✗ {season_type} failed: {e}")

        if not frames:
            print("  ✗ No team game log data returned.")
            return

        teams_df = pd.concat(frames, ignore_index=True)
        teams_df['GAME_DATE'] = pd.to_datetime(teams_df['GAME_DATE'])
        teams_df = teams_df.sort_values(['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
        teams_df.to_csv(out_path, index=False)
        print(f"  ✓ teams_raw.csv saved ({len(teams_df)} rows)")

        # Build games_raw.csv by pairing home + away rows for each game
        self._build_games_raw(teams_df)

    # ── PLAYER GAME LOGS ───────────────────────────────────────────────────────
    def collect_player_game_logs(self, season: str = '2024-25', force_refresh: bool = False):
        """
        Pulls all player game logs for the season in a single API call using
        LeagueGameLog(player_or_team_abbreviation='P').

        This replaces the old per-player loop (550 requests × 0.7s ≈ 6 min)
        with 2 requests (Regular Season + Playoffs) that take ~2 seconds total.

        Saves to: data/player_logs.csv
        """
        out_path = os.path.join(self.data_dir, 'player_logs.csv')
        if os.path.exists(out_path) and not force_refresh:
            print(f"  [SKIP] player_logs.csv already exists")
            return

        print(f"  Pulling player game logs for {season} (bulk)...")

        frames = []
        for season_type in ['Regular Season', 'Playoffs']:
            try:
                time.sleep(self.REQUEST_DELAY)
                logs = leaguegamelog.LeagueGameLog(
                    season=season,
                    season_type_all_star=season_type,
                    player_or_team_abbreviation='P',  # 'P' = player rows, 'T' = team rows
                    direction='ASC',
                )
                df = logs.get_data_frames()[0]
                if len(df) > 0:
                    df['SEASON_TYPE'] = season_type
                    frames.append(df)
                    print(f"    → {season_type}: {len(df)} rows")
                else:
                    print(f"    → {season_type}: no data")
            except Exception as e:
                print(f"    ✗ {season_type} failed: {e}")

        if not frames:
            print("  ✗ No player game log data returned.")
            return

        player_df = pd.concat(frames, ignore_index=True)

        # Normalize column names
        player_df.columns = [c.upper() for c in player_df.columns]

        # Parse date
        if 'GAME_DATE' in player_df.columns:
            player_df['GAME_DATE'] = pd.to_datetime(player_df['GAME_DATE'])

        # Parse minutes (can come as "34:22" string)
        if 'MIN' in player_df.columns:
            player_df['MIN'] = player_df['MIN'].apply(self._parse_minutes)

        player_df = player_df.sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)
        player_df.to_csv(out_path, index=False)
        print(f"  ✓ player_logs.csv saved ({len(player_df)} rows)")

    # ── ROSTERS ────────────────────────────────────────────────────────────────
    def collect_rosters(self, force_refresh: bool = False):
        """
        Builds a player_id → team_id mapping from static NBA data.
        Saves to: data/rosters.csv
        """
        out_path = os.path.join(self.data_dir, 'rosters.csv')
        if os.path.exists(out_path) and not force_refresh:
            print(f"  [SKIP] rosters.csv already exists")
            return

        print("  Building rosters from NBA static data...")

        all_players = nba_players.get_active_players()
        # NOTE: nba_teams.get_teams() not needed here — team mapping is derived
        # from player_logs.csv in build_rosters_from_logs() which is more accurate.

        rows = []
        for p in all_players:
            rows.append({
                'PLAYER_ID':   p['id'],
                'PLAYER_NAME': p['full_name'],
                'IS_ACTIVE':   p['is_active'],
            })

        roster_df = pd.DataFrame(rows)
        roster_df.to_csv(out_path, index=False)
        print(f"  ✓ rosters.csv saved ({len(roster_df)} players)")

    # ── TEAM ADVANCED STATS ────────────────────────────────────────────────────
    def collect_team_advanced_stats(self, season: str = '2024-25', force_refresh: bool = False):
        """
        Pulls team-level advanced stats: pace, offensive/defensive rating.
        Saves to: data/team_advanced.csv
        """
        out_path = os.path.join(self.data_dir, 'team_advanced.csv')
        if os.path.exists(out_path) and not force_refresh:
            print(f"  [SKIP] team_advanced.csv already exists")
            return

        print(f"  Pulling team advanced stats for {season}...")

        try:
            time.sleep(self.REQUEST_DELAY)
            adv = leaguedashteamstats.LeagueDashTeamStats(
                season=season,
                season_type_all_star='Regular Season',
                measure_type_detailed_defense='Advanced',
            )
            df = adv.get_data_frames()[0]
            df.to_csv(out_path, index=False)
            print(f"  ✓ team_advanced.csv saved ({len(df)} teams)")
        except Exception as e:
            print(f"  ✗ Team advanced stats failed: {e}")

    # ── TODAY'S GAMES HELPER ───────────────────────────────────────────────────
    def get_todays_games(self, team_advanced_path: str = None) -> list:
        """
        Returns a list of today's game dicts formatted for pipeline.run_daily_predictions().
        Pulls box score headers for today's slate.

        Returns list of dicts:
            { game_id, home_team_id, away_team_id, home_rest_days,
              away_rest_days, book_total, book_spread,
              home_defrtg, away_defrtg }
        """
        from nba_api.stats.endpoints import scoreboardv2 as scoreboard

        time.sleep(self.REQUEST_DELAY)
        today = datetime.today().strftime('%m/%d/%Y')

        try:
            sb = scoreboard.ScoreboardV2(game_date=today)
            games_header = sb.get_data_frames()[0]
        except Exception as e:
            print(f"Could not fetch today's scoreboard: {e}")
            return []

        # Load team advanced stats for defensive ratings
        adv_df = None
        adv_path = team_advanced_path or os.path.join(self.data_dir, 'team_advanced.csv')
        if os.path.exists(adv_path):
            adv_df = pd.read_csv(adv_path).set_index('TEAM_ID')

        # Load teams_raw to compute rest days
        teams_path = os.path.join(self.data_dir, 'teams_raw.csv')
        teams_df = None
        if os.path.exists(teams_path):
            teams_df = pd.read_csv(teams_path, parse_dates=['GAME_DATE'])

        todays_games = []
        for _, row in games_header.iterrows():
            game_id    = row.get('GAME_ID', '')
            home_id    = row.get('HOME_TEAM_ID', 0)
            away_id    = row.get('VISITOR_TEAM_ID', 0)

            # Defensive ratings from advanced stats
            home_defrtg = 112.0
            away_defrtg = 112.0
            if adv_df is not None:
                if home_id in adv_df.index:
                    home_defrtg = adv_df.loc[home_id, 'DEF_RATING'] if 'DEF_RATING' in adv_df.columns else 112.0
                if away_id in adv_df.index:
                    away_defrtg = adv_df.loc[away_id, 'DEF_RATING'] if 'DEF_RATING' in adv_df.columns else 112.0

            # Rest days from teams_raw
            home_rest = self._compute_rest_days(teams_df, home_id)
            away_rest = self._compute_rest_days(teams_df, away_id)

            todays_games.append({
                'game_id':         game_id,
                'game_date':       datetime.today().strftime('%Y-%m-%d'),
                'home_team_id':    home_id,
                'away_team_id':    away_id,
                'home_rest_days':  home_rest,
                'away_rest_days':  away_rest,
                'book_total':      224.5,   # placeholder — replace with odds feed
                'book_total_odds': -110,
                'book_spread':     -3.5,    # placeholder
                'book_spread_odds': -110,
                'home_defrtg':     home_defrtg,
                'away_defrtg':     away_defrtg,
                'circadian_advantage': 0,
                'TIMEZONE_CROSSINGS':  0,
                'travel_miles':        500,
                'public_pct_over':     50,
                'LINE_MOVEMENT':       0,
                'REVERSE_LINE_MOVEMENT': 0,
                'PINNACLE_IMPLIED_PROB': 0.5,
            })

        seen = set()
        unique_games = []
        for g in todays_games:
            if g["game_id"] not in seen:
                seen.add(g["game_id"])
                unique_games.append(g)
        print(f"  Found {len(unique_games)} games today")
        return unique_games

    # ── ROSTER BUILDER ─────────────────────────────────────────────────────────
    def build_rosters_from_logs(self) -> dict:
        """
        Derives { team_id: [player_id, ...] } from the most recent
        entries in player_logs.csv. More accurate than static roster data.
        """
        logs_path = os.path.join(self.data_dir, 'player_logs.csv')
        if not os.path.exists(logs_path):
            print("  player_logs.csv not found — run collect_player_game_logs() first")
            return {}

        df = pd.read_csv(logs_path, parse_dates=['GAME_DATE'])

        # Find each player's most recent team
        latest = (
            df.sort_values('GAME_DATE')
              .groupby('PLAYER_ID')
              .last()
              .reset_index()[['PLAYER_ID', 'TEAM_ID']]
        )

        rosters = {}
        for _, row in latest.iterrows():
            tid = int(row['TEAM_ID'])
            pid = int(row['PLAYER_ID'])
            rosters.setdefault(tid, []).append(pid)

        print(f"  Built rosters for {len(rosters)} teams")
        return rosters

    # ── INTERNAL HELPERS ───────────────────────────────────────────────────────
    def _build_games_raw(self, teams_df: pd.DataFrame):
        """Pairs home/away rows from teams_raw into a single row per game."""
        out_path = os.path.join(self.data_dir, 'games_raw.csv')

        home = teams_df[teams_df['MATCHUP'].str.contains('vs\\.', na=False)].copy()
        away = teams_df[teams_df['MATCHUP'].str.contains('@', na=False)].copy()

        suffix_cols = [c for c in teams_df.columns if c not in ['GAME_ID', 'GAME_DATE', 'SEASON_TYPE']]

        merged = home.merge(
            away[['GAME_ID'] + suffix_cols],
            on='GAME_ID',
            suffixes=('_HOME', '_AWAY'),
        )

        merged.to_csv(out_path, index=False)
        print(f"  ✓ games_raw.csv saved ({len(merged)} games)")

    @staticmethod
    def _parse_minutes(val) -> float:
        """Converts '34:22' minute strings to float 34.37."""
        if pd.isna(val):
            return 0.0
        val = str(val)
        if ':' in val:
            parts = val.split(':')
            try:
                return float(parts[0]) + float(parts[1]) / 60
            except ValueError:
                return 0.0
        try:
            return float(val)
        except ValueError:
            return 0.0

    @staticmethod
    def _compute_rest_days(teams_df, team_id: int) -> float:
        """Returns days since the team's last game."""
        
        if teams_df is None or team_id == 0:
            return 2.0
        team = teams_df[teams_df['TEAM_ID'] == team_id].copy()
        if len(team) == 0:
            return 2.0
        last_game = team['GAME_DATE'].max()
        delta = (datetime.today() - last_game).days
        return float(max(1, min(delta, 7)))

    def _print_summary(self):
        """Prints file sizes for all output CSVs without loading them."""
        print("\n── Data Summary ──────────────────────────────")
        for fname in ['player_logs.csv', 'teams_raw.csv', 'games_raw.csv',
                      'rosters.csv', 'team_advanced.csv']:
            path = os.path.join(self.data_dir, fname)
            if os.path.exists(path):
                kb = os.path.getsize(path) // 1024
                print(f"  {fname:<25} {kb:>6} KB")
            else:
                print(f"  {fname:<25}  not found")
        print("─────────────────────────────────────────────\n")


# ── STANDALONE USAGE ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    dc = DataCollector()
    dc.collect_all(season='2024-25')
