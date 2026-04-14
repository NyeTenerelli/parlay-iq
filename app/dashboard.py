"""
PARLAYIQ DASHBOARD
Streamlit app to view daily predictions, top parlays, and player projections.

Architecture: READ-ONLY. This dashboard never runs the pipeline.
Run predictions externally:
    python run_pipeline.py
    # or on a schedule: cron, Prefect, Airflow, etc.

Then launch dashboard:
    streamlit run app/dashboard.py
"""

import os
import sys
import pandas as pd
from datetime import datetime

import streamlit as st

# ── PATH SETUP ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA_DIR   = os.path.join(ROOT, 'data')
MODELS_DIR = os.path.join(ROOT, 'models')
OUTPUT_DIR = os.path.join(ROOT, 'output')

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='ParlayIQ',
    page_icon='🏀',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Barlow+Condensed:wght@500;700;900&display=swap');

  html, body, [class*="css"] {
    font-family: 'Barlow Condensed', sans-serif;
    background-color: #0a0c0f;
    color: #e2e8f0;
  }

  section[data-testid="stSidebar"] {
    background-color: #111318 !important;
    border-right: 1px solid #1f2530;
  }
  section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

  .main-header {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 2.4rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #e2e8f0;
    margin-bottom: 0;
  }
  .main-header span { color: #00ff87; }

  .subheader {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #4a5568;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
  }

  .parlay-card {
    background: #111318;
    border: 1px solid #1f2530;
    border-left: 4px solid #00ff87;
    border-radius: 8px;
    padding: 1rem 1.4rem;
    margin-bottom: 1rem;
  }
  .parlay-card.tier2 { border-left-color: #ffd60a; }
  .parlay-card.tier3 { border-left-color: #4a9eff; }

  .parlay-odds {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #00ff87;
  }
  .parlay-ev {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #00c967;
    letter-spacing: 0.05em;
  }
  .parlay-tier {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 700;
    color: #4a5568;
    margin-bottom: 0.25rem;
  }
  .parlay-leg { font-size: 0.9rem; color: #8896a5; padding: 2px 0; }
  .parlay-leg::before { content: '→ '; color: #00ff87; }

  .bet-chip {
    display: inline-block;
    background: rgba(0,255,135,0.1);
    border: 1px solid rgba(0,255,135,0.3);
    color: #00ff87;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 4px;
    margin-top: 0.4rem;
    letter-spacing: 0.05em;
  }
  .corr-chip {
    display: inline-block;
    background: rgba(74,158,255,0.1);
    border: 1px solid rgba(74,158,255,0.3);
    color: #4a9eff;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 4px;
    margin-top: 0.4rem;
    margin-left: 6px;
    letter-spacing: 0.05em;
  }

  [data-testid="metric-container"] {
    background: #111318;
    border: 1px solid #1f2530;
    border-radius: 8px;
    padding: 0.75rem 1rem;
  }
  [data-testid="metric-container"] label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #4a5568 !important;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #e2e8f0 !important;
  }

  .stDataFrame { border: 1px solid #1f2530 !important; border-radius: 8px; }

  .section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4a5568;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1f2530;
    margin-bottom: 1rem;
  }

  .diag-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid #1a1e27;
    font-size: 0.88rem;
  }
  .diag-label { color: #8896a5; }
  .diag-value { font-family: 'Space Mono', monospace; font-size: 0.8rem; color: #e2e8f0; }
  .diag-good  { color: #00ff87; }
  .diag-warn  { color: #ffd60a; }
  .diag-bad   { color: #ff3b5c; }

  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── DATA LOADERS (all cached, all read-only) ──────────────────────────────────

@st.cache_data(ttl=300)
def load_latest_predictions():
    if not os.path.exists(OUTPUT_DIR):
        return None, None
    files = sorted([
        f for f in os.listdir(OUTPUT_DIR)
        if f.startswith('predictions_') and f.endswith('.csv')
    ], reverse=True)
    if not files:
        return None, None
    return pd.read_csv(os.path.join(OUTPUT_DIR, files[0])), files[0]


@st.cache_data(ttl=300)
def load_latest_parlays():
    """Parlays saved as JSON by run_pipeline.py alongside the predictions CSV."""
    if not os.path.exists(OUTPUT_DIR):
        return []
    files = sorted([
        f for f in os.listdir(OUTPUT_DIR)
        if f.startswith('parlays_') and f.endswith('.json')
    ], reverse=True)
    if not files:
        return []
    import json
    with open(os.path.join(OUTPUT_DIR, files[0])) as fh:
        return json.load(fh)


@st.cache_data(ttl=600)
def load_player_logs():
    path = os.path.join(DATA_DIR, 'player_logs.csv')
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=['GAME_DATE'])


@st.cache_data(ttl=600)
def load_team_stats():
    path = os.path.join(DATA_DIR, 'team_advanced.csv')
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=300)
def load_model_diagnostics():
    """
    Accuracy / ROI tracking from output/diagnostics.json.
    Add diagnostics writing to run_pipeline.py to populate this.
    Expected keys: over_accuracy, roi, avg_edge, total_bets,
                   player_pts_mae, player_reb_mae, player_ast_mae,
                   team_pts_mae, spread_mae, roi_history, correlation_accuracy
    """
    path = os.path.join(OUTPUT_DIR, 'diagnostics.json')
    if not os.path.exists(path):
        return None
    import json
    with open(path) as fh:
        return json.load(fh)


def file_kb(path: str) -> int:
    """Fast file size — no CSV load needed."""
    return os.path.getsize(path) // 1024 if os.path.exists(path) else 0


def last_run_date() -> str:
    if not os.path.exists(OUTPUT_DIR):
        return None
    files = sorted([
        f for f in os.listdir(OUTPUT_DIR)
        if f.startswith('predictions_') and f.endswith('.csv')
    ], reverse=True)
    if not files:
        return None
    return files[0].replace('predictions_', '').replace('.csv', '')


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ ParlayIQ")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["Today's Parlays", "Game Predictions", "Player Projections",
         "Team Stats"],
         # , "Model Diagnostics", "System Status" comented out
        label_visibility='collapsed'
    )

    st.markdown("---")

    # Pipeline is read-only: runs externally via run_pipeline.py / cron
    st.info("Run `python run_pipeline.py` to refresh predictions.", icon="ℹ️")

    if st.button("↺ Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    last_run = last_run_date()
    if last_run:
        st.markdown(
            f'<div style="font-family:Space Mono,monospace;font-size:0.58rem;'
            f'color:#2d3748;margin-top:0.5rem;">Last run: {last_run}</div>',
            unsafe_allow_html=True
        )


# ── PAGE: TODAY'S PARLAYS ─────────────────────────────────────────────────────
if page == "Today's Parlays":
    st.markdown(
        '<div class="main-header">Parlay<span>IQ</span></div>'
        f'<div class="subheader">// {datetime.today().strftime("%A, %B %d %Y")}</div>',
        unsafe_allow_html=True
    )

    predictions_df, src = load_latest_predictions()
    parlays = load_latest_parlays()

    # ── Summary metrics ───────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Games Today", len(predictions_df) if predictions_df is not None else 0)
    with c2:
        pos_ev = int(predictions_df['is_positive_ev'].sum()) if (
            predictions_df is not None and 'is_positive_ev' in predictions_df.columns
        ) else 0
        st.metric("+EV Games", pos_ev)
    with c3:
        st.metric("Parlays Found", len(parlays))
    with c4:
        top_ev = max((p.get('ev_per_100', 0) for p in parlays), default=0)
        st.metric("Best EV", f"+${top_ev:.0f}/100" if top_ev > 0 else "—")

    # ── Parlay cards ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1rem;">// top parlays</div>',
                unsafe_allow_html=True)

    if not parlays:
        st.markdown(
            '<div style="color:#4a5568;font-family:Space Mono,monospace;font-size:0.75rem;'
            'padding:1.5rem 0;">No parlays available. '
            'Run <code>python run_pipeline.py</code> to generate today\'s picks.</div>',
            unsafe_allow_html=True
        )
    else:
        for p in parlays[:8]:
            tier       = p.get('tier', '')
            tier_class = 'tier2' if 'Tier 2' in tier else ('tier3' if 'Tier 3' in tier else '')
            odds       = p.get('combined_odds', 'N/A')
            ev         = p.get('ev_per_100', 0)
            bet        = p.get('recommended_bet', 0)
            prob       = p.get('combined_probability', 0)
            legs       = p.get('legs', [])
            corr       = p.get('correlation_bonus', 0)
            edge       = p.get('edge', 0)

            legs_html = ''.join(f'<div class="parlay-leg">{leg}</div>' for leg in legs)
            corr_chip = f'<span class="corr-chip">CORR +{corr:.1%}</span>' if corr > 0 else ''

            st.markdown(f"""
            <div class="parlay-card {tier_class}">
              <div class="parlay-tier">{tier}</div>
              <div style="display:flex;align-items:baseline;gap:1rem;margin-bottom:0.6rem;">
                <div class="parlay-odds">{odds}</div>
                <div class="parlay-ev">+${ev:.2f}/100 &nbsp;·&nbsp; {prob:.1%} win &nbsp;·&nbsp; edge {edge:+.1%}</div>
              </div>
              {legs_html}
              <div style="margin-top:0.5rem;">
                <span class="bet-chip">BET ${bet:.2f}</span>{corr_chip}
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Win probability distribution ──────────────────────────────────────
        probs = [p.get('combined_probability', 0) for p in parlays if p.get('combined_probability')]
        if probs:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// parlay win probability distribution</div>', unsafe_allow_html=True)
            st.bar_chart(pd.DataFrame({'Win Probability': probs}))


# ── PAGE: GAME PREDICTIONS ────────────────────────────────────────────────────
elif page == "Game Predictions":
    st.markdown('<div class="main-header">Game <span>Predictions</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="subheader">// over/under · spread · ev · confidence</div>',
                unsafe_allow_html=True)

    predictions_df, src = load_latest_predictions()

    if predictions_df is None:
        st.info("No predictions found. Run `python run_pipeline.py` first.")
    else:
        if src:
            st.caption(f"Source: {src}")

        display_cols = {
            'matchup':           'Game',
            'predicted_total':   'Pred Total',
            'book_total':        'Book Total',
            'over_pick':         'Pick',
            'total_ev':          'EV (per $100)',
            'total_edge':        'Edge',
            'confidence':        'Confidence',
            'spread_prediction': 'Pred Spread',
            'spread_ev':         'Spread EV',
        }
        avail = {k: v for k, v in display_cols.items() if k in predictions_df.columns}
        df_show = predictions_df[list(avail.keys())].rename(columns=avail).copy()

        for col in ['Pred Total', 'Book Total', 'Pred Spread']:
            if col in df_show.columns:
                df_show[col] = df_show[col].apply(lambda x: f"{x:.1f}" if pd.notna(x) else '—')
        for col in ['EV (per $100)', 'Spread EV']:
            if col in df_show.columns:
                df_show[col] = df_show[col].apply(lambda x: f"+${x:.2f}" if x > 0 else f"${x:.2f}")
        if 'Confidence' in df_show.columns:
            df_show['Confidence'] = df_show['Confidence'].apply(lambda x: f"{x:.1%}")
        if 'Edge' in df_show.columns:
            df_show['Edge'] = df_show['Edge'].apply(lambda x: f"{x:+.1%}")

        st.dataframe(df_show, use_container_width=True, hide_index=True)

        # ── EV by game ────────────────────────────────────────────────────────
        if 'total_ev' in predictions_df.columns:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// expected value by game</div>', unsafe_allow_html=True)
            st.bar_chart(predictions_df[['matchup', 'total_ev']].set_index('matchup'))

        # ── Confidence distribution ───────────────────────────────────────────
        if 'confidence' in predictions_df.columns:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// model confidence distribution</div>', unsafe_allow_html=True)
            conf = predictions_df['confidence'].dropna()
            buckets = pd.cut(
                conf,
                bins=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.0],
                labels=['50-55%', '55-60%', '60-65%', '65-70%', '70-75%', '75%+']
            )
            st.bar_chart(buckets.value_counts().sort_index())


# ── PAGE: PLAYER PROJECTIONS ──────────────────────────────────────────────────
elif page == "Player Projections":
    st.markdown('<div class="main-header">Player <span>Projections</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="subheader">// projection · line · edge · probability</div>',
                unsafe_allow_html=True)

    player_df = load_player_logs()

    if player_df is None:
        st.info("No player data found. Run data collection first.")
    else:
        player_df = player_df.sort_values('GAME_DATE')

        # ── Build per-player summary ──────────────────────────────────────────
        agg_dict = {'GAMES': ('PTS', 'count')}
        if 'PLAYER_NAME' in player_df.columns:
            agg_dict['PLAYER_NAME'] = ('PLAYER_NAME', 'last')
        if 'TEAM_ABBREVIATION' in player_df.columns:
            agg_dict['TEAM'] = ('TEAM_ABBREVIATION', 'last')
        for stat in ['PTS', 'REB', 'AST', 'MIN']:
            if stat in player_df.columns:
                agg_dict[f'{stat}_AVG'] = (stat, 'mean')

        summary = player_df.groupby('PLAYER_ID').agg(**agg_dict).reset_index()

        # L5 rolling average
        if 'PTS' in player_df.columns:
            l5 = (
                player_df.groupby('PLAYER_ID').tail(5)
                .groupby('PLAYER_ID')['PTS'].mean().round(1).rename('PTS_L5')
            )
            summary = summary.merge(l5, on='PLAYER_ID', how='left')

        # ── Projection vs line edge columns ───────────────────────────────────
        if 'PTS_AVG' in summary.columns:
            summary['LINE']       = summary['PTS_AVG'].round(1)     # proxy — replace with odds feed
            summary['PROJ']       = summary.get('PTS_L5', summary['PTS_AVG']).round(1)
            summary['EDGE']       = (summary['PROJ'] - summary['LINE']).round(1)
            summary['EDGE_STR']   = summary['EDGE'].apply(lambda x: f'+{x:.1f}' if x > 0 else f'{x:.1f}')

        # ── Filter controls ───────────────────────────────────────────────────
        f1, f2 = st.columns([3, 1])
        with f1:
            search = st.text_input("Search player", placeholder="e.g. Tatum, Curry")
        with f2:
            min_g = st.number_input("Min games", min_value=1, max_value=50, value=10)

        summary = summary[summary['GAMES'] >= min_g]
        if search:
            name_col = 'PLAYER_NAME' if 'PLAYER_NAME' in summary.columns else 'PLAYER_ID'
            summary = summary[
                summary[name_col].astype(str).str.contains(search, case=False, na=False)
            ]

        for col in ['PTS_AVG', 'REB_AVG', 'AST_AVG', 'MIN_AVG']:
            if col in summary.columns:
                summary[col] = summary[col].round(1)

        show_cols = [c for c in [
            'PLAYER_NAME', 'TEAM', 'GAMES',
            'PTS_L5', 'PTS_AVG', 'LINE', 'PROJ', 'EDGE_STR',
            'REB_AVG', 'AST_AVG', 'MIN_AVG'
        ] if c in summary.columns]

        rename_map = {
            'PTS_L5': 'L5 Avg', 'PTS_AVG': 'Season Avg',
            'LINE': 'Line (proxy)', 'PROJ': 'Projection', 'EDGE_STR': 'Edge',
            'REB_AVG': 'REB', 'AST_AVG': 'AST', 'MIN_AVG': 'MIN',
        }
        st.dataframe(
            summary[show_cols].rename(columns=rename_map)
                              .sort_values('Season Avg', ascending=False)
                              .head(150),
            use_container_width=True,
            hide_index=True
        )
        st.caption(
            "Line (proxy) = season average. Wire in a real odds feed for accurate edge values."
        )


# ── PAGE: TEAM STATS ──────────────────────────────────────────────────────────
elif page == "Team Stats":
    st.markdown('<div class="main-header">Team <span>Stats</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">// pace · off rating · def rating · net rating</div>',
                unsafe_allow_html=True)

    team_df = load_team_stats()
    if team_df is None:
        st.info("No team advanced stats found. Run data collection first.")
    else:
        show_cols = [c for c in [
            'TEAM_NAME', 'TEAM_ABBREVIATION', 'W', 'L',
            'OFF_RATING', 'DEF_RATING', 'NET_RATING',
            'PACE', 'TS_PCT', 'AST_PCT', 'REB_PCT'
        ] if c in team_df.columns]

        df_show = team_df[show_cols].copy()
        if 'NET_RATING' in df_show.columns:
            df_show = df_show.sort_values('NET_RATING', ascending=False)

        st.dataframe(df_show, use_container_width=True, hide_index=True)

        if 'OFF_RATING' in df_show.columns and 'DEF_RATING' in df_show.columns:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// off vs def rating by team</div>', unsafe_allow_html=True)
            chart_df = df_show.set_index(
                'TEAM_ABBREVIATION' if 'TEAM_ABBREVIATION' in df_show.columns else df_show.index
            )[['OFF_RATING', 'DEF_RATING']]
            st.bar_chart(chart_df)


# ── PAGE: MODEL DIAGNOSTICS ───────────────────────────────────────────────────
elif page == "Model Diagnostics":
    st.markdown('<div class="main-header">Model <span>Diagnostics</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="subheader">// accuracy · roi · calibration · edge</div>',
                unsafe_allow_html=True)

    diag = load_model_diagnostics()

    # ── Top metrics ───────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        acc = diag.get('over_accuracy') if diag else None
        st.metric("Over/Under Accuracy", f"{acc:.1%}" if acc else "—")
    with c2:
        roi = diag.get('roi') if diag else None
        st.metric("ROI", f"{roi:+.1%}" if roi is not None else "—")
    with c3:
        edge = diag.get('avg_edge') if diag else None
        st.metric("Avg Edge vs Market", f"{edge:+.2%}" if edge is not None else "—")
    with c4:
        n = diag.get('total_bets') if diag else None
        st.metric("Bets Tracked", str(n) if n else "—")

    if diag is None:
        st.markdown(
            '<div style="color:#4a5568;font-family:Space Mono,monospace;'
            'font-size:0.75rem;line-height:1.8;padding:1rem 0;">'
            'No diagnostics file found at <code>output/diagnostics.json</code>.<br><br>'
            'After your models predict real games, track results and write accuracy / ROI '
            'data to this file from <code>run_pipeline.py</code>. The dashboard will '
            'automatically display it here.</div>',
            unsafe_allow_html=True
        )
    else:
        # ── Per-model MAE ─────────────────────────────────────────────────────
        st.markdown('<div class="section-label" style="margin-top:1rem;">'
                    '// model mae (mean absolute error)</div>', unsafe_allow_html=True)

        mae_rows = [
            ('Player Model — PTS',  diag.get('player_pts_mae'),  4.0,  6.0, 'pts'),
            ('Player Model — REB',  diag.get('player_reb_mae'),  2.0,  4.0, 'reb'),
            ('Player Model — AST',  diag.get('player_ast_mae'),  1.5,  3.0, 'ast'),
            ('Team Score Model',    diag.get('team_pts_mae'),    6.0, 10.0, 'pts'),
            ('Game Spread Model',   diag.get('spread_mae'),      5.0,  9.0, 'pts'),
        ]
        for label, val, good, warn, unit in mae_rows:
            if val is None:
                css, display = 'diag-warn', '—'
            elif val <= good:
                css, display = 'diag-good', f'{val:.2f} {unit}'
            elif val <= warn:
                css, display = 'diag-warn', f'{val:.2f} {unit}'
            else:
                css, display = 'diag-bad', f'{val:.2f} {unit}'

            st.markdown(
                f'<div class="diag-row">'
                f'<span class="diag-label">{label}</span>'
                f'<span class="diag-value {css}">{display}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        # ── ROI over time ─────────────────────────────────────────────────────
        roi_history = diag.get('roi_history', [])
        if roi_history:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// roi over time</div>', unsafe_allow_html=True)
            roi_df = pd.DataFrame(roi_history)
            if 'date' in roi_df.columns and 'roi' in roi_df.columns:
                st.line_chart(roi_df.set_index('date')['roi'])

        # ── Correlation accuracy ──────────────────────────────────────────────
        corr_data = diag.get('correlation_accuracy', {})
        if corr_data:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                        '// predicted correlation vs actual joint hit rate</div>',
                        unsafe_allow_html=True)
            corr_df = pd.DataFrame([
                {'Leg Pair': k,
                 'Predicted Corr': v.get('predicted', 0),
                 'Actual Joint Hit%': v.get('actual', 0)}
                for k, v in corr_data.items()
            ])
            st.dataframe(corr_df, use_container_width=True, hide_index=True)


# ── PAGE: SYSTEM STATUS ───────────────────────────────────────────────────────
elif page == "System Status":
    st.markdown('<div class="main-header">System <span>Status</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">// files · models · pipeline</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-label">// data files</div>', unsafe_allow_html=True)
        for f in ['player_logs.csv', 'teams_raw.csv', 'games_raw.csv',
                  'rosters.csv', 'team_advanced.csv']:
            path = os.path.join(DATA_DIR, f)
            if os.path.exists(path):
                # FIX: use os.path.getsize — never load CSV just to count rows
                st.success(f"✓ {f}  ({file_kb(path):,} KB)")
            else:
                st.error(f"✗ {f}  — missing")

    with col2:
        st.markdown('<div class="section-label">// model files</div>', unsafe_allow_html=True)
        for f in ['player_model.pkl', 'team_model.pkl', 'game_model.pkl']:
            path = os.path.join(MODELS_DIR, f)
            if os.path.exists(path):
                st.success(f"✓ {f}  ({file_kb(path):,} KB)")
            else:
                st.error(f"✗ {f}  — not trained yet")

    st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                '// pipeline files</div>', unsafe_allow_html=True)

    for rel_path, label in [
        ('pipeline/data_collector.py',      'DataCollector'),
        ('pipeline/feature_engineering.py', 'FeatureEngineer'),
        ('pipeline/player_model.py',        'PlayerModel'),
        ('pipeline/team_model.py',          'TeamModel'),
        ('pipeline/game_model.py',          'GameModel'),
        ('pipeline/parlay_engine.py',       'ParlayEngine'),
        ('pipeline/pipeline.py',            'ParlayIQPipeline'),
        ('run_pipeline.py',                 'Entry point'),
        ('app/dashboard.py',               'Dashboard'),
    ]:
        full = os.path.join(ROOT, rel_path)
        if os.path.exists(full):
            st.success(f"✓ {rel_path}  —  {label}  ({file_kb(full)} KB)")
        else:
            st.error(f"✗ {rel_path}  —  {label}  MISSING")

    # ── Recent output files ───────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1.5rem;">'
                '// recent outputs</div>', unsafe_allow_html=True)

    if os.path.exists(OUTPUT_DIR):
        out_files = sorted(os.listdir(OUTPUT_DIR), reverse=True)[:10]
        for f in out_files:
            path  = os.path.join(OUTPUT_DIR, f)
            kb    = file_kb(path)
            mtime = datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M')
            st.markdown(
                f'<div class="diag-row">'
                f'<span class="diag-label">{f}</span>'
                f'<span class="diag-value">{kb} KB &nbsp;·&nbsp; {mtime}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
    else:
        st.caption("output/ directory not found.")
