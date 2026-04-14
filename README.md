# ParlayIQ

An NBA daily prediction pipeline that uses machine learning to generate game totals predictions, player prop projections, and positive expected value (EV) parlay recommendations.

---

## What It Does

ParlayIQ runs a full prediction pipeline each day:

1. **Collects data** from the NBA API — player game logs, team stats, box scores
2. **Engineers features** — rolling averages, rest days, pace estimates, opponent defensive ratings
3. **Trains three ML models** on historical data (XGBoost):
   - `PlayerModel` — predicts each player's points, rebounds, and assists
   - `TeamModel` — predicts team score and pace
   - `GameModel` — predicts game totals (over/under) and spreads
4. **Fetches today's games** and generates predictions
5. **Builds parlays** using correlation-aware probability estimates and Kelly Criterion bet sizing
6. **Outputs results** as CSVs/JSON and optionally displays them in a Streamlit dashboard

---

## Project Structure

```
ParlayIQ/
├── pipeline/
│   ├── data_collector.py       # NBA API data collection
│   ├── feature_engineering.py  # Feature building utilities
│   ├── player_model.py         # XGBoost player prop model
│   ├── team_model.py           # XGBoost team score/pace model
│   ├── game_model.py           # XGBoost over/under + spread model
│   ├── parlay_engine.py        # Parlay builder, EV calc, Kelly sizing
│   └── parlayiq_pipeline.py    # Main orchestration logic
├── app/
│   └── dashboard.py            # Streamlit read-only dashboard
├── data/                       # Auto-generated CSVs from NBA API
├── models/                     # Saved .pkl model files
├── output/                     # Daily predictions and parlays
├── run_pipeline.py             # Single entry point to run everything
├── fetch_odds.py               # Odds fetcher (see Known Limitations)
└── test_odds.py                # Odds API test script
```

---

## Setup

### Requirements

```
python >= 3.9
nba_api
pandas
numpy
xgboost
scikit-learn
streamlit
requests
```

Install dependencies:

```bash
pip install nba_api pandas numpy xgboost scikit-learn streamlit requests
```

---

## Usage

### Run the full pipeline (collect data + train + predict)

```bash
python run_pipeline.py
```

### Train on multiple seasons for better accuracy

```bash
python run_pipeline.py --seasons 2022-23 2023-24 2024-25 --train
```

### Skip data collection (use existing CSVs)

```bash
python run_pipeline.py --no-collect
```

### Force re-pull all data from the NBA API

```bash
python run_pipeline.py --force-refresh
```

### Set a custom bankroll for Kelly sizing

```bash
python run_pipeline.py --bankroll 2500
```

### Launch the Streamlit dashboard

First run the pipeline to generate output files, then:

```bash
streamlit run app/dashboard.py
```

The dashboard is **read-only** — it displays whatever the pipeline last saved to `output/`.

---

## Output Files

After each run, results are saved to `output/`:

| File | Description |
|---|---|
| `predictions_YYYYMMDD.csv` | Game-level over/under predictions with EV and confidence |
| `parlays_YYYYMMDD.json` | Ranked parlay recommendations with Kelly-sized bet amounts |

---

## Models

### PlayerModel (`player_model.py`)
Predicts a player's points, rebounds, and assists for the next game using their last 5 and 10 game rolling averages, minutes trend, and rest days. Uses three separate XGBoost regressors (one per stat).

### TeamModel (`team_model.py`)
Aggregates player predictions into team-level projections and predicts team score and pace. Applies minutes-weighted averaging across roster players.

### GameModel (`game_model.py`)
Predicts the game total (over/under) using both teams' rolling stats, rest advantages, pace differential, and optional advanced context features (travel miles, home stand length, etc.). Includes a spread model as well.

### ParlayEngine (`parlay_engine.py`)
Combines individual legs into parlay bets. Adjusts combined probability for known correlations between bet types (e.g., a high-scoring game correlates with star players exceeding point totals). Uses Kelly Criterion (quarter Kelly by default) for bet sizing.

---

## Known Limitations

### No live odds integration
The pipeline currently **does not have a working odds feed**. `fetch_odds.py` is a stub pointing at APIs that are not yet fully integrated:
- `fetch_odds.py` uses the Odds API (`api.odds-api.io`) — needs a valid API key and endpoint verification

When no odds are available, the pipeline falls back to default assumptions (`-110` on both sides, implied line from rolling averages). **EV calculations and Kelly sizing are not meaningful without real book lines.**

To add a working odds source, plug it into `parlayiq_pipeline.py`'s `fetch_all_odds()` / `match_odds_by_teams()` methods.

### Models need real data to be useful
Predictions are only as good as the training data. For best results, train on at least 2-3 full NBA seasons:

```bash
python run_pipeline.py --seasons 2022-23 2023-24 2024-25 --train
```

### Correlation weights are estimates
The parlay correlation weights in `parlay_engine.py` (e.g., how much a high-scoring game boosts a player's points prop) are starting estimates, not backtested values. These should be tuned against historical parlay outcomes before using for real bets.

### AI-assisted code
Portions of the initial codebase were generated with AI assistance and have been iteratively fixed (`fix1.py`, `fix2.py` patch duplicate game deduplication and same-game parlay prevention). The codebase should be treated as a working prototype requiring further testing and validation.

---

## Disclaimer

This tool is for **educational and research purposes only**. It does not constitute financial or betting advice. Past model accuracy does not guarantee future results. Always gamble responsibly and within your local laws please.
