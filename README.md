# FPL Predictor — ML-Driven Fantasy Premier League Team Selection

An end-to-end machine learning system that predicts Fantasy Premier League (FPL) player points and uses integer linear programming to pick a squad. It's evaluated by replaying past seasons week by week under FPL's real transfer rules. Over GW2–35 of 2025-26, the model's team finished **121 points ahead of the average manager**, ahead in 19 of 34 weeks. So far this season (GW2–14) it's level: 8 points behind.

---

## Overview

Most FPL managers rely on intuition, form and fixture difficulty when picking their team. This project replaces that with a data pipeline: pull FPL data, engineer features, train a gradient boosting model to predict each player's points for next week, and solve a constrained optimisation problem to pick the best squad within FPL's rules.

A Streamlit app shows next week's recommended team, the model's backtest performance for every season, and how it works.

---

## Results

### Backtest

Each week, the model is trained only on earlier seasons and the earlier weeks of the season being replayed. It then picks a team, which is scored on what actually happened. The model never sees later weeks or later seasons.

Teams are scored two ways:
- **FPL rules:** a free squad in the first week, then 1 free transfer a week (unused ones bank, up to 5) and −4 points for each extra transfer. Selling a player keeps only half of any price rise.
- **New squad every week:** no transfer costs. This measures how well the model ranks players, but no real manager can do it.

Against the average manager, where FPL publishes it:

| Season | Weeks | Model, FPL rules | Average manager | Difference | Model, new squad every week |
|---|---|---|---|---|---|
| 2025-26 | GW2–35 | 1,770 | 1,649 | **+121** (ahead 19 of 34 weeks) | 2,040 (+391) |
| 2026-27 (so far) | GW2–14 | 677 | 685 | **−8** (ahead 5 of 13 weeks) | 801 (+116) |

Points per week across every season loaded:

| Season | Weeks | FPL rules | New squad every week | Points lost to hits |
|---|---|---|---|---|
| 2022-23 | GW5–38* | 60.2 | 64.2 | 76 |
| 2023-24 | GW2–38 | 56.4 | 59.4 | 64 |
| 2024-25 | GW2–38 | 58.3 | 64.8 | 52 |
| 2025-26 | GW2–38 | 52.2 | 60.2 | 48 |
| 2026-27 | GW2–14 | 52.1 | 61.6 | 0 |

\*The first season loaded has no earlier season to learn from, so it starts at GW5. GW7 is missing because it was postponed. GW8 is skipped because there was no previous week's data to predict from.

The backtest uses no chips (wildcard, free hit, bench boost, triple captain), while the average manager's score includes them.

### What changed the model, and how much

Model 8 adds price, underlying stats (xG, xA, bonus points, saves, defensive contributions) and team strength (each team's and next opponent's expected goals for and against) to model 7. Both were compared over 124 weeks, 2023-24 to 2026-27:

| | Model 7 | Model 8 | Difference ± standard error |
|---|---|---|---|
| Prediction error per player (MSE) | 6.172 | 6.114 | −0.059 ± 0.012 |
| Actual points of the 30 highest-predicted players, per player per week | 4.46 | 4.58 | +0.12 ± 0.04 |
| Squad points per week, new squad every week | 61.3 | 61.4 | +0.2 ± 1.1 |
| Squad points per week, FPL rules | 54.0 | 53.1 | −0.9 ± 1.4 |

Player predictions improved clearly. The effect on team points is within the backtest's noise (see finding 3 below).

### Findings

1. **Transfer costs change the conclusion.** Rebuilding the squad for free every week makes the model look 270 points better over 2025-26, and turns this season's −8 into +116. Any FPL backtest that ignores transfers overstates the model.
2. **Picking the top predictions amplifies over-prediction (the optimiser's curse).** Selecting the maximum of noisy predictions favours players the model happens to over-rate. A one-hot of player names made this much worse: it let the model memorise a fringe player's one big score and captain them the next week. Removing it cut squad over-prediction in both seasons tested. More flexible XGBoost settings had the same effect, so model 8 keeps the heavily regularised ones.
3. **Squad backtests can't tell similar models apart.** Two models' weekly squad scores differ by about 12 points from luck alone. Confirming a 1-point-a-week edge would take around 600 weeks, about 16 seasons. So models are chosen on player-level accuracy, and squad backtests are a check that nothing broke.
4. **Archive data has gaps that look like zeros.** In 2022-23, starts and xG weren't recorded before GW16 and are stored as 0. The loader detects gameweeks where a stat is zero for every player and stores it as missing instead.

---

## Architecture

```
FPL API (this season)  +  public archive of the same API (2022-23 onwards)
   │
   ▼
Data Engineering (Kedro)
   │  ├── Season-aware SQLite tables: a refresh replaces only this season
   │  ├── Gameweek-by-gameweek player history (parallel requests, timeouts, retries)
   │  └── Fixtures
   │
   ▼
Feature Engineering (SQL + pandas)
   │  ├── Playing time, form and underlying stats over recent matches
   │  ├── Team and next-opponent strength: xG for and against over 6 gameweeks
   │  └── Price and ownership
   │
   ▼
Model (XGBoost in an sklearn Pipeline, built from config)
   │  └── Walk-forward backtests across seasons; MLflow tracking for Kedro runs
   │
   ▼
Team Optimisation (PuLP integer linear programming)
   │  ├── Squad: £100m, 2/5/5/3 positions, 3 per club, best formation, captain
   │  └── Transfers: free transfers, banking, −4 hits, selling prices
   │
   ▼
Streamlit App
   ├── Recommended team for next gameweek
   ├── Model performance: every season, under both rule sets
   └── How it works
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Pipeline orchestration | [Kedro](https://kedro.org/) |
| Gradient boosting | XGBoost (sklearn API) |
| Optimisation | [PuLP](https://coin-or.github.io/pulp/) (CBC solver) |
| Experiment tracking | MLflow |
| Storage | SQLite; the `cloud` Kedro environment writes the raw tables to S3 |
| Data sources | [FPL API](https://fantasy.premierleague.com/api/), [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) archive |
| App | Streamlit + Plotly |

---

## Key Technical Details

**No look-ahead.** Each gameweek's rows predict the next gameweek using only what's known once the current week has finished. Rolling windows reset each season, and team form for week *t* uses matches up to *t* only. Tests check that a backtest never trains on later weeks or seasons.

**Several seasons in one database.** FPL reassigns player and team IDs every season, so every join and window is keyed by season. Players are linked across seasons by FPL's permanent player code. A custom Kedro dataset replaces only the seasons being saved, so refreshing this season never overwrites the past.

**Team strength from player data.** Each team's xG for and against comes from summing players' xG per fixture. Fixture and home/away identify the team, so a player who later changes club isn't counted for the wrong one.

**Optimisation.** Squad selection is an integer linear program with binary variables for squad, starting XI, captain and formation, maximising predicted points for the XI with the captain doubled. The transfer version adds variables for players in and out, a −4 penalty per transfer beyond the free ones, and FPL's selling-price rule.

**Backtest scoring follows FPL's rules.** Automatic substitutions keep a valid formation, and the vice-captain is doubled if the captain doesn't play.

---

## Project Structure

```
App/streamlit_app.py              # Streamlit app: reads prebuilt files, does no modelling
fpl-modelling/
├── conf/base/                    # Kedro catalog (feature SQL), parameters, model configs
├── conf/cloud/                   # S3 storage
├── src/fpl_modelling/
│   ├── FPL_API.py                # FPL API client
│   ├── app_data.py               # Builds the app's data: next pick + backtests
│   ├── load_past_season.py       # Loads a finished season from the public archive
│   ├── datasets/                 # Season-aware SQL dataset
│   └── pipelines/
│       ├── data_engineering/     # API ingestion
│       ├── data_preprocessing/   # Filtering, rolling features, train/test split
│       ├── model_training/
│       ├── model_prediction/
│       ├── model_evaluation/
│       └── optimisation/         # Squad and transfer optimisers
└── tests/
```

---

## Running the Project

**Prerequisites:** Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd fpl-modelling
uv sync
source .venv/bin/activate

# One-off: load finished seasons to train on
for s in 2022-23 2023-24 2024-25 2025-26; do python -m fpl_modelling.load_past_season $s; done

# Refresh this season from the FPL API, pick next week's team and run the backtests.
# Past seasons' backtests are cached; add --rebuild-history after changing the model.
python -m fpl_modelling.app_data --refresh

# Launch the app (from the repo root)
cd .. && streamlit run App/streamlit_app.py
```

The app's sidebar **Refresh** button re-runs the build. The Kedro pipelines can also be run directly, e.g. `kedro run --pipeline update_tables`.

---

## Future Work

- **Recommend transfers from your own team.** The transfer optimiser already powers the backtest.
- **Stop chasing noise.** Transfers are chosen one week at a time, so they react to week-to-week swings in predictions (e.g. selling a premium player for one week and buying him back). Planning over several weeks, or requiring a margin before transferring, should help.
- **Chips:** model when to play the wildcard, free hit, bench boost and triple captain.
- **Injury news:** FPL's availability flags aren't available historically, so the model can't learn from them yet.
