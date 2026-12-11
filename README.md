# FPL Predictor — ML-Driven Fantasy Premier League Team Selection

An end-to-end machine learning system that predicts Fantasy Premier League (FPL) player points, then uses integer linear programming to pick a squad and make transfers, and an optimal-stopping rule to time chips. It's evaluated by replaying past seasons week by week under each season's real FPL rules. Playing with chips, the model's team **beat the average manager in all four full seasons replayed** (+216, +122, +155 and +243 points). That would have finished around the **top 13–30% of all FPL managers**: clearly better than average, well short of elite. It's 4 points behind the average so far this season. The current version adds FPL's injury flags to the model and plans transfers 3 weeks ahead. Without chips, that scored 259 points more than the previous version over the same 158 weeks (+1.6 a week), most of it from planning; see [Planning transfers](#planning-transfers-over-several-weeks) for the standard errors.

---

## Overview

Most FPL managers rely on intuition, form and fixture difficulty when picking their team. This project replaces that with a data pipeline: pull FPL data, engineer features, train a gradient boosting model to predict each player's points for next week, and solve a constrained optimisation problem to pick the best squad within FPL's rules.

A Streamlit app shows next week's recommended team, season-by-season backtest results, a technical page comparing models and transfer strategies (backed by MLflow runs), and how it works.

---

## Results

### Backtest

Each week, the model is trained only on earlier seasons and the earlier weeks of the season being replayed. It then picks a team, which is scored on what actually happened. The model never sees later weeks or later seasons.

Teams are scored three ways, all from the same predictions each week:
- **FPL rules + chips:** a free squad in the first week, then 1 free transfer a week (unused ones bank, up to 5 from 2024-25 and 2 before) and −4 points for each extra transfer. Selling a player keeps only half of any price rise. Chips follow each season's rules: from 2025-26, every chip once in each half of the season; before that, two wildcards (one per half) and one free hit, bench boost and triple captain.
- **FPL rules, no chips:** the same, without chips.
- **New squad every week:** no transfer costs. This measures how well the model ranks players, but no real manager can do it.

| Season | Weeks | Model, FPL rules + chips | Average manager | Difference | Weeks ahead | Estimated finish | Without chips | New squad every week |
|---|---|---|---|---|---|---|---|---|
| 2022-23 | GW3–38* | 2,078 | 1,862 | **+216** | 20 of 34 | top 19% (2.2M of 11.4M) | 1,933 (+71) | 2,218 (+356) |
| 2023-24 | GW2–38 | 2,061 | 1,939 | **+122** | 20 of 37 | top 29% (3.2M of 10.9M) | 2,069 (+130) | 2,294 (+355) |
| 2024-25 | GW2–38 | 2,106 | 1,951 | **+155** | 23 of 37 | top 29% (3.4M of 11.5M) | 2,136 (+185) | 2,428 (+477) |
| 2025-26 | GW2–38 | 2,084 | 1,841 | **+243** | 27 of 37 | top 13% (1.7M of 13.1M) | 2,111 (+270) | 2,211 (+370) |
| 2026-27 (so far) | GW2–14 | 681 | 685 | −4 | 6 of 13 | top 45% after GW14 | 681 (−4) | 794 (+109) |

Model 9, transfers planned 3 weeks ahead. Every backtested week is included. GW1 can't be predicted in any season, because each week's data predicts the following week. \*2022-23 is the first season loaded, so it has no earlier season to learn from and starts at GW3, the first week with any training data. Its GW7 was postponed, and GW8 is skipped because there was no previous week's data to predict from.

Average manager scores are FPL's official figures. This season's come from the live API. Past seasons' come from end-of-season [Wayback Machine](https://web.archive.org/) snapshots of the same API, taken after all 38 gameweeks were finished and checked.

### Estimated finishing rank

FPL doesn't publish the distribution of season scores, but every manager's public history lists their final points and overall rank for each past season. The `manager_ranks` pipeline samples 600 managers' histories (205–400 per past season; only points and ranks are kept), which maps season points to overall rank. Rank divided by the number of managers that season (from the same Wayback snapshots) gives the percentile. Weeks the model can't predict (GW1, plus GW2 and GW8 in 2022-23) are counted at the average manager's score.

Luck matters a lot at this scale. The model's weekly margin over the average manager has a standard deviation of 10–15 points, about ±80 points over a season, which moves the estimated finish between roughly the top 6% and top 40%. For reference, the average manager's season total lands around the top 45%, just above the median. A new squad every week, which isn't allowed, would have finished in the top 1.5–7%.

### Chips

| | 2022-23 | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|---|
| Chips' effect on the season (vs the same model without chips) | +145 | −8 | −30 | −27 |
| of which: triple captain, bench boost and free hit in the weeks they were played | +54 | +17 | +20 | +43 |

Triple captain, bench boost and free hit add points cleanly in the week they're played. Wildcards don't: once the two strategies own different squads, their totals drift apart by up to ±90 points a season, so the chips' overall effect can't be told apart from zero. With planned transfers the no-chips team already fixes its squad steadily, which leaves wildcards less to do: the chips team is behind in three of four seasons, despite the one-week chips' gains.

Timing was checked against playing each one-week chip in a random week of its window. The stopping rule gained **+2.4 ± 2.7 points per chip** (15 chips), so its timing isn't distinguishable from chance overall. Free hits did best (+6.3 on average over 5, mostly from two blank or double gameweeks); bench boost (+2.6) and triple captain (−1.8) were no better than random. The rule only learns from past gains, so it can't hold a bench boost or triple captain for a double gameweek it doesn't know is coming.

### What changed the model, and how much

Model 8 adds price, underlying stats (xG, xA, bonus points, saves, defensive contributions) and team strength (each team's and next opponent's expected goals for and against) to model 7. Both were compared over 124 weeks, 2023-24 to 2026-27:

| | Model 7 | Model 8 | Difference ± standard error |
|---|---|---|---|
| Prediction error per player (MSE) | 6.172 | 6.114 | −0.059 ± 0.012 |
| Actual points of the 30 highest-predicted players, per player per week | 4.46 | 4.58 | +0.12 ± 0.04 |
| Squad points per week, new squad every week | 61.3 | 61.4 | +0.2 ± 1.1 |
| Squad points per week, FPL rules (2024-25 transfer rules, no chips) | 54.0 | 53.1 | −0.9 ± 1.4 |

Player predictions improved clearly. The effect on team points is within the backtest's noise (see finding 3 below).

Model 9, the current model, adds one feature to model 8: FPL's chance of playing next week, as shown before the deadline (see [Injury flags without look-ahead](#key-technical-details)). Model 8 can't know a player is injured until they miss a match. A simpler fix was compared too: model 8 with each prediction multiplied by the chance of playing. All three over the same 124 weeks, with model 8 as the baseline (`kedro run --pipeline model_comparison`):

| | Model 8 | Model 8 × chance of playing | Model 9 |
|---|---|---|---|
| Prediction error per player (MSE) | 6.110 | 5.881 (−0.229 ± 0.010) | **5.854 (−0.256 ± 0.013)** |
| Actual points of the 30 highest-predicted players, per player per week | 4.55 | **4.72 (+0.17 ± 0.02)** | 4.69 (+0.14 ± 0.04) |
| MSE on flagged players (chance below 100%) | 2.62 | 1.25 (−1.37 ± 0.09) | 1.31 (−1.31 ± 0.08) |
| Bias on flagged players (predicted − actual) | +0.77 | +0.00 | +0.10 |

The gain in MSE is about four times model 7 → 8. Players flagged doubtful scored 1.0 points on average; model 8 predicted 1.61, model 9 1.06. Model 9 has the lowest MSE (−0.027 ± 0.006 below the scaled model), while the scaled model's top 30 is slightly better (+0.03 ± 0.03, not significant). Model 9 was chosen because it's the lower error and the feature is learned rather than hand-applied. Scaling model 9's predictions as well barely changes anything (MSE −0.007, and it over-corrects).

### Planning transfers over several weeks

Transfers were first chosen for next week only. The multi-week planner (see [Key Technical Details](#key-technical-details)) optimises the next *N* weeks at once, banking free transfers where that pays, then makes only this week's transfers. Each strategy was replayed on all five seasons with model 9 under FPL rules without chips, from the same starting squads (`kedro run --pipeline strategy_comparison`):

| | Points (158 weeks) | Points lost to hits | vs one week, per week ± SE |
|---|---|---|---|
| One week | 8,643 | 244 | |
| Plan 2 weeks | 8,680 | 288 | +0.23 ± 0.65 |
| **Plan 3 weeks** | **8,930** | 324 | **+1.82 ± 1.00** |
| Plan 4 weeks | 8,791 | 344 | +0.94 ± 1.09 |

Standard errors are from 5-week blocks (batch means), because squads that diverge stay diverged for weeks. Planning 3 weeks ahead beat one-week planning in 4 of 5 seasons (+39, +41, −7, +169, +45). Planning takes more hits, but they buy more than they cost. The evidence is suggestive rather than conclusive: +1.8 is 1.8 standard errors, and it's the best of three variants, so the true gain is probably smaller. The app plans 3 weeks ahead.

### Findings

1. **Transfer costs change the conclusion.** Rebuilding the squad for free every week makes the model look 100–290 points a season better than it is under FPL's rules, and turns this season's −4 into +109. Any FPL backtest that ignores transfers overstates the model.
2. **Picking the top predictions amplifies over-prediction (the optimiser's curse).** Selecting the maximum of noisy predictions favours players the model happens to over-rate. A one-hot of player names made this much worse: it let the model memorise a fringe player's one big score and captain them the next week. Removing it cut squad over-prediction in both seasons tested. More flexible XGBoost settings had the same effect, so model 8 keeps the heavily regularised ones.
3. **Squad backtests can't tell similar models apart.** Two models' weekly squad scores differ by about 12 points from luck alone. Confirming a 1-point-a-week edge would take around 600 weeks, about 16 seasons. So models are chosen on player-level accuracy, and squad backtests are a check that nothing broke.
4. **Archive data has gaps that look like zeros.** In 2022-23, starts and xG weren't recorded before GW16 and are stored as 0. The loader detects gameweeks where a stat is zero for every player and stores it as missing instead.
5. **A wildcard has to suit this week too.** The first version picked wildcard squads on predicted points per match, to judge long-run strength without blank or double gameweeks distorting it. In 2023-24's GW29, an FA Cup blank, that chose 11 players without a fixture. Wildcard squads now weigh this week and a typical week equally.
6. **Beating the average isn't the same as ranking well.** The average manager finishes around the top 45%, so beating them by 120–240 points a season puts the model in the top 13–30%, not the top 1%.
7. **Injury flags are the biggest single gain, and a simple rule gets most of it.** Multiplying model 8's predictions by FPL's chance of playing removed the bias on flagged players and gave 90% of model 9's gain in MSE. Even so, the squad-level effect is within the backtest's noise: model 9 scored 8,643 over the same five seasons with one-week transfers and no chips, against model 8's 8,671, a difference well inside the ±12 points a week that luck alone produces (finding 3).
8. **Planning ahead probably helps by 1–2 points a week.** One-week transfers react to swings in next week's predictions; planning 3 weeks ahead smooths that and banks transfers for when they matter. It's the largest squad-level gain measured here, but still only 1.8 standard errors (finding 3 applies).

---

## Architecture

```
FPL API (this season)  +  public archive of the same API (2022-23 onwards)
   │
   ▼
Data Engineering (Kedro)
   │  ├── Season-aware SQLite tables: a refresh replaces only this season
   │  ├── Gameweek-by-gameweek player history (parallel requests, timeouts, retries)
   │  ├── Fixtures
   │  └── Injury/suspension flags as shown before each deadline (Wayback Machine snapshots of the API)
   │
   ▼
Feature Engineering (SQL + pandas)
   │  ├── Playing time, form and underlying stats over recent matches
   │  ├── Team and next-opponent strength: xG for and against over 6 gameweeks
   │  ├── FPL's chance of playing next week
   │  └── Price and ownership
   │
   ▼
Model (XGBoost in an sklearn Pipeline, built from config)
   │  └── Walk-forward comparison of model variants, logged to MLflow
   │
   ▼
Team Optimisation (PuLP integer linear programming)
   │  ├── Squad: £100m, 2/5/5/3 positions, 3 per club, best formation, captain
   │  ├── Transfers: free transfers, banking, −4 hits, selling prices
   │  ├── Multi-week planning: one integer program over the next N gameweeks, re-solved weekly
   │  └── Chips: optimal-stopping rule for wildcard, free hit, bench boost, triple captain
   │
   ▼
Estimated rank (sample of managers' public histories → points-to-rank curve)
   │
   ▼
Streamlit App (one page each)
   ├── Next gameweek: recommended team on a pitch
   ├── Seasons: all seasons at a glance, then any season week by week
   ├── Technical: model comparison, calibration, injury flags, transfer planning, MLflow runs
   └── How it works
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Pipeline orchestration | [Kedro](https://kedro.org/) |
| Gradient boosting | XGBoost (sklearn API) |
| Optimisation | [PuLP](https://coin-or.github.io/pulp/) (CBC solver) |
| Experiment tracking | MLflow (local SQLite store by default) |
| Storage | SQLite; the `cloud` Kedro environment writes the raw tables to S3 |
| Data sources | [FPL API](https://fantasy.premierleague.com/api/), [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) archive, [Wayback Machine](https://web.archive.org/) snapshots of the FPL API |
| App | Streamlit + Plotly |

---

## Key Technical Details

**No look-ahead.** Each gameweek's rows predict the next gameweek using only what's known once the current week has finished. Rolling windows reset each season, and team form for week *t* uses matches up to *t* only. Tests check that a backtest never trains on later weeks or seasons.

**Several seasons in one database.** FPL reassigns player and team IDs every season, so every join and window is keyed by season. Players are linked across seasons by FPL's permanent player code. A custom Kedro dataset replaces only the seasons being saved, so refreshing this season never overwrites the past.

**Team strength from player data.** Each team's xG for and against comes from summing players' xG per fixture. Fixture and home/away identify the team, so a player who later changes club isn't counted for the wrong one.

**Optimisation.** Squad selection is an integer linear program with binary variables for squad, starting XI, captain and formation, maximising predicted points for the XI with the captain doubled. The transfer version adds variables for players in and out, a −4 penalty per transfer beyond the free ones, and FPL's selling-price rule.

**Backtest scoring follows FPL's rules.** Automatic substitutions keep a valid formation, and the vice-captain is doubled if the captain doesn't play. Each season uses its own rules: up to 5 banked free transfers from 2024-25 (2 before), and from 2025-26 two of each chip, one per half-season.

**Chip timing as optimal stopping.** Each week the backtest works out what every chip would gain: the captain's predicted points (triple captain), the bench's (bench boost), the best one-week squad over the normal pick (free hit), and, for a wildcard, the gain on a blend of this week's and a typical week's predictions, since its squad is kept. With *k* weeks left in a chip's window, holding it is worth V*k*, where V₁ is the mean gain and V*k* = E[max(gain, V*k*₋₁)] over the gains seen in earlier weeks and seasons. A chip is played when this week's gain beats that value, and chips still unused when a window is about to close are played before it does. Only past gains are used, so future double and blank gameweeks aren't anticipated.

**Injury flags without look-ahead.** FPL's `chance_of_playing_next_round` is only in the live API, and only for now. The `player_availability` pipeline rebuilds it for every past gameweek from Wayback Machine snapshots of `bootstrap-static`: for each gameweek, the last snapshot between the previous deadline and its own, checked to name that gameweek as the next one (184 of 186 gameweeks; snapshots average 6–13 hours before the deadline). Blank chances are filled from the status (available → 100, injured, suspended or gone → 0). `update_tables` adds the upcoming week's flags from the live API, replacing only that gameweek's rows.

**Planning transfers over several weeks.** The multi-week optimiser is one integer program over the next *N* gameweeks: a squad, XI and captain for each week, transfers between them, free transfers banked week to week (up to the season's cap), hits and the bank. It maximises discounted predicted points (each later week weighted 0.85× the one before) minus hits. Only the first week's transfers are made, and it re-plans the next week with fresh predictions. Predictions for later weeks reuse the same model and each player's current form with that week's fixtures swapped in. With *N* = 1 it gives the same answer as the single-week optimiser (a test checks this). Candidates are shortlisted to owned players plus the best 25 and cheapest 5 per position, which keeps a 4-week plan to about 5 seconds.

**Experiment tracking.** `model_comparison`, `strategy_comparison` and `app_data` log to MLflow: settings as parameters, overall and per-season results as metrics, week-by-week results as metric steps, and tables and charts as artifacts. Each also exports its experiment's run history for the app's technical page. Tracking failures are logged, never fatal, so the app's Refresh can't break on a tracking server being down.

**Estimated rank.** FPL publishes each manager's final points and overall rank for every past season. The `manager_ranks` pipeline samples a few hundred managers' public histories (keeping only points and ranks), which maps season points to rank. The model's total is placed on that curve, with weeks it can't predict (GW1) counted at the average score.

---

## Project Structure

```
App/streamlit_app.py              # Streamlit app: reads prebuilt files, does no modelling
.streamlit/config.toml            # App theme
fpl-modelling/
├── conf/base/                    # Kedro catalog (feature SQL), parameters, model configs
├── conf/cloud/                   # S3 storage
├── src/fpl_modelling/
│   ├── FPL_API.py                # FPL API client
│   ├── simulation.py             # Walk-forward backtest: predictions, transfers, chips, scoring
│   ├── tracking.py               # MLflow logging for the comparison pipelines and app builds
│   ├── datasets/                 # Season-aware SQL dataset (replaces whole seasons or single gameweeks)
│   └── pipelines/
│       ├── data_engineering/     # API ingestion, past seasons, injury flags, manager rank sample
│       ├── data_preprocessing/   # Filtering, rolling features, train/test split
│       ├── model_training/
│       ├── model_prediction/
│       ├── model_evaluation/     # Incl. model_comparison: walk-forward player-level accuracy
│       ├── optimisation/         # Squad, transfer and multi-week transfer optimisers
│       ├── strategy_comparison/  # Transfer strategies backtested side by side
│       └── app/                  # Builds the app's data: next pick, backtests, estimated ranks
└── tests/
```

---

## Running the Project

**Prerequisites:** Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/).

Everything runs through Kedro pipelines, from the `fpl-modelling` directory:

```bash
cd fpl-modelling
uv sync
source .venv/bin/activate

# One-off: load finished seasons to train on (list in conf/base/parameters/past_seasons.yml)
kedro run --pipeline load_past_seasons
kedro run --pipeline load_past_seasons --params past_seasons=2025-26   # or just one

# This season's data from the FPL API (also saves this week's injury flags)
kedro run --pipeline update_tables

# One-off, then now and then: past gameweeks' injury flags from Wayback Machine snapshots
# (~5 s a gameweek; cached, so re-runs only fetch new gameweeks)
kedro run --pipeline player_availability

# Points-to-rank data for the estimated finishing ranks (~10 minutes: one request per manager).
# Re-run now and then; without it, this season's rank is as of the last sample.
kedro run --pipeline manager_ranks

# Pick next week's team, replay every season and estimate ranks. Past seasons' backtests
# are cached; rebuild them after changing the model, features or chip logic.
kedro run --pipeline app_data
kedro run --pipeline app_data --params app.rebuild_history=true
kedro run --pipeline app_data --params model_num=7                    # another model

# Technical page: compare model variants on player-level accuracy (~6 minutes per model;
# variants in conf/base/parameters/model_comparison.yml) and transfer strategies
# (conf/base/parameters/strategy_comparison.yml; past seasons cached)
kedro run --pipeline model_comparison
kedro run --pipeline strategy_comparison

# Browse the MLflow runs these log (and app_data builds)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Launch the app (from the repo root)
cd .. && streamlit run App/streamlit_app.py
```

The app's sidebar **Refresh** button runs `update_tables` and `app_data`. Set `KEDRO_DISABLE_TELEMETRY=1` to skip Kedro's telemetry prompt. MLflow runs go to a local SQLite store (`fpl-modelling/mlflow.db`); to use a tracking server, pass `--params tracking.uri=<server URL>`.

---

## Future Work

- **Recommend transfers from your own team.** The transfer optimiser already powers the backtest.
- **Plan chips around known fixtures.** Double and blank gameweeks are usually announced weeks ahead, and the multi-week planner already sees them. Putting chips into the same plan would let it save a bench boost for a known double gameweek.
- **Injury news text and return dates.** The model uses the chance of playing next week only. The news text often gives an expected return date, which would help predictions further ahead and the planner's later weeks.
- **Better predictions for later weeks.** The planner predicts weeks 2–3 with this week's form and those weeks' fixtures. A model trained to predict 2 and 3 weeks ahead directly would be more accurate.
