"""Build the files the Streamlit app reads.

The app itself does no modelling: this module refreshes the data, picks next
gameweek's team, backtests the model over the season so far, and writes the
results to ``data/08_reporting/app/``.

Run from the ``fpl-modelling`` directory::

    python -m fpl_modelling.app_data              # use the data already in SQLite
    python -m fpl_modelling.app_data --refresh    # pull fresh data from the FPL API first
    python -m fpl_modelling.app_data --model 5    # override model_num from parameters
    python -m fpl_modelling.app_data --rebuild-history   # redo past-season backtests

Past-season backtests don't change once a season is over, so they're cached
per season and model in ``data/08_reporting/app/history/``. Use
``--rebuild-history`` after changing features or the model's settings.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from sklearn.base import clone

from fpl_modelling.FPL_API import FPLClient
from fpl_modelling.ModelConfig import load_model_config
from fpl_modelling.pipelines.data_preprocessing.data_processing_nodes import (
    eng_rolling_avg_features,
    filter_players_training_data,
    train_test_split_by_gw,
)
from fpl_modelling.pipelines.optimisation.TeamOptimizer import TeamOptimizer
from fpl_modelling.pipelines.optimisation.TransferOptimizer import TransferOptimizer

logger = logging.getLogger(__name__)

PROJECT_PATH = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_PATH / "data" / "08_reporting" / "app"

HISTORY_DIR = OUTPUT_DIR / "history"

# First target gameweek for backtests. With an earlier season to train on, a
# season can be backtested from GW2; the earliest season loaded has only its
# own weeks, so it waits for some history to build up.
FIRST_GW = 2
FIRST_GW_WITHOUT_HISTORY = 5

MIN_STARTERS = {"Goalkeeper": 1, "Defender": 3, "Midfielder": 2, "Forward": 1}


# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------

def predict_week(phm: pd.DataFrame, params: dict, model_num: int, feature_gw: int, season: str) -> pd.DataFrame:
    """Train on everything up to ``feature_gw`` of ``season`` and predict the week after, per player.

    ``phm`` holds every season (``players_hist_merged_all``). Training uses all
    earlier seasons plus ``season`` up to ``feature_gw``; nothing from the target
    week or any later season is visible. Players whose team has no fixture next
    week are kept (so a squad that owns them can be scored) with 0 predicted
    points; ``fixtures`` says how many games each player has.
    """
    model_config = params["model_config"]
    visible = phm[(phm["season"] < season) | ((phm["season"] == season) & (phm["round"] <= feature_gw))]
    df = filter_players_training_data(visible, model_config, model_num)
    df = eng_rolling_avg_features(df, params["rolling_features"])
    X_train, y_train, X_test, _, df_test, _ = train_test_split_by_gw(
        model_num, df, model_config, feature_gw, season=season
    )

    pipeline, _ = load_model_config(model_config, model_num)
    model = clone(pipeline).fit(X_train, y_train)
    df_test = df_test.assign(predicted_next_round_points=model.predict(X_test))
    df_test.loc[df_test["next_week_fixture_count"] == 0, "predicted_next_round_points"] = 0.0

    return (
        df_test.groupby(["player_id", "player_name"], as_index=False)
        .agg(
            predicted_points=("predicted_next_round_points", "sum"),
            position=("position_name", "first"),
            team=("players_team", "first"),
            team_id=("team_id", "first"),
            opponent=("next_week_opponent_team_name", "first"),
            is_home=("next_week_is_home", "first"),
            fixtures=("next_week_fixture_count", "first"),
            price=("transfer_cost", "first"),
        )
    )


def _optimiser_frame(preds: pd.DataFrame) -> pd.DataFrame:
    return preds.rename(columns={"price": "transfer_cost", "position": "position_name"})


def best_squad(preds: pd.DataFrame, budget: float = 100.0) -> dict:
    """The best 15 from scratch among players with a fixture, keyed by ``player_id``."""
    playing = _optimiser_frame(preds[preds["fixtures"] > 0])
    result = TeamOptimizer(playing, kpi_col="predicted_points", key_col="player_id").solve(
        budget=budget, print_sol=False
    )
    if result is None:
        raise RuntimeError(f"No valid squad from {len(playing)} players with a fixture")
    return result


def pick_team(phm: pd.DataFrame, params: dict, model_num: int, feature_gw: int, season: str):
    """Pick the best squad from scratch for the week after ``feature_gw``.

    Returns the optimiser result (players identified by ``player_id``) and the
    per-player predictions for players with a fixture.
    """
    preds = predict_week(phm, params, model_num, feature_gw, season)
    return best_squad(preds), preds[preds["fixtures"] > 0]


# --------------------------------------------------------------------------
# Transfers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TransferRules:
    """FPL's transfer rules (2024-25 onwards), without chips."""
    budget: float = 100.0
    free_per_week: int = 1
    max_banked: int = 5
    hit: int = 4             # points lost per transfer beyond the free ones
    max_transfers: int = 15
    horizon: float = 1.0     # weeks a transfer's predicted gain is assumed to last


@dataclass
class SquadState:
    """A manager's squad between gameweeks: what they own, paid, and have in the bank."""
    owned: pd.DataFrame      # player_id, player_name, position, team_id, purchase_price, price
    bank: float
    free_transfers: int


def make_transfers(state: SquadState | None, preds: pd.DataFrame, rules: TransferRules):
    """Choose this week's transfers, starting XI and captain.

    With no ``state`` (the first week) the squad is picked from scratch for
    free. Otherwise the solver maximises predicted points minus
    ``rules.hit / rules.horizon`` per transfer beyond the free ones: with a
    horizon of 3, a transfer is worth a hit if it gains over 4 points across
    three weeks. Points actually deducted are always ``rules.hit`` per extra
    transfer. Returns the optimiser result (with ``hit_points``, ``transfers``
    and ``transferred_in``/``transferred_out``), the candidates it chose from,
    and the state for next week.
    """
    if state is None:
        result = best_squad(preds, rules.budget)
        squad = preds[preds["player_id"].isin(result["squad"])]
        owned = squad[["player_id", "player_name", "position", "team_id", "price"]].assign(
            purchase_price=squad["price"]
        )
        result.update(transfers=0, hit_points=0, transferred_in=[], transferred_out=[])
        new_state = SquadState(owned, round(rules.budget - result["total_cost"], 1), rules.free_per_week)
        return result, preds, new_state

    # Owned players with no row this week (e.g. they've left the league) stay
    # in the squad on 0 points at their last known price until sold.
    gone = state.owned[~state.owned["player_id"].isin(preds["player_id"])]
    candidates = pd.concat(
        [preds, gone[["player_id", "player_name", "position", "team_id", "price"]].assign(predicted_points=0.0, fixtures=0)],
        ignore_index=True,
    )
    current = state.owned[["player_id", "purchase_price"]].merge(
        candidates[["player_id", "price"]], on="player_id"
    ).rename(columns={"price": "now_cost"})

    optimiser = TransferOptimizer(_optimiser_frame(candidates), current, kpi_col="predicted_points", key_col="player_id")
    result = optimiser.solve_transfers(
        budget=state.bank,
        free_transfers=state.free_transfers,
        max_transfers=rules.max_transfers,
        points_penalty_per_transfer=rules.hit / rules.horizon,
    )
    if result is None:
        raise RuntimeError("Transfer optimisation failed")

    n = result["num_transfers"]
    extra = max(0, n - state.free_transfers)
    result.update(transfers=n, hit_points=extra * rules.hit, total_cost=None)

    kept = state.owned[~state.owned["player_id"].isin(result["transferred_out"])]
    bought = candidates[candidates["player_id"].isin(result["transferred_in"])]
    owned = pd.concat([
        kept.drop(columns="price").merge(candidates[["player_id", "price"]], on="player_id"),
        bought[["player_id", "player_name", "position", "team_id", "price"]].assign(purchase_price=bought["price"]),
    ], ignore_index=True)
    bank = round(state.bank - result["net_spent"], 1)
    free = min(rules.max_banked, max(state.free_transfers - n, 0) + rules.free_per_week)
    result["total_cost"] = float(owned["price"].sum())
    return result, candidates, SquadState(owned, bank, free)


def score_pick(squad: pd.DataFrame, captain, vice_captain, key: str = "player_name") -> pd.DataFrame:
    """Score a squad against actual results using FPL's automatic-substitution rules.

    ``squad`` has one row per player with columns ``player_name``, ``position``,
    ``is_starter``, ``predicted_points``, ``actual_points`` and ``actual_minutes``.
    Returns ``squad`` with ``counted`` (the player's points count) and
    ``multiplier`` (2 for whoever ends up as captain) columns added.

    Substitution rules: a starter with 0 minutes is replaced by the first bench
    player (bench ordered by predicted points) who played and keeps the
    formation valid. A goalkeeper can only be replaced by the bench
    goalkeeper. The captain's points are doubled; if the captain didn't play,
    the vice-captain's are. ``captain`` and ``vice_captain`` are values of the
    ``key`` column.
    """
    squad = squad.copy()
    squad["counted"] = squad["is_starter"]
    played = squad["actual_minutes"] > 0

    bench = squad[~squad["is_starter"] & played].sort_values("predicted_points", ascending=False)
    used = set()

    for idx in squad.index[squad["is_starter"] & ~played]:
        pos = squad.at[idx, "position"]
        for b_idx, b in bench.iterrows():
            if b_idx in used:
                continue
            if (pos == "Goalkeeper") != (b["position"] == "Goalkeeper"):
                continue
            trial = squad["counted"].copy()
            trial[idx], trial[b_idx] = False, True
            counts = squad.loc[trial, "position"].value_counts()
            if all(counts.get(p, 0) >= n for p, n in MIN_STARTERS.items()):
                squad["counted"] = trial
                used.add(b_idx)
                break

    squad["multiplier"] = squad["counted"].astype(int)
    for name in (captain, vice_captain):
        row = squad[key] == name
        if (played & row).any():
            squad.loc[row, "multiplier"] = 2
            break
    return squad


def _squad_frame(result: dict, predictions: pd.DataFrame) -> pd.DataFrame:
    squad = predictions[predictions["player_id"].isin(result["squad"])].copy()
    squad["is_starter"] = squad["player_id"].isin(result["starters"])
    squad["is_captain"] = squad["player_id"] == result["captain"]
    squad["is_vice_captain"] = squad["player_id"] == result["vice_captain"]
    squad["transferred_in"] = squad["player_id"].isin(result.get("transferred_in", []))
    return squad


def _actuals(phm: pd.DataFrame, season: str, gw: int) -> pd.DataFrame:
    """Points and minutes per player in gameweek ``gw`` of ``season`` (one row per player per gameweek)."""
    rows = phm[(phm["season"] == season) & (phm["round"] == gw)]
    return rows[["player_id", "round_points", "round_minutes"]].rename(
        columns={"round_points": "actual_points", "round_minutes": "actual_minutes"}
    )


STRATEGIES = {
    # name -> transfer rules (None = pick a new squad from scratch every week)
    "transfers": TransferRules(),
    "free_rebuild": None,
}


def backtest(phm: pd.DataFrame, params: dict, model_num: int, season: str,
             target_gws: range, averages: dict[int, tuple[float, float]],
             strategies: dict[str, TransferRules | None] = STRATEGIES):
    """Walk forward through ``season``: for each target gameweek, train only on earlier data.

    The model is trained once per week and each strategy picks from the same
    predictions. ``"transfers"`` plays the season as a manager would: a free
    squad in the first week, then FPL's transfer rules (see ``TransferRules``),
    with hits deducted from the points. ``"free_rebuild"`` picks the best squad
    from scratch every week, ignoring transfers. ``averages`` maps gameweek ->
    (average manager score, highest score); missing gameweeks get NaN. Rows in
    the returned frames carry a ``strategy`` column.
    """
    gw_rows, pick_rows, player_rows = [], [], []
    states = dict.fromkeys(strategies)

    for target_gw in target_gws:
        # Skip a gameweek with no matches (2022-23 GW7 was postponed entirely),
        # and the one after it: there's no previous week's data to predict from.
        latest = phm[(phm["season"] == season) & (phm["round"] == target_gw - 1)]
        if not (latest["next_week_fixture_count"] > 0).any():
            logger.info("Skipping %s GW%d: no matches that week or the week before", season, target_gw)
            continue
        logger.info("Backtesting %s GW%d", season, target_gw)
        preds = predict_week(phm, params, model_num, target_gw - 1, season)
        preds = preds.merge(_actuals(phm, season, target_gw), on="player_id", how="left")
        preds[["actual_points", "actual_minutes"]] = preds[["actual_points", "actual_minutes"]].fillna(0)
        player_rows.append(preds[preds["fixtures"] > 0].assign(season=season, gameweek=target_gw))
        avg, highest = averages.get(target_gw, (np.nan, np.nan))
        mae = float(np.mean(np.abs(preds.loc[preds["fixtures"] > 0, "predicted_points"]
                                   - preds.loc[preds["fixtures"] > 0, "actual_points"])))

        for name, rules in strategies.items():
            if rules is None:
                result, candidates = best_squad(preds), preds
                result.update(transfers=np.nan, hit_points=0)
            else:
                result, candidates, states[name] = make_transfers(states[name], preds, rules)
                # owned players who've left the league have no row, so no points
                candidates = candidates.fillna({"actual_points": 0, "actual_minutes": 0})

            squad = score_pick(_squad_frame(result, candidates), result["captain"], result["vice_captain"], key="player_id")
            pick_rows.append(squad.assign(season=season, gameweek=target_gw, strategy=name))
            gross = int((squad["actual_points"] * squad["multiplier"]).sum())
            gw_rows.append({
                "season": season,
                "gameweek": target_gw,
                "strategy": name,
                "model_points": gross - result["hit_points"],
                "model_predicted_points": float(result["expected_points"]) - result["hit_points"],
                "average_manager_points": avg,
                "highest_points": highest,
                "player_mae": mae,
                "captain": squad.loc[squad["is_captain"], "player_name"].iloc[0],
                "captain_points": int(squad.loc[squad["is_captain"], "actual_points"].sum()),
                "transfers": result["transfers"],
                "hit_points": result["hit_points"],
                "free_transfers_next": states[name].free_transfers if rules else np.nan,
                "bank": states[name].bank if rules else np.nan,
                "squad_cost": float(result["total_cost"]),
                "formation": result["formation"],
            })

    return pd.DataFrame(gw_rows), pd.concat(pick_rows), pd.concat(player_rows)


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def _events() -> pd.DataFrame:
    events = pd.DataFrame(FPLClient().get_metadata()["events"])
    return events.set_index("id")[
        ["deadline_time", "finished", "is_current", "is_next", "average_entry_score", "highest_score"]
    ]


def _player_info(catalog) -> pd.DataFrame:
    players = catalog.load("players").reset_index()
    teams = catalog.load("teams").reset_index()
    season = players["season"].max()
    players = players[players["season"] == season]
    teams = teams[teams["season"] == season][["team_id", "short_name"]]
    return players.merge(teams, on="team_id", how="left")[
        ["player_id", "web_name", "short_name", "status", "chance_of_playing_next_round", "news"]
    ].rename(columns={"short_name": "team_short", "chance_of_playing_next_round": "chance_of_playing"})


def _past_season_backtest(phm, params, model_num, season, rebuild):
    """Backtest a finished season, cached because it can't change."""
    paths = {k: HISTORY_DIR / f"{season}_model{model_num}_v3_{k}.parquet" for k in ("gameweeks", "picks", "players")}
    if not rebuild and all(p.exists() for p in paths.values()):
        logger.info("Using cached backtest for %s (model %d)", season, model_num)
        return tuple(pd.read_parquet(p) for p in paths.values())

    averages = {
        int(gw): (pts, np.nan)
        for gw, pts in params.get("season_average_points", {}).get(season, {}).items()
    }
    last_gw = int(phm.loc[phm["season"] == season, "round"].max())
    first_gw = FIRST_GW if (phm["season"] < season).any() else FIRST_GW_WITHOUT_HISTORY
    frames = backtest(phm, params, model_num, season, range(first_gw, last_gw + 1), averages)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    for df, path in zip(frames, paths.values()):
        df.to_parquet(path, index=False)
    return frames


def build(model_num: int | None = None, refresh: bool = False, rebuild_history: bool = False) -> Path:
    bootstrap_project(PROJECT_PATH)

    if refresh:
        logger.info("Refreshing data from the FPL API")
        with KedroSession.create(project_path=PROJECT_PATH) as session:
            session.run(pipeline_name="update_tables")

    with KedroSession.create(project_path=PROJECT_PATH) as session:
        context = session.load_context()
        catalog, params = context.catalog, context.params
        phm = catalog.load("players_hist_merged_all")
        info = _player_info(catalog)

    model_num = model_num or params["model_num"]
    season = phm["season"].max()
    past_seasons = sorted(s for s in phm["season"].unique() if s < season)

    events = _events()
    next_gw = int(events.index[events["is_next"]][0])
    last_finished_gw = int(events.index[events["finished"]].max())
    feature_gw = next_gw - 1
    current_in_progress = not bool(events.loc[feature_gw, "finished"])

    logger.info("Picking team for GW%d with model %d (training seasons: %s)",
                next_gw, model_num, ", ".join(past_seasons + [season]))
    result, preds = pick_team(phm, params, model_num, feature_gw, season)
    squad = _squad_frame(result, preds).merge(info, on="player_id", how="left")
    squad = squad.sort_values(["is_starter", "predicted_points"], ascending=[False, False])

    current_averages = {gw: (r.average_entry_score, r.highest_score) for gw, r in events.iterrows()}
    frames = [backtest(phm, params, model_num, season,
                       range(FIRST_GW, last_finished_gw + 1), current_averages)]
    frames += [_past_season_backtest(phm, params, model_num, s, rebuild_history) for s in past_seasons]
    gw_df, picks_df, players_df = (pd.concat(parts, ignore_index=True) for parts in zip(*frames))

    meta = {
        "season": season,
        "training_seasons": past_seasons + [season],
        "next_gameweek": next_gw,
        "deadline": events.loc[next_gw, "deadline_time"],
        "last_finished_gameweek": last_finished_gw,
        "data_includes_unfinished_gameweek": current_in_progress,
        "model_num": int(model_num),
        "formation": result["formation"],
        "captain": squad.loc[squad["is_captain"], "player_name"].iloc[0],
        "vice_captain": squad.loc[squad["is_vice_captain"], "player_name"].iloc[0],
        "predicted_points": float(result["expected_points"]),
        "squad_cost": float(result["total_cost"]),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    squad.to_parquet(OUTPUT_DIR / "next_pick.parquet", index=False)
    gw_df.to_parquet(OUTPUT_DIR / "backtest_gameweeks.parquet", index=False)
    picks_df.to_parquet(OUTPUT_DIR / "backtest_picks.parquet", index=False)
    players_df.to_parquet(OUTPUT_DIR / "backtest_players.parquet", index=False)
    (OUTPUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("Wrote app data to %s", OUTPUT_DIR)
    return OUTPUT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="pull fresh data from the FPL API first")
    parser.add_argument("--model", type=int, help="model_num to use (default: from parameters)")
    parser.add_argument("--rebuild-history", action="store_true", help="redo cached past-season backtests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build(model_num=args.model, refresh=args.refresh, rebuild_history=args.rebuild_history)


if __name__ == "__main__":
    main()
