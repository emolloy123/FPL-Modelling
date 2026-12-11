"""Nodes for the ``app_data`` pipeline: the files the Streamlit app reads.

The app does no modelling itself. These nodes pick next gameweek's team,
backtest the model over every season loaded, and save the results to
``data/08_reporting/app/`` (see ``conf/base/catalog/app.yml``).

Past-season backtests don't change once a season is over, so they're cached
per season and model in ``app.history_dir``. Run with
``--params app.rebuild_history=true`` after changing features, the model's
settings or the chip logic.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_modelling.FPL_API import FPLClient
from fpl_modelling.simulation import (
    FIRST_GW,
    FIRST_GW_WITHOUT_HISTORY,
    LAST_GW,
    Strategy,
    _squad_frame,
    backtest,
    chip_history,
    pick_team,
)

logger = logging.getLogger(__name__)

# Bump when the backtest's output changes, so old caches aren't reused.
CACHE_VERSION = "v6"


def app_strategies(app: dict) -> dict[str, Strategy]:
    """The three ways the app scores each season, with transfers planned over ``app.transfer_horizon`` weeks."""
    horizon, decay = int(app.get("transfer_horizon", 1)), float(app.get("transfer_decay", 1.0))
    return {
        "chips": Strategy(chips=True, horizon=horizon, decay=decay),
        "transfers": Strategy(horizon=horizon, decay=decay),
        "free_rebuild": Strategy(transfers=False),
    }


def _cache_key(app: dict) -> str:
    horizon = int(app.get("transfer_horizon", 1))
    return CACHE_VERSION if horizon == 1 else f"{CACHE_VERSION}_plan{horizon}_{float(app.get('transfer_decay', 1.0)):g}"


def get_events() -> tuple[pd.DataFrame, int]:
    """Gameweek deadlines, status and average/highest scores from the FPL API, and the number of managers."""
    metadata = FPLClient().get_metadata()
    events = pd.DataFrame(metadata["events"]).set_index("id")[
        ["deadline_time", "finished", "is_current", "is_next", "average_entry_score", "highest_score"]
    ]
    return events, int(metadata["total_players"])


def player_info(players: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """Display details (short name, team, availability) for the latest season's players."""
    players, teams = players.reset_index(), teams.reset_index()
    season = players["season"].max()
    players = players[players["season"] == season]
    teams = teams[teams["season"] == season][["team_id", "short_name"]]
    return players.merge(teams, on="team_id", how="left")[
        ["player_id", "web_name", "short_name", "status", "chance_of_playing_next_round", "news"]
    ].rename(columns={"short_name": "team_short", "chance_of_playing_next_round": "chance_of_playing"})


def pick_next_team(phm: pd.DataFrame, events: pd.DataFrame, info: pd.DataFrame, parameters: dict):
    """The best squad from scratch for the next gameweek, and a summary of it."""
    model_num = parameters["model_num"]
    season = phm["season"].max()
    next_gw = int(events.index[events["is_next"]][0])
    logger.info("Picking team for %s GW%d with model %d", season, next_gw, model_num)

    result, preds = pick_team(phm, parameters, model_num, next_gw - 1, season)
    squad = _squad_frame(result, preds).merge(info, on="player_id", how="left")
    squad = squad.sort_values(["is_starter", "predicted_points"], ascending=[False, False])
    summary = {
        "formation": result["formation"],
        "captain": squad.loc[squad["is_captain"], "player_name"].iloc[0],
        "vice_captain": squad.loc[squad["is_vice_captain"], "player_name"].iloc[0],
        "predicted_points": float(result["expected_points"]),
        "squad_cost": float(result["total_cost"]),
    }
    return squad, summary


def _flag(value) -> bool:
    """A boolean parameter, also accepting strings like "true" from the command line."""
    return value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "yes")


def _past_season_backtest(phm, team_fixtures, parameters, model_num, season, rebuild, history_dir, past_chip_gains):
    """Backtest a finished season, cached because it can't change.

    Average and highest manager scores aren't part of the cache: they come from
    ``season_average_points`` and ``season_highest_points`` on every run, so
    correcting one doesn't need a rebuild.
    """
    paths = {k: history_dir / f"{season}_model{model_num}_{_cache_key(parameters['app'])}_{k}.parquet"
             for k in ("gameweeks", "picks", "players")}
    if not rebuild and all(p.exists() for p in paths.values()):
        logger.info("Using cached backtest for %s (model %d)", season, model_num)
        frames = tuple(pd.read_parquet(p) for p in paths.values())
    else:
        last_gw = int(phm.loc[phm["season"] == season, "round"].max())
        first_gw = FIRST_GW if (phm["season"] < season).any() else FIRST_GW_WITHOUT_HISTORY
        frames = backtest(phm, parameters, model_num, season, range(first_gw, last_gw + 1), {},
                          strategies=app_strategies(parameters["app"]), past_chip_gains=past_chip_gains,
                          team_fixtures=team_fixtures)
        history_dir.mkdir(parents=True, exist_ok=True)
        for df, path in zip(frames, paths.values()):
            df.to_parquet(path, index=False)

    def by_gw(key):
        values = {int(gw): pts for gw, pts in parameters.get(key, {}).get(season, {}).items()}
        return frames[0]["gameweek"].map(values).astype(float)

    gws = frames[0].assign(average_manager_points=by_gw("season_average_points"),
                           highest_points=by_gw("season_highest_points"))
    return (gws, *frames[1:])


def run_backtests(phm: pd.DataFrame, team_fixtures: pd.DataFrame, events: pd.DataFrame, parameters: dict):
    """Backtest every season loaded, oldest first, plus the current season so far.

    Seasons run in order because chip timing is judged against the chip gains
    seen in earlier seasons. Returns gameweek, pick and player frames.
    """
    model_num = parameters["model_num"]
    app = parameters["app"]
    rebuild, history_dir = _flag(app["rebuild_history"]), Path(app["history_dir"])
    season = phm["season"].max()

    frames = []
    for past in sorted(s for s in phm["season"].unique() if s < season):
        earlier = chip_history(pd.concat([f[0] for f in frames])) if frames else None
        frames.append(_past_season_backtest(phm, team_fixtures, parameters, model_num, past, rebuild, history_dir,
                                            earlier))

    last_finished_gw = int(events.index[events["finished"]].max())
    current_averages = {gw: (r.average_entry_score, r.highest_score) for gw, r in events.iterrows()}
    earlier = chip_history(pd.concat([f[0] for f in frames])) if frames else None
    frames.append(backtest(phm, parameters, model_num, season, range(FIRST_GW, last_finished_gw + 1),
                           current_averages, strategies=app_strategies(app), past_chip_gains=earlier,
                           team_fixtures=team_fixtures))
    return tuple(pd.concat(parts, ignore_index=True) for parts in zip(*frames))


def build_meta(phm: pd.DataFrame, events: pd.DataFrame, next_pick: dict, parameters: dict) -> dict:
    """What the app shows about the build: season, gameweeks, model and the next pick's summary."""
    season = phm["season"].max()
    next_gw = int(events.index[events["is_next"]][0])
    return {
        "season": season,
        "training_seasons": sorted(phm["season"].unique().tolist()),
        "next_gameweek": next_gw,
        "deadline": events.loc[next_gw, "deadline_time"],
        "last_finished_gameweek": int(events.index[events["finished"]].max()),
        "data_includes_unfinished_gameweek": not bool(events.loc[next_gw - 1, "finished"]),
        "model_num": int(parameters["model_num"]),
        "features": _model_features(parameters),
        "transfer_horizon": int(parameters["app"].get("transfer_horizon", 1)),
        "tracking_ui_url": (parameters.get("tracking") or {}).get("ui_url"),
        "tracking_uri": (parameters.get("tracking") or {}).get("uri"),
        **next_pick,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _model_features(parameters: dict) -> list[str]:
    features = parameters["model_config"][int(parameters["model_num"])]["features"]
    return features["num_features"] + features["cat_features"]


def rank_at(points: float, samples: pd.DataFrame) -> float:
    """Overall rank for a points total, interpolated (on log rank) between sampled managers."""
    curve = samples.groupby("total_points")["overall_rank"].median().sort_index()
    return float(np.exp(np.interp(points, curve.index, np.log(curve.to_numpy()))))


def estimate_ranks(gameweeks: pd.DataFrame, samples: pd.DataFrame, events: pd.DataFrame,
                   total_players_now: int, parameters: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Where each strategy's season total would have ranked among all FPL managers.

    The backtest can't pick a team for some weeks: GW1 always (nothing to
    predict from), GW2 of the earliest season, and 2022-23's GW8 (after the
    postponed GW7). Those count at the average manager's score. The rank is
    interpolated from ``samples`` (``manager_ranks`` pipeline) at the last
    gameweek compared: the final one for past seasons, the latest finished one
    this season (or the latest the sample covers). ``rank_best``/``rank_worst`` are the ranks one standard
    deviation of luck either side, taking the season total's spread as the
    weekly spread of the margin over the average manager times the square root
    of the weeks (treating weeks as independent).

    Also returns each season's points-to-percentile curve, for plotting.
    """
    current = gameweeks["season"].max()
    last_finished = int(events.index[events["finished"]].max())
    rows, curves = [], {}
    for (season, strategy), g in gameweeks.groupby(["season", "strategy"]):
        if season == current:
            # The sample may predate the latest gameweek (re-run manager_ranks to
            # catch up); then compare as of the last gameweek it covers.
            sampled = samples.loc[samples["season"] == season, "gameweek"]
            last_gw = int(min(last_finished, sampled.max())) if len(sampled) else last_finished
            total_players = total_players_now
            averages = events["average_entry_score"].to_dict()
        else:
            last_gw = LAST_GW
            total_players = parameters["season_total_players"].get(season)
            averages = {int(gw): pts for gw, pts in parameters["season_average_points"].get(season, {}).items()}
        curve = samples[(samples["season"] == season) & (samples["gameweek"] == last_gw)]
        if total_players is None or len(curve) < 20:
            logger.warning("Not enough rank data for %s GW%d (%d samples): skipping its rank", season, last_gw, len(curve))
            continue

        g = g[g["gameweek"] <= last_gw]
        filled = [gw for gw in range(1, last_gw + 1) if gw not in set(g["gameweek"]) and gw in averages]
        total = float(g["model_points"].sum() + sum(averages[gw] for gw in filled))
        margin = (g["model_points"] - g["average_manager_points"]).dropna()
        spread = float(margin.std() * np.sqrt(len(g)))
        rank = rank_at(total, curve)
        curves[season] = (curve.groupby("total_points", as_index=False)["overall_rank"].median()
                          .assign(season=season, gameweek=last_gw,
                                  percentile=lambda d: 100 * d["overall_rank"] / total_players))
        rows.append({
            "season": season,
            "strategy": strategy,
            "gameweek": last_gw,
            "final": season != current,
            "model_total": total,
            "filled_gameweeks": filled,
            "rank": rank,
            "percentile": 100 * rank / total_players,
            "rank_best": rank_at(total + spread, curve),
            "rank_worst": rank_at(total - spread, curve),
            "points_spread": spread,
            "total_players": total_players,
            "samples": len(curve),
            "beyond_samples": total > curve["total_points"].max(),
        })
    return pd.DataFrame(rows), pd.concat(curves.values(), ignore_index=True)
