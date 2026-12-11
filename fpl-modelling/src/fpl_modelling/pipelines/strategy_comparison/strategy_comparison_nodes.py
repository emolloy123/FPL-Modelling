"""Nodes for the ``strategy_comparison`` pipeline: backtest transfer strategies side by side.

Every strategy picks from the same weekly predictions under FPL's rules
(``simulation.backtest``), so the only difference between them is how
transfers are chosen, e.g. one week at a time or planned over several.
Each season starts from the same squad.

Weekly differences between strategies are autocorrelated (a squad that
diverges stays diverged for weeks), so standard errors use batch means:
the mean difference over consecutive blocks of ``block_weeks`` weeks within
a season, treated as independent.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_modelling.simulation import FIRST_GW, FIRST_GW_WITHOUT_HISTORY, Strategy, backtest

logger = logging.getLogger(__name__)

CACHE_VERSION = "v1"


def _last_finished_gw(team_fixtures: pd.DataFrame, season: str) -> int:
    """The last gameweek of ``season`` whose matches have all finished."""
    fx = team_fixtures[team_fixtures["season"] == season]
    done = fx.groupby("gameweek")["finished"].all()
    unfinished = done.index[~done]
    return int(done.index.max() if unfinished.empty else unfinished.min() - 1)


def run_strategy_backtests(phm: pd.DataFrame, team_fixtures: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Gameweek rows (``simulation.backtest``) for every strategy in ``parameters["strategy_comparison"]``.

    Finished seasons are cached in ``cache_dir`` under a key of the model and
    strategy settings, so changing either reruns them.
    """
    settings = parameters["strategy_comparison"]
    model_num = int(settings.get("model_num") or parameters["model_num"])
    strategies = {name: Strategy(**cfg) for name, cfg in settings["strategies"].items()}
    key = hashlib.md5(json.dumps([CACHE_VERSION, model_num, settings["strategies"]], sort_keys=True)
                      .encode()).hexdigest()[:8]
    cache = Path(settings["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    current = phm["season"].max()

    frames = []
    for season in settings["seasons"]:
        path = cache / f"{season}_model{model_num}_{key}.parquet"
        if season < current and path.exists():
            logger.info("Using cached strategy backtest for %s", season)
            frames.append(pd.read_parquet(path))
            continue
        first = FIRST_GW if (phm["season"] < season).any() else FIRST_GW_WITHOUT_HISTORY
        last = _last_finished_gw(team_fixtures, season)
        gameweeks, _, _ = backtest(phm, parameters, model_num, season, range(first, last + 1), {},
                                   strategies=strategies, team_fixtures=team_fixtures)
        if season < current:
            gameweeks.to_parquet(path, index=False)
        frames.append(gameweeks)
    return pd.concat(frames, ignore_index=True)


def _batch_means_se(diff: pd.Series, seasons: pd.Series, block_weeks: int) -> float:
    """Standard error of the mean weekly difference from block means within seasons."""
    blocks = []
    for _, d in diff.groupby(seasons):
        d = d.to_numpy()
        blocks += [d[i:i + block_weeks].mean() for i in range(0, len(d) - block_weeks + 1, block_weeks)]
    return float(np.std(blocks, ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else np.nan


def summarise_strategies(gameweeks: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Per strategy and season (and overall): points, hits, transfers and the difference from the baseline.

    ``points_diff_per_week`` is the mean weekly points difference from the
    baseline, with a batch-means standard error (``points_diff_se``).
    """
    settings = parameters["strategy_comparison"]
    baseline, block = settings["baseline"], int(settings.get("block_weeks", 5))
    wide = gameweeks.pivot_table(index=["season", "gameweek"], columns="strategy", values="model_points")
    rows = []
    for name, group in gameweeks.groupby("strategy", sort=False):
        group = group.set_index(["season", "gameweek"])
        diff = (wide[name] - wide[baseline]).reindex(group.index)
        for scope in ["all"] + sorted(group.index.get_level_values(0).unique()):
            idx = group.index if scope == "all" else group.index[group.index.get_level_values(0) == scope]
            d = diff.loc[idx].sort_index()
            rows.append({
                "strategy": name,
                "scope": scope,
                "weeks": len(idx),
                "points": int(group.loc[idx, "model_points"].sum()),
                "points_per_week": float(group.loc[idx, "model_points"].mean()),
                "transfers": int(group.loc[idx, "transfers"].sum()),
                "hit_points": int(group.loc[idx, "hit_points"].sum()),
                "points_diff": float(d.sum()),
                "points_diff_per_week": float(d.mean()),
                "points_diff_se": _batch_means_se(d, d.index.get_level_values(0).to_series(index=d.index), block)
                if name != baseline else np.nan,
                "weeks_ahead": int((d > 0).sum()),
                "weeks_behind": int((d < 0).sum()),
            })
    summary = pd.DataFrame(rows)
    for _, r in summary[summary["scope"] == "all"].iterrows():
        logger.info("%-12s %5d pts over %d weeks, %3d transfers, -%d in hits, vs %s %+.2f ± %.2f per week",
                    r["strategy"], r["points"], r["weeks"], r["transfers"], r["hit_points"], baseline,
                    r["points_diff_per_week"], r["points_diff_se"])
    return summary
