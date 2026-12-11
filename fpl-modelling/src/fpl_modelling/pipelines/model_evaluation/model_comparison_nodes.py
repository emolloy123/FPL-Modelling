"""Nodes for the ``model_comparison`` pipeline: walk-forward accuracy of model variants on players.

Squad backtests are too noisy to tell similar models apart (the weekly
difference in squad points between two models has an SD of 12-15 points), so
models are compared on every player with a fixture, week by week:

- ``mse``: mean squared error of predicted points;
- ``top30_actual``: mean actual points of the 30 players predicted highest,
  which is what the team picker relies on;
- the same on flagged players (chance of playing below 100).

Each target week is predicted by a model trained only on earlier rows, exactly
as in the backtests. Differences from the baseline variant are paired by week,
with standard errors over weeks.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import clone

from fpl_modelling.ModelConfig import load_model_config
from fpl_modelling.pipelines.data_preprocessing.data_processing_nodes import (
    eng_rolling_avg_features,
    filter_players_training_data,
)
from fpl_modelling.simulation import FIRST_GW, FIRST_GW_WITHOUT_HISTORY, LAST_GW

logger = logging.getLogger(__name__)

TOP_N = 30
METRICS = ["mse", "mae", "top30_actual", "flagged_mse", "flagged_bias"]


def _features(phm: pd.DataFrame, parameters: dict, model_num: int) -> pd.DataFrame:
    """Rolling features built once on the whole table.

    Every rolling feature only looks at a row's own past, so this matches
    building them on the rows visible each week (``simulation.predict_week``).
    """
    df = filter_players_training_data(phm, parameters["model_config"], model_num)
    return eng_rolling_avg_features(df, parameters["rolling_features"])


def _walk_forward(df: pd.DataFrame, parameters: dict, model_num: int, seasons: list[str]) -> pd.DataFrame:
    """Per-player predictions for every target week of ``seasons``, retraining each week."""
    pipeline, features = load_model_config(parameters["model_config"], model_num)
    earliest = df["season"].min()
    frames = []
    for season in seasons:
        in_season = df["season"] == season
        first = FIRST_GW if season > earliest else FIRST_GW_WITHOUT_HISTORY
        for target_gw in range(first, LAST_GW + 1):
            feature_gw = target_gw - 1
            test = df[in_season & (df["round"] == feature_gw) & (df["next_week_fixture_count"] > 0)]
            if test.empty or test["next_week_round_points"].isna().all():
                continue  # a postponed gameweek, or one not played yet
            train = df[(df["season"] < season) | (in_season & (df["round"] < feature_gw))]
            train = train[train["next_week_round_points"].notna()]
            model = clone(pipeline).fit(train[features], train["next_week_round_points"])
            frames.append(pd.DataFrame({
                "season": season,
                "gameweek": target_gw,
                "player_id": test["player_id"].to_numpy(),
                "position": test["position_name"].to_numpy(),
                "chance_of_playing": test["next_week_chance_of_playing"].to_numpy(),
                # A player with a fixture but no row next week (e.g. sold abroad) scored 0.
                "actual_points": test["next_week_round_points"].fillna(0).to_numpy(),
                "predicted_points": model.predict(test[features]),
            }))
        logger.info("Model %d: %s done", model_num, season)
    return pd.concat(frames, ignore_index=True)


def walk_forward_predictions(phm: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Predictions from every variant in ``parameters["model_comparison"]``.

    A variant is a ``model_num``, optionally with ``scale_by_availability``:
    predictions multiplied by FPL's chance of playing (where known). Variants
    sharing a model are trained once.
    """
    settings = parameters["model_comparison"]
    by_model = {}
    frames = []
    for name, variant in settings["variants"].items():
        model_num = variant["model_num"]
        if model_num not in by_model:
            logger.info("Walk-forward predictions for model %d", model_num)
            by_model[model_num] = _walk_forward(_features(phm, parameters, model_num), parameters,
                                                model_num, settings["seasons"])
        preds = by_model[model_num].copy()
        if variant.get("scale_by_availability"):
            preds["predicted_points"] *= (preds["chance_of_playing"] / 100).fillna(1.0)
        frames.append(preds.assign(variant=name))
    return pd.concat(frames, ignore_index=True)


def _week_metrics(week: pd.DataFrame) -> pd.Series:
    error = week["predicted_points"] - week["actual_points"]
    flagged = week["chance_of_playing"] < 100
    top = week.nlargest(TOP_N, "predicted_points")
    return pd.Series({
        "players": len(week),
        "mse": float(np.mean(error ** 2)),
        "mae": float(np.mean(np.abs(error))),
        "top30_actual": float(top["actual_points"].mean()),
        "top30_flagged": int((top["chance_of_playing"] < 100).sum()),
        "flagged_players": int(flagged.sum()),
        "flagged_mse": float(np.mean(error[flagged] ** 2)) if flagged.any() else np.nan,
        "flagged_bias": float(np.mean(error[flagged])) if flagged.any() else np.nan,
    })


def weekly_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per variant per target week."""
    return (predictions.groupby(["variant", "season", "gameweek"])
            .apply(_week_metrics, include_groups=False).reset_index())


def compare_to_baseline(weekly: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Each variant's mean weekly metrics and its paired difference from the baseline, with standard errors.

    Lower ``mse`` is better; higher ``top30_actual`` is better. ``scope`` is
    "all" or a season.
    """
    baseline = parameters["model_comparison"]["baseline"]
    rows = []
    base = weekly[weekly["variant"] == baseline].set_index(["season", "gameweek"])
    for variant, group in weekly.groupby("variant", sort=False):
        group = group.set_index(["season", "gameweek"])
        diff = group[METRICS] - base[METRICS].reindex(group.index)
        for scope, idx in [("all", group.index)] + [(s, group.index[group.index.get_level_values(0) == s])
                                                    for s in group.index.get_level_values(0).unique()]:
            row = {"variant": variant, "scope": scope, "weeks": len(idx)}
            for metric in METRICS:
                d = diff.loc[idx, metric].dropna()
                row[metric] = group.loc[idx, metric].mean()
                row[f"{metric}_diff"] = d.mean() if variant != baseline else np.nan
                row[f"{metric}_diff_se"] = d.std(ddof=1) / np.sqrt(len(d)) if variant != baseline and len(d) > 1 else np.nan
            rows.append(row)
    summary = pd.DataFrame(rows)
    overall = summary[summary["scope"] == "all"]
    for _, r in overall.iterrows():
        logger.info("%-16s MSE %.3f (%+.3f ± %.3f)  top-30 %.2f (%+.2f ± %.2f)  flagged MSE %.2f (%+.2f ± %.2f)",
                    r["variant"], r["mse"], r["mse_diff"], r["mse_diff_se"], r["top30_actual"],
                    r["top30_actual_diff"], r["top30_actual_diff_se"], r["flagged_mse"],
                    r["flagged_mse_diff"], r["flagged_mse_diff_se"])
    return summary
