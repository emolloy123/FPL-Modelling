"""Experiment tracking with MLflow.

The evaluation pipelines log a run per model variant (``model_comparison``),
per transfer strategy (``strategy_comparison``) and per app build
(``app_data``): settings as params, results as metrics (overall, per season,
and week by week as metric steps, which MLflow charts), and tables and charts
as artifacts. Each logging node also returns the experiment's run history,
which the app's technical page shows.

Settings are ``parameters["tracking"]``: ``uri`` (default a local SQLite
store, viewed with ``mlflow ui --backend-store-uri sqlite:///mlflow.db`` from
``fpl-modelling/``) and ``enabled``. Tracking never fails a pipeline: if the
server can't be reached the error is logged and the run history comes back
empty.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RUN_COLUMNS = ["experiment", "run_id", "run_name", "start_time", "status"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@contextmanager
def _experiment(parameters: dict, name: str):
    """MLflow, set up for experiment ``name``; None if tracking is off or the server is unreachable."""
    settings = parameters.get("tracking") or {}
    if not settings.get("enabled", True):
        yield None
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.get("uri", "sqlite:///mlflow.db"))
        mlflow.set_experiment(name)
    except Exception as error:  # noqa: BLE001 - any tracking failure must not stop the pipeline
        logger.warning("MLflow tracking unavailable (%s): skipping '%s' logging", error, name)
        yield None
        return
    yield mlflow


def _clean(name: str) -> str:
    """A metric name MLflow accepts (letters, digits, _ - . / and spaces)."""
    return "".join(ch if ch.isalnum() or ch in "_-./ " else "_" for ch in str(name))


def _finite(metrics: dict) -> dict:
    return {_clean(k): float(v) for k, v in metrics.items() if v is not None and np.isfinite(v)}


def _log_series(mlflow, series: dict[str, pd.Series]) -> None:
    """Week-by-week metrics as steps 0, 1, 2... (one batch call per run)."""
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    run_id = mlflow.active_run().info.run_id
    now = int(pd.Timestamp.now().timestamp() * 1000)
    metrics = [Metric(_clean(name), float(v), now, step)
               for name, values in series.items()
               for step, v in enumerate(values.to_numpy()) if np.isfinite(v)]
    client = MlflowClient()
    for i in range(0, len(metrics), 1000):
        client.log_batch(run_id, metrics=metrics[i:i + 1000])


def _log_frames(mlflow, frames: dict[str, pd.DataFrame], figures: dict | None = None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for name, df in frames.items():
            path = Path(tmp) / f"{name}.csv"
            df.to_csv(path, index=False)
            mlflow.log_artifact(str(path))
        for name, fig in (figures or {}).items():
            path = Path(tmp) / f"{name}.html"
            fig.write_html(path, include_plotlyjs="cdn")
            mlflow.log_artifact(str(path), artifact_path="charts")


def _history(mlflow, experiment: str) -> pd.DataFrame:
    """Every run in ``experiment``, newest first, with its params and metrics as columns."""
    runs = mlflow.search_runs(experiment_names=[experiment], order_by=["attributes.start_time DESC"])
    if runs.empty:
        return pd.DataFrame(columns=RUN_COLUMNS)
    runs = runs.rename(columns={"tags.mlflow.runName": "run_name"})
    runs["experiment"] = experiment
    keep = RUN_COLUMNS + [c for c in runs if c.startswith(("params.", "metrics.", "tags.git"))]
    out = runs[[c for c in keep if c in runs]].copy()
    out["start_time"] = pd.to_datetime(out["start_time"]).dt.tz_localize(None) if out["start_time"].dt.tz is not None \
        else out["start_time"]
    return out.reset_index(drop=True)


def _guarded(name: str):
    """Run a logging function, returning an empty history instead of raising."""
    def wrap(func):
        def inner(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as error:  # noqa: BLE001
                logger.warning("MLflow logging for '%s' failed: %s", name, error)
                return pd.DataFrame(columns=RUN_COLUMNS)
        inner.__name__, inner.__doc__ = func.__name__, func.__doc__
        return inner
    return wrap


# --------------------------------------------------------------------------
# Model comparison
# --------------------------------------------------------------------------

@_guarded("model_comparison")
def log_model_comparison(weekly: pd.DataFrame, summary: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """One run per model variant: its features and settings, accuracy overall, per season and per week."""
    import plotly.graph_objects as go

    settings = parameters["model_comparison"]
    with _experiment(parameters, "model_comparison") as mlflow:
        if mlflow is None:
            return pd.DataFrame(columns=RUN_COLUMNS)
        for variant, cfg in settings["variants"].items():
            model = parameters["model_config"][cfg["model_num"]]
            rows = summary[summary["variant"] == variant].set_index("scope")
            weeks = weekly[weekly["variant"] == variant].sort_values(["season", "gameweek"])
            with mlflow.start_run(run_name=variant, tags={"git_commit": _git_commit(), "pipeline": "model_comparison"}):
                mlflow.log_params({
                    "model_num": cfg["model_num"],
                    "scale_by_availability": bool(cfg.get("scale_by_availability", False)),
                    "baseline": settings["baseline"],
                    "seasons": " ".join(settings["seasons"]),
                    "n_features": len(model["features"]["num_features"]) + len(model["features"]["cat_features"]),
                    "features": ", ".join(model["features"]["num_features"] + model["features"]["cat_features"])[:6000],
                    **{f"xgb.{k}": v for k, v in model["model"].get("hyperparams", {}).items()},
                })
                metrics = {}
                for scope, r in rows.iterrows():
                    prefix = "" if scope == "all" else f"{scope}/"
                    for col in ("mse", "mae", "top30_actual", "flagged_mse", "flagged_bias",
                                "mse_diff", "mse_diff_se", "top30_actual_diff", "top30_actual_diff_se",
                                "flagged_mse_diff", "flagged_mse_diff_se"):
                        metrics[f"{prefix}{col}"] = r.get(col)
                    metrics[f"{prefix}weeks"] = r["weeks"]
                mlflow.log_metrics(_finite(metrics))
                _log_series(mlflow, {"weekly/mse": weeks["mse"], "weekly/top30_actual": weeks["top30_actual"],
                                     "weekly/flagged_mse": weeks["flagged_mse"]})
                fig = go.Figure(go.Scatter(x=weeks["season"] + " GW" + weeks["gameweek"].astype(str),
                                           y=weeks["mse"], mode="lines"))
                fig.update_layout(title=f"{variant}: squared error per week", yaxis_title="MSE")
                _log_frames(mlflow, {"weekly_metrics": weeks, "summary": rows.reset_index()}, {"weekly_mse": fig})
        return _history(mlflow, "model_comparison")


# --------------------------------------------------------------------------
# Strategy comparison
# --------------------------------------------------------------------------

@_guarded("strategy_comparison")
def log_strategy_comparison(gameweeks: pd.DataFrame, summary: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """One run per transfer strategy: its settings, points, hits and the difference from the baseline."""
    settings = parameters["strategy_comparison"]
    baseline = settings["baseline"]
    model_num = int(settings.get("model_num") or parameters["model_num"])
    wide = gameweeks.pivot_table(index=["season", "gameweek"], columns="strategy", values="model_points")
    with _experiment(parameters, "strategy_comparison") as mlflow:
        if mlflow is None:
            return pd.DataFrame(columns=RUN_COLUMNS)
        for name, cfg in settings["strategies"].items():
            rows = summary[summary["strategy"] == name].set_index("scope")
            with mlflow.start_run(run_name=name, tags={"git_commit": _git_commit(), "pipeline": "strategy_comparison"}):
                mlflow.log_params({"model_num": model_num, "baseline": baseline,
                                   "horizon": cfg.get("horizon", 1), "decay": cfg.get("decay", 1.0),
                                   "seasons": " ".join(settings["seasons"])})
                metrics = {}
                for scope, r in rows.iterrows():
                    prefix = "" if scope == "all" else f"{scope}/"
                    for col in ("points", "points_per_week", "transfers", "hit_points", "points_diff",
                                "points_diff_per_week", "points_diff_se", "weeks_ahead", "weeks_behind", "weeks"):
                        metrics[f"{prefix}{col}"] = r.get(col)
                mlflow.log_metrics(_finite(metrics))
                diff = (wide[name] - wide[baseline]).sort_index()
                _log_series(mlflow, {"weekly/points": wide[name].sort_index(),
                                     "weekly/cumulative_diff": diff.groupby(level=0).cumsum()})
                _log_frames(mlflow, {"gameweeks": gameweeks[gameweeks["strategy"] == name], "summary": rows.reset_index()})
        return _history(mlflow, "strategy_comparison")


# --------------------------------------------------------------------------
# App builds
# --------------------------------------------------------------------------

@_guarded("backtests")
def log_backtests(gameweeks: pd.DataFrame, ranks: pd.DataFrame, meta: dict, parameters: dict) -> pd.DataFrame:
    """One run per app build: each season's points, margin over the average manager and estimated finish."""
    with _experiment(parameters, "backtests") as mlflow:
        if mlflow is None:
            return pd.DataFrame(columns=RUN_COLUMNS)
        run_name = f"{meta['season']} GW{meta['next_gameweek']} build"
        with mlflow.start_run(run_name=run_name, tags={"git_commit": _git_commit(), "pipeline": "app_data"}):
            mlflow.log_params({"model_num": meta["model_num"], "season": meta["season"],
                               "next_gameweek": meta["next_gameweek"]})
            metrics = {"next_pick/predicted_points": meta.get("predicted_points")}
            for (season, strategy), g in gameweeks.groupby(["season", "strategy"]):
                known = g[g["average_manager_points"].notna()]
                metrics[f"{season}/{strategy}/points"] = g["model_points"].sum()
                metrics[f"{season}/{strategy}/margin_vs_average"] = (known["model_points"]
                                                                     - known["average_manager_points"]).sum()
                metrics[f"{season}/{strategy}/player_mae"] = g["player_mae"].mean()
            for r in ranks.itertuples():
                metrics[f"{r.season}/{r.strategy}/top_percent"] = r.percentile
            mlflow.log_metrics(_finite(metrics))
            _log_frames(mlflow, {"backtest_gameweeks": gameweeks, "season_ranks": ranks})
        return _history(mlflow, "backtests")
