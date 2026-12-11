"""Player-level comparison of model variants, and MLflow tracking never failing a pipeline."""
import numpy as np
import pandas as pd
import pytest

from fpl_modelling.pipelines.model_evaluation import model_comparison_nodes as mc
from fpl_modelling import tracking


def predictions():
    rows = []
    for variant, offset in (("base", 1.0), ("better", 0.5)):
        for gw in (2, 3, 4):
            actual = np.arange(40, dtype=float)
            rows.append(pd.DataFrame({
                "variant": variant, "season": "2025-26", "gameweek": gw, "player_id": range(40),
                "position": "Midfielder", "chance_of_playing": [0.0] * 5 + [100.0] * 35,
                "actual_points": actual, "predicted_points": actual + offset * (1 + gw % 2),
            }))
    return pd.concat(rows, ignore_index=True)


def test_weekly_metrics():
    weekly = mc.weekly_metrics(predictions()).set_index(["variant", "gameweek"])
    assert weekly.loc[("base", 2), "mse"] == pytest.approx(1.0)
    assert weekly.loc[("base", 3), "mse"] == pytest.approx(4.0)
    assert weekly.loc[("base", 2), "top30_actual"] == pytest.approx(np.arange(10, 40).mean())
    assert weekly.loc[("base", 2), "flagged_players"] == 5
    assert weekly.loc[("base", 2), "flagged_bias"] == pytest.approx(1.0)


def test_differences_are_paired_by_week():
    weekly = mc.weekly_metrics(predictions())
    summary = mc.compare_to_baseline(weekly, {"model_comparison": {"baseline": "base"}})
    row = summary[(summary.variant == "better") & (summary.scope == "all")].iloc[0]
    # base MSE 1, 4, 1; better 0.25, 1, 0.25 -> differences -0.75, -3, -0.75
    assert row.mse_diff == pytest.approx(-1.5)
    assert row.mse_diff_se == pytest.approx(np.std([-0.75, -3, -0.75], ddof=1) / np.sqrt(3))
    assert np.isnan(summary[(summary.variant == "base") & (summary.scope == "all")].mse_diff.iloc[0])


def test_scaled_variant_multiplies_by_chance(monkeypatch):
    base = predictions()[lambda d: d.variant == "base"].drop(columns="variant")
    monkeypatch.setattr(mc, "_features", lambda phm, parameters, model_num: None)
    monkeypatch.setattr(mc, "_walk_forward", lambda df, parameters, model_num, seasons: base.copy())
    params = {"model_comparison": {"seasons": ["2025-26"], "variants": {
        "m": {"model_num": 8}, "m_scaled": {"model_num": 8, "scale_by_availability": True}}}}
    out = mc.walk_forward_predictions(None, params)
    scaled = out[out.variant == "m_scaled"]
    assert (scaled.loc[scaled.chance_of_playing == 0, "predicted_points"] == 0).all()
    plain = out[out.variant == "m"]
    assert plain.predicted_points.sum() > scaled.predicted_points.sum()


def test_tracking_off_returns_empty_history():
    out = tracking.log_backtests(pd.DataFrame(), pd.DataFrame(), {}, {"tracking": {"enabled": False}})
    assert out.empty and "run_id" in out.columns


def test_tracking_failure_does_not_raise():
    out = tracking.log_strategy_comparison(pd.DataFrame(), pd.DataFrame(), {"tracking": {"uri": "sqlite:///x.db"}})
    assert out.empty
