import pandas as pd

from fpl_modelling.pipelines.data_preprocessing.feature_engineering import FeatureEngineeringPipeline


def _df():
    return pd.DataFrame(
        {"player_id": [1, 1, 1, 2, 2], "round": [1, 2, 3, 1, 2], "starts": [1, 1, 0, 0, 1]}
    )


def _run(cfg):
    out = FeatureEngineeringPipeline("player_id", "round", {"starts": cfg}).fit_transform(_df())
    return out.set_index(["player_id", "round"])["starts_roll_3"]


def test_shift_zero_includes_latest_gameweek():
    s = _run({"method": "rolling", "n": 3, "shift": 0})
    assert s[(1, 3)] == 2 / 3  # rounds 1-3 for player 1
    assert s[(2, 2)] == 0.5  # windows don't cross players


def test_default_shift_excludes_latest_gameweek():
    s = _run({"method": "rolling", "n": 3})
    assert s[(1, 3)] == 1.0  # rounds 1-2 only
    assert pd.isna(s[(1, 1)])


def test_several_windows_for_one_column():
    cfg = {"starts": [{"method": "rolling", "n": 2, "shift": 0}, {"method": "rolling", "n": 38, "shift": 0}]}
    out = FeatureEngineeringPipeline("player_id", "round", cfg).fit_transform(_df()).set_index(["player_id", "round"])
    assert out.loc[(1, 3), "starts_roll_2"] == 0.5
    assert out.loc[(1, 3), "starts_roll_38"] == 2 / 3


def test_duplicate_feature_names_are_rejected():
    import pytest
    cfg = {"starts": [{"method": "rolling", "n": 3}, {"method": "rolling", "n": 3, "shift": 0}]}
    with pytest.raises(ValueError, match="Duplicate"):
        FeatureEngineeringPipeline("player_id", "round", cfg).fit_transform(_df())
    cfg["starts"][1]["name"] = "starts_roll_3_latest"
    out = FeatureEngineeringPipeline("player_id", "round", cfg).fit_transform(_df())
    assert {"starts_roll_3", "starts_roll_3_latest"} <= set(out.columns)
