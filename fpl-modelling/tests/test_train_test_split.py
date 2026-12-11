import pandas as pd

from fpl_modelling.pipelines.data_preprocessing.data_processing_nodes import (
    eng_rolling_avg_features,
    train_test_split_by_gw,
)

CONFIG = {
    1: {
        "features": {"num_features": ["x"], "cat_features": []},
        "model": {"class": "sklearn.linear_model.LinearRegression"},
    }
}


def frame():
    rows = [(s, r) for s in ("2024-25", "2025-26", "2026-27") for r in range(1, 6)]
    df = pd.DataFrame(rows, columns=["season", "round"])
    df["player_id"] = 1
    df["x"] = range(len(df))
    df["next_week_round_points"] = 1.0
    df.loc[df["round"] == 5, "next_week_round_points"] = None  # end of data: no target
    return df


def test_backtesting_a_past_season_never_sees_later_seasons():
    _, _, _, _, test, train = train_test_split_by_gw(1, frame(), CONFIG, 3, season="2025-26")
    assert set(test["season"]) == {"2025-26"} and set(test["round"]) == {3}
    assert "2026-27" not in set(train["season"])
    assert train[train.season == "2025-26"]["round"].max() == 2
    assert len(train[train.season == "2024-25"]) == 4  # all of it, minus the row without a target


def test_defaults_to_latest_season():
    _, _, _, _, test, train = train_test_split_by_gw(1, frame(), CONFIG, 2)
    assert set(test["season"]) == {"2026-27"}
    assert set(train["season"]) == {"2024-25", "2025-26", "2026-27"}


def test_rolling_features_reset_each_season():
    df = frame().assign(starts=1)
    df.loc[df.season == "2024-25", "starts"] = 0
    out = eng_rolling_avg_features(df, {"starts": {"method": "rolling", "n": 5, "shift": 0}})
    first_week = out[(out.season == "2025-26") & (out["round"] == 1)]
    assert first_week["starts_roll_5"].iloc[0] == 1.0  # not dragged down by last season's zeros
