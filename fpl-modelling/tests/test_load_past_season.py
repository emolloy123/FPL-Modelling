import numpy as np
import pandas as pd

from fpl_modelling.pipelines.data_engineering.load_past_seasons_nodes import blank_unrecorded_stats


def test_stats_not_recorded_in_a_gameweek_become_missing():
    gws = pd.DataFrame({
        "round":          [1,   1,   2,   2,   3,   3],
        "minutes":        [90,  0,   90,  90,  0,   0],
        "starts":         [0,   0,   1,   1,   0,   0],   # GW1 not recorded; GW3 nobody played
        "expected_goals": [0.0, 0.0, 0.0, 0.4, 0.0, 0.0],  # GW2 recorded, one player 0
        "bps":            [0,   0,   0,   0,   0,   0],    # not in the list: left alone
    })
    out = blank_unrecorded_stats(gws)
    assert out["starts"].isna().tolist() == [True, True, False, False, False, False]
    assert out["expected_goals"].isna().tolist() == [True, True, False, False, False, False]
    assert out.loc[2, "expected_goals"] == 0.0
    assert (out["bps"] == 0).all()
