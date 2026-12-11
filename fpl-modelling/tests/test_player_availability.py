"""Parsing FPL's injury flags from a bootstrap-static payload."""
import pandas as pd
import pytest

from fpl_modelling.pipelines.data_engineering.player_availability_nodes import (
    availability_rows,
    chance_of_playing,
    season_of,
)


def bootstrap(next_gw=5):
    events = [{"id": gw, "deadline_time": f"2023-08-{10 + gw:02d}T17:30:00Z", "is_next": gw == next_gw,
               "finished": gw < next_gw} for gw in range(1, 39)]
    elements = [
        {"id": 1, "status": "a", "chance_of_playing_next_round": None},
        {"id": 2, "status": "a", "chance_of_playing_next_round": 100},
        {"id": 3, "status": "d", "chance_of_playing_next_round": 75},
        {"id": 4, "status": "i", "chance_of_playing_next_round": 0},
        {"id": 5, "status": "u", "chance_of_playing_next_round": None},
        {"id": 6, "status": "s", "chance_of_playing_next_round": None},
        {"id": 7, "status": "d", "chance_of_playing_next_round": None},
    ]
    return {"events": events, "elements": elements}


def test_blank_chances_are_filled_from_status():
    df = availability_rows(bootstrap(), pd.Timestamp("2023-08-14T17:30:00Z"))
    assert df.set_index("player_id")["chance_of_playing"].to_dict() == {
        1: 100, 2: 100, 3: 75, 4: 0, 5: 0, 6: 0, 7: 50}


def test_rows_are_for_the_next_gameweek():
    df = availability_rows(bootstrap(next_gw=5), pd.Timestamp("2023-08-14T17:30:00"))
    assert (df["gameweek"] == 5).all()
    assert (df["season"] == "2023-24").all()
    assert df["hours_before_deadline"].iloc[0] == pytest.approx(24.0)   # GW5 deadline is the 15th


def test_finished_season_gives_no_rows():
    payload = bootstrap()
    for e in payload["events"]:
        e["is_next"] = False
    assert availability_rows(payload, pd.Timestamp("2024-06-01")).empty


def test_season_label():
    assert season_of(bootstrap()) == "2023-24"


def test_chance_ignores_text():
    out = chance_of_playing(pd.Series(["a", "i"]), pd.Series([None, "x"]))
    assert out.tolist() == [100, 0]
