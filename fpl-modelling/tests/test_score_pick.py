import pandas as pd

from fpl_modelling.simulation import score_pick


def squad(minutes=None, points=None):
    """3-4-3 XI plus bench (GK, DEF, DEF, MID). Predicted points set bench order: D4 > D5 > M5."""
    rows = (
        [("GK1", "Goalkeeper", True, 5), ("GK2", "Goalkeeper", False, 1)]
        + [(f"D{i}", "Defender", i <= 3, 5 - i * 0.1) for i in range(1, 6)]
        + [(f"M{i}", "Midfielder", i <= 4, 6 if i <= 4 else 3) for i in range(1, 6)]
        + [(f"F{i}", "Forward", True, 7) for i in range(1, 4)]
    )
    df = pd.DataFrame(rows, columns=["player_name", "position", "is_starter", "predicted_points"])
    df["actual_minutes"] = [(minutes or {}).get(n, 90) for n in df.player_name]
    df["actual_points"] = [(points or {}).get(n, 2) for n in df.player_name]
    return df


def total(df):
    return int((df.actual_points * df.multiplier).sum())


def test_all_starters_play_captain_doubled():
    out = score_pick(squad(points={"F1": 10}), captain="F1", vice_captain="M1")
    assert out.counted.sum() == 11
    assert total(out) == 10 * 2 + 10 * 2  # F1 doubled + 10 other starters on 2


def test_vice_captain_doubled_if_captain_doesnt_play():
    out = score_pick(squad(minutes={"F1": 0}, points={"M1": 8}), captain="F1", vice_captain="M1")
    assert out.set_index("player_name").loc["M1", "multiplier"] == 2


def test_goalkeeper_only_replaced_by_goalkeeper():
    out = score_pick(squad(minutes={"GK1": 0}), "F1", "M1").set_index("player_name")
    assert out.loc["GK2", "counted"] and not out.loc["GK1", "counted"]
    assert out.counted.sum() == 11


def test_sub_keeps_formation_valid():
    # Forward missing: D4 is first on the bench and 4-4-2 is valid, so D4 comes on.
    out = score_pick(squad(minutes={"F1": 0}), "F2", "F3").set_index("player_name")
    assert out.loc["D4", "counted"]
    # Defender missing with only 3 starting: the replacement must be a defender.
    out = score_pick(squad(minutes={"D1": 0, "D4": 0}), "F2", "F3").set_index("player_name")
    assert out.loc["D5", "counted"] and not out.loc["M5", "counted"]


def test_bench_player_who_didnt_play_isnt_used():
    out = score_pick(squad(minutes={"F1": 0, "D4": 0}), "F2", "F3").set_index("player_name")
    assert not out.loc["D4", "counted"] and out.loc["D5", "counted"]
