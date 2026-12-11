"""Planning transfers over several weeks, and predicting weeks beyond the next."""
import numpy as np
import pandas as pd
import pytest

from fpl_modelling.pipelines.optimisation.MultiWeekTransferOptimizer import MultiWeekTransferOptimizer
from fpl_modelling.pipelines.optimisation.TransferOptimizer import TransferOptimizer
from fpl_modelling.pipelines.strategy_comparison.strategy_comparison_nodes import (
    _batch_means_se,
    summarise_strategies,
)
from fpl_modelling.simulation import SquadState, Strategy, TransferRules, make_transfers, with_fixtures

POSITIONS = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}


def league(extra=None):
    """A squad of 15 (ids 1-15, owned) plus ``extra`` players for sale: {id: position}.

    Every player is on his own team and costs £5.0m.
    """
    rows, pid = [], 1
    for pos, n in POSITIONS.items():
        for _ in range(n):
            rows.append({"player_id": pid, "position": pos})
            pid += 1
    rows += [{"player_id": p, "position": pos} for p, pos in (extra or {}).items()]
    df = pd.DataFrame(rows)
    return df.assign(player_name=df["player_id"].map("P{}".format), team_id=df["player_id"], price=5.0)


def week(players, points, default=4.0):
    return players.assign(predicted_points=players["player_id"].map(points).fillna(default), fixtures=1)


def state(players):
    owned = players[players["player_id"] <= 15]
    return SquadState(owned.assign(purchase_price=owned["price"]), bank=0.0, free_transfers=1)


# Mids 9 and 10 blank in week 2. Mid 16 is a small upgrade now (5 v 4); mids 17
# and 18 blank this week but score 12 next week.
EXTRA = {16: "Midfielder", 17: "Midfielder", 18: "Midfielder"}
WEEK1 = {16: 5, 17: 0, 18: 0}
WEEK2 = {9: 0, 10: 0, 16: 5, 17: 12, 18: 12}


def test_single_week_spends_the_free_transfer_on_a_small_upgrade():
    players = league(EXTRA)
    result, _, new = make_transfers(state(players), week(players, WEEK1), TransferRules())
    assert result["transferred_in"] == [16]
    assert new.free_transfers == 1


def test_plan_keeps_the_free_transfer_for_next_weeks_bigger_gain():
    players = league(EXTRA)
    rules = TransferRules()
    result, _, new = make_transfers(state(players), week(players, WEEK1), rules, [week(players, WEEK2)], [1, 1])
    assert 16 not in result["transferred_in"]
    plan = result["plan"]["weeks"]
    assert set(plan[0]["transferred_in"]) | set(plan[1]["transferred_in"]) == {17, 18}
    assert sum(w["hits"] for w in plan) == 0
    assert result["hit_points"] == 0


def test_one_week_plan_matches_single_week_optimiser():
    rng = np.random.default_rng(1)
    extra = {16 + i: pos for i, pos in enumerate(["Goalkeeper", "Defender", "Defender", "Midfielder",
                                                   "Midfielder", "Forward", "Forward"])}
    players = league(extra).rename(columns={"price": "transfer_cost", "position": "position_name"})
    players["transfer_cost"] = rng.choice([4.5, 5.0, 5.5, 6.0], len(players))
    points = rng.uniform(0, 8, len(players))
    current = players[players["player_id"] <= 15][["player_id"]].assign(
        now_cost=players["transfer_cost"].iloc[:15].to_numpy(), purchase_price=5.0)

    single = TransferOptimizer(players.assign(points=points), current, kpi_col="points", key_col="player_id") \
        .solve_transfers(budget=1.0, free_transfers=1, max_transfers=15, points_penalty_per_transfer=4)
    plan = MultiWeekTransferOptimizer(players, points[:, None], current).solve(bank=1.0, free_transfers=1, weights=[1])
    assert plan["objective"] == pytest.approx(single["net_expected_points"])


def test_free_transfers_bank_up_to_the_cap():
    players = league()
    pts = np.full((15, 3), 4.0)
    current = players[["player_id"]].assign(now_cost=5.0, purchase_price=5.0)
    frame = players.rename(columns={"price": "transfer_cost", "position": "position_name"})
    plan = MultiWeekTransferOptimizer(frame, pts, current).solve(
        bank=0, free_transfers=1, weights=[1, 1, 1], max_banked=2)
    assert [w["free_transfers"] for w in plan["weeks"]] == [1, 2, 2]


def test_strategy_weights():
    assert Strategy(horizon=3, decay=0.5).weights() == [1, 0.5, 0.25]
    assert Strategy().weights() == [1]


def test_with_fixtures_swaps_in_a_later_week():
    rows = pd.DataFrame({
        "player_id": [1, 2, 3], "team_id": [10, 20, 30],
        "team_xg_for": [1.0, 2.0, 3.0], "team_xg_against": [0.5, 1.5, 2.5],
        "next_week_fixture_count": 1, "next_week_opponent_team_name": "X", "next_week_is_home": 1.0,
        "next_week_opp_xg_for": 9.0, "next_week_opp_xg_against": 9.0,
    })
    # GW6: team 10 has a double (away at 30, home to 20); 20 plays once; 30 plays once.
    fixtures = pd.DataFrame([
        ("2025-26", 6, 10, 30, 0, "Thirty"), ("2025-26", 6, 30, 10, 1, "Ten"),
        ("2025-26", 6, 10, 20, 1, "Twenty"), ("2025-26", 6, 20, 10, 0, "Ten"),
        ("2025-26", 7, 20, 30, 1, "Thirty"), ("2025-26", 7, 30, 20, 0, "Twenty"),
    ], columns=["season", "gameweek", "team_id", "opponent_id", "is_home", "opponent_name"])

    gw6 = with_fixtures(rows, fixtures, "2025-26", 6).set_index("team_id")
    assert gw6.loc[10, "next_week_fixture_count"] == 2
    assert gw6.loc[10, "next_week_opponent_team_name"] == "Twenty"     # lower opponent id
    assert gw6.loc[10, "next_week_is_home"] == 1
    assert gw6.loc[10, "next_week_opp_xg_for"] == pytest.approx((2.0 + 3.0) / 2)
    assert gw6.loc[30, "next_week_opp_xg_against"] == pytest.approx(0.5)

    nobody = with_fixtures(rows, fixtures, "2025-26", 8)                # e.g. a postponed gameweek
    assert (nobody["next_week_fixture_count"] == 0).all()
    assert nobody["next_week_opponent_team_name"].dtype == object

    gw7 = with_fixtures(rows, fixtures, "2025-26", 7).set_index("team_id")
    assert gw7.loc[10, "next_week_fixture_count"] == 0                 # blank
    assert pd.isna(gw7.loc[10, "next_week_opponent_team_name"])
    assert gw7.loc[20, "next_week_is_home"] == 1 and gw7.loc[30, "next_week_is_home"] == 0


def test_batch_means_se():
    diff = pd.Series([1.0, 1, 3, 3, 5, 5])
    seasons = pd.Series(["a"] * 6)
    # blocks of 2: means 1, 3, 5 -> sd 2, n 3
    assert _batch_means_se(diff, seasons, 2) == pytest.approx(2 / np.sqrt(3))


def test_summary_differences_are_paired_by_week():
    gw = pd.DataFrame({
        "season": "2025-26", "gameweek": [2, 3, 2, 3],
        "strategy": ["one_week", "one_week", "plan_3", "plan_3"],
        "model_points": [50, 60, 54, 58], "transfers": [1, 1, 0, 2], "hit_points": [0, 0, 0, 4],
    })
    params = {"strategy_comparison": {"baseline": "one_week", "block_weeks": 1}}
    out = summarise_strategies(gw, params).set_index(["strategy", "scope"])
    assert out.loc[("plan_3", "all"), "points_diff"] == 2
    assert out.loc[("plan_3", "all"), "points_diff_per_week"] == 1
    assert out.loc[("plan_3", "all"), "weeks_ahead"] == 1
    assert out.loc[("plan_3", "all"), "hit_points"] == 4


def test_backtest_runs_planning_and_single_week_strategies_side_by_side(monkeypatch):
    from fpl_modelling import simulation
    from test_chips import pool

    rng = np.random.default_rng(0)
    weeks = range(2, 12)
    phm = pd.DataFrame([(gw, pid) for gw in range(1, 39) for pid in range(30)], columns=["round", "player_id"])
    phm = phm.assign(season="2025-26", next_week_fixture_count=1,
                     round_points=rng.integers(0, 10, len(phm)), round_minutes=90)
    week_points = {gw: rng.uniform(1, 8, 30) for gw in range(2, 40)}
    calls = []

    def fake_predict_weeks(phm, team_fixtures, params, model_num, feature_gw, season, n):
        calls.append(n)
        return [pool(points=dict(enumerate(week_points[feature_gw + k]))) for k in range(1, n + 1)]

    monkeypatch.setattr(simulation, "predict_weeks", fake_predict_weeks)
    strategies = {"one_week": Strategy(), "plan_3": Strategy(horizon=3, decay=0.85)}
    with pytest.raises(ValueError):
        simulation.backtest(phm, {}, 8, "2025-26", weeks, {}, strategies=strategies)
    gws, picks, _ = simulation.backtest(phm, {}, 8, "2025-26", weeks, {}, strategies=strategies,
                                        team_fixtures=pd.DataFrame())
    assert set(calls) == {3}                           # one model, three weeks of predictions
    assert gws.groupby("strategy").size().to_dict() == {"one_week": 10, "plan_3": 10}
    # the same starting squad; only transfer choices differ
    first = picks[picks.gameweek == 2].groupby("strategy").player_id.apply(frozenset)
    assert first["one_week"] == first["plan_3"]
    assert (gws.free_transfers_next <= 5).all()
