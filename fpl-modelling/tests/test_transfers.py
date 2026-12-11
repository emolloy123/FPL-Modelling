import pandas as pd
import pytest

from fpl_modelling.simulation import TransferRules, make_transfers
from fpl_modelling.pipelines.optimisation.TransferOptimizer import TransferOptimizer

POSITIONS = ["Goalkeeper"] * 4 + ["Defender"] * 10 + ["Midfielder"] * 10 + ["Forward"] * 6


def pool(points=None, prices=None):
    """30 players over 10 teams, £5m each; player i predicted 1 + i/100 points unless overridden."""
    df = pd.DataFrame({
        "player_id": range(30),
        "player_name": [f"P{i}" for i in range(30)],
        "position": POSITIONS,
        "team_id": [i % 10 for i in range(30)],
        "price": 5.0,
        "fixtures": 1,
    })
    df["predicted_points"] = 1 + df["player_id"] / 100
    for pid, pts in (points or {}).items():
        df.loc[df.player_id == pid, "predicted_points"] = pts
    for pid, price in (prices or {}).items():
        df.loc[df.player_id == pid, "price"] = price
    return df


def bench_player(state, position):
    """An owned player not worth starting, so replacing them gains little."""
    owned = state.owned
    return int(owned[owned.position == position].player_id.min())


def not_owned(state, position):
    return [pid for pid in range(30) if POSITIONS[pid] == position and pid not in set(state.owned.player_id)]


@pytest.mark.parametrize("bought, now, sell", [(5.0, 5.3, 5.1), (5.0, 5.1, 5.0), (5.0, 5.2, 5.1), (5.0, 4.8, 4.8)])
def test_selling_price_keeps_half_the_rise_rounded_down(bought, now, sell):
    assert TransferOptimizer.selling_price(bought, now) == sell


def test_first_week_is_a_free_pick():
    result, _, state = make_transfers(None, pool(), TransferRules())
    assert len(state.owned) == 15 and result["hit_points"] == 0
    assert state.bank == pytest.approx(25.0) and state.free_transfers == 1


def test_unused_free_transfers_bank_up_to_the_limit():
    rules = TransferRules()
    _, _, state = make_transfers(None, pool(), rules)
    for expected in (2, 3, 4, 5, 5):
        result, _, state = make_transfers(state, pool(), rules)
        assert result["transfers"] == 0 and state.free_transfers == expected


def test_free_transfer_used_for_a_big_gain():
    rules = TransferRules()
    _, _, state = make_transfers(None, pool(), rules)
    star = not_owned(state, "Forward")[0]
    result, _, state = make_transfers(state, pool(points={star: 20}), rules)
    assert result["transferred_in"] == [star]
    assert result["transfers"] == 1 and result["hit_points"] == 0
    assert state.free_transfers == 1 and star in set(state.owned.player_id)


def test_hit_taken_only_when_gain_beats_it():
    rules = TransferRules()
    _, _, state = make_transfers(None, pool(), rules)
    mid_a, mid_b = not_owned(state, "Midfielder")[:2]
    # Two upgrades, one free transfer: the second costs 4, so it's only worth
    # making if it adds more than 4 points.
    result, _, _ = make_transfers(state, pool(points={mid_a: 20, mid_b: 4.5}), rules)
    assert result["transferred_in"] == [mid_a] and result["hit_points"] == 0
    result, _, _ = make_transfers(state, pool(points={mid_a: 20, mid_b: 9}), rules)
    assert sorted(result["transferred_in"]) == sorted([mid_a, mid_b]) and result["hit_points"] == 4


def test_longer_horizon_takes_hits_more_readily():
    _, _, state = make_transfers(None, pool(), TransferRules())
    mid_a, mid_b = not_owned(state, "Midfielder")[:2]
    preds = pool(points={mid_a: 20, mid_b: 4.5})  # second upgrade gains ~3.5 this week
    result, _, _ = make_transfers(state, preds, TransferRules(horizon=2))
    assert result["transfers"] == 2 and result["hit_points"] == 4  # still charged the full 4


def test_selling_a_risen_player_returns_the_selling_price():
    rules = TransferRules()
    _, _, state = make_transfers(None, pool(), rules)
    seller = bench_player(state, "Defender")
    target = not_owned(state, "Defender")[0]
    result, _, new_state = make_transfers(state, pool(points={target: 20}, prices={seller: 5.4}), rules)
    assert result["transferred_out"] == [seller]
    assert new_state.bank == pytest.approx(state.bank + 5.2 - 5.0)


def test_owned_player_missing_from_predictions_can_be_kept_or_sold():
    rules = TransferRules()
    _, _, state = make_transfers(None, pool(), rules)
    gone = bench_player(state, "Defender")
    preds = pool()
    result, candidates, new_state = make_transfers(state, preds[preds.player_id != gone], rules)
    assert gone in set(candidates.player_id)
    assert len(new_state.owned) == 15


def test_backtest_skips_a_gameweek_with_no_matches(monkeypatch):
    import fpl_modelling.simulation as simulation

    phm = pd.DataFrame({  # GW2 had no matches: round 1 rows have no next-week fixture, round 2 has no rows
        "season": "2022-23", "round": [1, 1, 3, 3], "player_id": [1, 2, 1, 2],
        "next_week_fixture_count": [0, 0, 1, 1],
    })
    seen = []

    def fake_predict_week(phm, params, model_num, feature_gw, season):
        seen.append(feature_gw)
        raise StopIteration  # only checking which weeks get predicted

    monkeypatch.setattr(simulation, "predict_week", fake_predict_week)
    with pytest.raises(StopIteration):
        simulation.backtest(phm, {}, 8, "2022-23", range(2, 5), {})
    assert seen == [3]  # GW2 (no matches) and GW3 (no GW2 data) skipped; GW4 predicted from GW3
