import numpy as np
import pandas as pd
import pytest

import fpl_modelling.simulation as simulation
from fpl_modelling.simulation import (
    CHIPS,
    ChipSlot,
    Strategy,
    TransferRules,
    chip_options,
    choose_chip,
    make_transfers,
    per_match_predictions,
    score_pick,
    season_rules,
    stopping_value,
)
from tests.test_score_pick import squad, total
from tests.test_transfers import pool


def history(gains: dict[int, float], chip="triple_captain") -> pd.DataFrame:
    df = pd.DataFrame({"season": "2024-25", "gameweek": list(gains), f"gain_{chip}": list(gains.values())})
    for c in CHIPS:
        if f"gain_{c}" not in df:
            df[f"gain_{c}"] = np.nan
    return df


# --- optimal stopping ------------------------------------------------------

def test_stopping_value_rises_with_weeks_left_towards_the_best_gain():
    h = np.array([2.0, 4.0, 6.0, 8.0])
    assert stopping_value(h, 0) == -np.inf  # last chance: play whatever the gain
    assert stopping_value(h, 1) == pytest.approx(5.0)  # one more week: worth the average
    assert stopping_value(h, 2) == pytest.approx(np.mean([5, 5, 6, 8]))
    values = [stopping_value(h, k) for k in range(1, 30)]
    assert all(a <= b for a, b in zip(values, values[1:])) and values[-1] <= 8.0


# --- choosing a chip ---------------------------------------------------------

TC = ChipSlot("triple_captain", 1, 38)


def test_chip_played_only_when_gain_beats_the_value_of_waiting():
    past = history({gw: g for gw, g in zip(range(1, 11), range(1, 11))})  # gains 1..10
    threshold = stopping_value(np.arange(1.0, 11.0), 38 - 20)
    slot, _ = choose_chip(20, {"triple_captain": threshold + 0.1}, [TC], past)
    assert slot == TC
    slot, _ = choose_chip(20, {"triple_captain": threshold - 0.1}, [TC], past)
    assert slot is None


def test_chip_not_played_early_without_enough_history():
    past = history({1: 1.0, 2: 1.0})
    assert choose_chip(3, {"triple_captain": 50.0}, [TC], past)[0] is None


def test_chip_forced_in_last_week_of_its_window():
    first_half = ChipSlot("triple_captain", 1, 19)
    past = history({gw: 10.0 for gw in range(1, 19)})
    assert choose_chip(18, {"triple_captain": 1.0}, [first_half], past)[0] is None
    assert choose_chip(19, {"triple_captain": 1.0}, [first_half], past)[0] == first_half


def test_one_chip_a_week_so_chips_are_forced_while_there_are_weeks_to_play_them():
    slots = [ChipSlot(c, 1, 19) for c in CHIPS]
    gains = {"wildcard": 1.0, "free_hit": 2.0, "bench_boost": 9.0, "triple_captain": 3.0}
    past = history({gw: 100.0 for gw in range(1, 16)})  # far above anything this week
    assert choose_chip(15, gains, slots, past)[0] is None  # 4 chips, 4 weeks after this one
    assert choose_chip(16, gains, slots, past)[0].chip == "bench_boost"  # 4 chips, 4 weeks incl. this one


def test_chip_judged_only_against_its_own_window():
    second_half = ChipSlot("triple_captain", 20, 38)
    past = history({**{gw: 50.0 for gw in range(1, 20)}, **{gw: 5.0 for gw in range(20, 26)}})
    slot, threshold = choose_chip(26, {"triple_captain": 8.0}, [second_half], past)
    assert slot == second_half and threshold < 8.0  # the first half's 50s don't count


def test_chip_outside_its_window_is_not_played():
    second_half = ChipSlot("triple_captain", 20, 38)
    past = history({gw: 1.0 for gw in range(1, 19)})
    assert choose_chip(19, {"triple_captain": 99.0}, [second_half], past)[0] is None


def test_biggest_margin_over_threshold_wins():
    slots = [ChipSlot("triple_captain", 1, 38), ChipSlot("bench_boost", 1, 38)]
    past = pd.concat([history({gw: 5.0 for gw in range(1, 11)}, "triple_captain"),
                      history({gw: 10.0 for gw in range(1, 11)}, "bench_boost")])
    past = past.groupby("gameweek", as_index=False).first()
    # bench boost has the bigger gain, but triple captain beats its own threshold by more
    slot, _ = choose_chip(11, {"triple_captain": 9.0, "bench_boost": 11.0}, slots, past)
    assert slot.chip == "triple_captain"


# --- season rules ------------------------------------------------------------

def test_two_of_each_chip_from_2025_26():
    rules, slots = season_rules("2025-26")
    assert len(slots) == 8 and all(sum(s.chip == c for s in slots) == 2 for c in CHIPS)
    assert {(s.first_gw, s.last_gw) for s in slots} == {(1, 19), (20, 38)}
    assert rules.max_banked == 5 and rules.chips_keep_free_transfers


def test_one_set_of_chips_and_two_wildcards_before_2025_26():
    rules, slots = season_rules("2023-24")
    assert sorted(s.chip for s in slots) == sorted(["wildcard", "wildcard", "free_hit", "bench_boost", "triple_captain"])
    assert ChipSlot("triple_captain", 1, 38) in slots
    assert rules.max_banked == 2 and not rules.chips_keep_free_transfers
    assert season_rules("2024-25")[0].max_banked == 5


# --- scoring -----------------------------------------------------------------

def test_triple_captain_triples_whoever_gets_the_armband():
    out = score_pick(squad(points={"F1": 10}), captain="F1", vice_captain="M1", captain_multiplier=3)
    assert total(out) == 10 * 3 + 10 * 2
    out = score_pick(squad(minutes={"F1": 0}, points={"M1": 8}), captain="F1", vice_captain="M1", captain_multiplier=3)
    assert out.loc[out.player_name == "M1", "multiplier"].item() == 3


def test_bench_boost_counts_all_fifteen_without_substitutions():
    out = score_pick(squad(minutes={"F1": 0}, points={"F1": 0}), captain="F2", vice_captain="M1", bench_boost=True)
    assert out.counted.all()
    assert total(out) == 2 * 2 + 2 * 13  # F2 doubled, 13 others on 2, F1 on 0


# --- what each chip would do -------------------------------------------------

def blank_week(state, n=8):
    """Week 2: ``n`` of the owned starters have no fixture."""
    preds = pool()
    top_owned = preds[preds.player_id.isin(state.owned.player_id) & (preds.position != "Goalkeeper")]
    blanks = top_owned.nlargest(n, "predicted_points").player_id
    preds.loc[preds.player_id.isin(blanks), ["fixtures", "predicted_points"]] = [0, 0.0]
    return preds


@pytest.mark.parametrize("rules, free_next", [(TransferRules(), 3), (TransferRules(max_banked=2, chips_keep_free_transfers=False), 1)])
def test_blank_gameweek_favours_a_free_hit_over_a_wildcard(rules, free_next):
    last = {}
    per_match_predictions(pool(), last)
    _, _, state = make_transfers(None, pool(), rules)
    state.free_transfers = 3
    preds = blank_week(state)
    base = make_transfers(state, preds, rules)
    options = chip_options(state, preds, per_match_predictions(preds, last), rules, base)

    # blank starters replaced (~1 point each) beyond the 3 free transfers
    assert options["free_hit"].gain > 2
    # a wildcard's squad is kept, so blanking players only count half against it
    assert 0 <= options["wildcard"].gain < 0.6 * options["free_hit"].gain
    # the free hit squad reverts next week; transfers kept from 2024-25, reset to one before
    assert set(options["free_hit"].state.owned.player_id) == set(state.owned.player_id)
    assert options["free_hit"].state.free_transfers == free_next
    assert options["wildcard"].state.free_transfers == free_next


def test_triple_captain_and_bench_boost_gains_come_from_the_normal_pick():
    _, _, state = make_transfers(None, pool(), TransferRules())
    preds = pool()
    base = make_transfers(state, preds, TransferRules())
    options = chip_options(state, preds, preds, TransferRules(), base)
    result = base[0]
    points = preds.set_index("player_id").predicted_points
    assert options["triple_captain"].gain == pytest.approx(points[result["captain"]])
    assert options["bench_boost"].gain == pytest.approx(points[result["bench"]].sum())


def test_first_week_offers_only_triple_captain_and_bench_boost():
    base = make_transfers(None, pool(), TransferRules())
    assert set(chip_options(None, pool(), pool(), TransferRules(), base)) == {"triple_captain", "bench_boost"}


# --- a whole season ----------------------------------------------------------

def test_backtest_plays_every_chip_once_in_its_window(monkeypatch):
    rng = np.random.default_rng(0)
    weeks = range(2, 39)
    phm = pd.DataFrame([(gw, pid) for gw in range(1, 39) for pid in range(30)], columns=["round", "player_id"])
    phm = phm.assign(season="2025-26", next_week_fixture_count=1,
                     round_points=rng.integers(0, 10, len(phm)), round_minutes=90)
    week_points = {gw: rng.uniform(1, 8, 30) for gw in weeks}

    def fake_predict_week(phm, params, model_num, feature_gw, season):
        return pool(points=dict(enumerate(week_points[feature_gw + 1])))

    monkeypatch.setattr(simulation, "predict_week", fake_predict_week)
    gws, picks, _ = simulation.backtest(phm, {}, 8, "2025-26", weeks, {}, strategies={"chips": Strategy(chips=True)})

    played = gws.dropna(subset=["chip"])
    assert played.gameweek.is_unique  # one chip a week
    for half, (first, last) in enumerate([(1, 19), (20, 38)]):
        in_half = played[played.gameweek.between(first, last)]
        assert sorted(in_half.chip) == sorted(CHIPS), f"half {half + 1}"
    tc_week = played.loc[played.chip == "triple_captain", "gameweek"].iloc[0]
    assert picks.loc[(picks.gameweek == tc_week), "multiplier"].max() == 3
    bb_week = played.loc[played.chip == "bench_boost", "gameweek"].iloc[0]
    assert picks.loc[(picks.gameweek == bb_week), "counted"].all()


def test_wildcard_doesnt_leave_blanking_players_in_the_team():
    rules = TransferRules()
    last = {}
    per_match_predictions(pool(), last)
    _, _, state = make_transfers(None, pool(), rules)
    # Five owned defenders blank this week. Per match they're worth 1.8, more
    # than anyone available (1.0-1.3), but half of that is less. A wildcard
    # picked on per-match points alone would keep all five, so three would
    # have to start this week (the bench only holds two defenders).
    preds = pool()
    blanks = preds[preds.player_id.isin(state.owned.player_id) & (preds.position != "Goalkeeper")].player_id[:5]
    last.update({pid: 1.8 for pid in blanks})
    preds.loc[preds.player_id.isin(blanks), ["fixtures", "predicted_points"]] = [0, 0.0]
    base = make_transfers(state, preds, rules)
    wildcard = chip_options(state, preds, per_match_predictions(preds, last), rules, base)["wildcard"].result
    assert not set(wildcard["starters"]) & set(blanks)
