"""Walk-forward simulation of an FPL manager: predictions, transfers, chips and scoring.

The ``app_data`` pipeline (``pipelines/app``) uses this to pick next
gameweek's team and to backtest past gameweeks. Every decision uses only what
a manager would have known before the deadline: the model for week t+1 is
trained on rows up to week t, and a chip's timing is judged against gains seen
in earlier weeks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.base import clone

from fpl_modelling.ModelConfig import load_model_config
from fpl_modelling.pipelines.data_preprocessing.data_processing_nodes import (
    eng_rolling_avg_features,
    filter_players_training_data,
    train_test_split_by_gw,
)
from fpl_modelling.pipelines.optimisation.MultiWeekTransferOptimizer import MultiWeekTransferOptimizer
from fpl_modelling.pipelines.optimisation.TeamOptimizer import TeamOptimizer
from fpl_modelling.pipelines.optimisation.TransferOptimizer import TransferOptimizer

logger = logging.getLogger(__name__)

# First target gameweek for backtests. Rows for week t predict week t+1, so
# GW1 can never be predicted. With an earlier season to train on, a season
# starts at GW2; the earliest season loaded has nothing to train on until GW1
# has a target (GW2's points), so it starts at GW3.
FIRST_GW = 2
FIRST_GW_WITHOUT_HISTORY = 3
LAST_GW = 38
HALF_SEASON_GW = 19  # last gameweek of the first half, for chips

MIN_STARTERS = {"Goalkeeper": 1, "Defender": 3, "Midfielder": 2, "Forward": 1}


# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------

def _fit_week(phm: pd.DataFrame, params: dict, model_num: int, feature_gw: int, season: str):
    """A model trained on everything up to ``feature_gw`` of ``season``, its features, and that week's rows."""
    model_config = params["model_config"]
    visible = phm[(phm["season"] < season) | ((phm["season"] == season) & (phm["round"] <= feature_gw))]
    df = filter_players_training_data(visible, model_config, model_num)
    df = eng_rolling_avg_features(df, params["rolling_features"])
    X_train, y_train, _, _, df_test, _ = train_test_split_by_gw(
        model_num, df, model_config, feature_gw, season=season
    )
    pipeline, features = load_model_config(model_config, model_num)
    return clone(pipeline).fit(X_train, y_train), features, df_test


def predict_week(phm: pd.DataFrame, params: dict, model_num: int, feature_gw: int, season: str) -> pd.DataFrame:
    """Train on everything up to ``feature_gw`` of ``season`` and predict the week after, per player.

    ``phm`` holds every season (``players_hist_merged_all``). Training uses all
    earlier seasons plus ``season`` up to ``feature_gw``; nothing from the target
    week or any later season is visible. Players whose team has no fixture next
    week are kept (so a squad that owns them can be scored) with 0 predicted
    points; ``fixtures`` says how many games each player has.
    """
    model, features, df_test = _fit_week(phm, params, model_num, feature_gw, season)
    return _per_player(df_test, model.predict(df_test[features]))


# The features describing next week's fixtures; everything else describes the player's past.
FIXTURE_FEATURES = ["next_week_fixture_count", "next_week_opponent_team_name", "next_week_is_home",
                    "next_week_opp_xg_for", "next_week_opp_xg_against"]


def with_fixtures(rows: pd.DataFrame, team_fixtures: pd.DataFrame, season: str, gw: int) -> pd.DataFrame:
    """``rows`` (one week's feature rows) with the fixture features of gameweek ``gw`` instead.

    ``team_fixtures`` has a row per team per match (``season``, ``gameweek``,
    ``team_id``, ``opponent_id``, ``opponent_name``, ``is_home``). As in the
    feature SQL, a double gameweek takes the lower opponent ID's name, is home
    if either match is, and averages the opponents' xG form; the form is each
    team's as of ``rows``' week (``team_xg_for``/``team_xg_against``), the
    latest known.
    """
    form = rows.groupby("team_id")[["team_xg_for", "team_xg_against"]].first()
    fx = team_fixtures[(team_fixtures["season"] == season) & (team_fixtures["gameweek"] == gw)]
    opp = form.reindex(fx["opponent_id"].to_numpy())
    fx = fx.assign(opp_xg_for=opp["team_xg_for"].to_numpy(), opp_xg_against=opp["team_xg_against"].to_numpy())
    names = dict(zip(fx["opponent_id"], fx["opponent_name"]))
    by_team = fx.groupby("team_id").agg(
        count=("opponent_id", "size"), opponent_id=("opponent_id", "min"), is_home=("is_home", "max"),
        opp_xg_for=("opp_xg_for", "mean"), opp_xg_against=("opp_xg_against", "mean"),
    )
    team = rows["team_id"]
    return rows.assign(
        next_week_fixture_count=team.map(by_team["count"]).fillna(0).astype(int),
        # object dtype even when nobody plays (e.g. a postponed gameweek), as in training
        next_week_opponent_team_name=team.map(by_team["opponent_id"].map(names)).astype(object),
        next_week_is_home=team.map(by_team["is_home"]).astype(float),
        next_week_opp_xg_for=team.map(by_team["opp_xg_for"]),
        next_week_opp_xg_against=team.map(by_team["opp_xg_against"]),
    )


def predict_weeks(phm: pd.DataFrame, team_fixtures: pd.DataFrame, params: dict, model_num: int,
                  feature_gw: int, season: str, weeks: int) -> list[pd.DataFrame]:
    """Predictions for the ``weeks`` gameweeks after ``feature_gw`` (stopping at GW38), from one model.

    The first is ``predict_week``'s. Later weeks reuse the same rows (form,
    playing time and injury flags as known now) with that week's fixtures
    swapped in (``with_fixtures``).
    """
    model, features, df_test = _fit_week(phm, params, model_num, feature_gw, season)
    out = [_per_player(df_test, model.predict(df_test[features]))]
    for gw in range(feature_gw + 2, min(feature_gw + weeks, LAST_GW) + 1):
        later = with_fixtures(df_test, team_fixtures, season, gw)
        out.append(_per_player(later, model.predict(later[features])))
    return out


def _per_player(df_test: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    df_test = df_test.assign(predicted_next_round_points=predicted)
    df_test.loc[df_test["next_week_fixture_count"] == 0, "predicted_next_round_points"] = 0.0
    return (
        df_test.groupby(["player_id", "player_name"], as_index=False)
        .agg(
            predicted_points=("predicted_next_round_points", "sum"),
            position=("position_name", "first"),
            team=("players_team", "first"),
            team_id=("team_id", "first"),
            opponent=("next_week_opponent_team_name", "first"),
            is_home=("next_week_is_home", "first"),
            fixtures=("next_week_fixture_count", "first"),
            price=("transfer_cost", "first"),
            chance_of_playing=("next_week_chance_of_playing", "first"),
        )
    )


def _optimiser_frame(preds: pd.DataFrame) -> pd.DataFrame:
    return preds.rename(columns={"price": "transfer_cost", "position": "position_name"})


def best_squad(preds: pd.DataFrame, budget: float = 100.0) -> dict:
    """The best 15 from scratch among players with a fixture, keyed by ``player_id``."""
    playing = _optimiser_frame(preds[preds["fixtures"] > 0])
    result = TeamOptimizer(playing, kpi_col="predicted_points", key_col="player_id").solve(
        budget=budget, print_sol=False
    )
    if result is None:
        raise RuntimeError(f"No valid squad from {len(playing)} players with a fixture")
    return result


def pick_team(phm: pd.DataFrame, params: dict, model_num: int, feature_gw: int, season: str):
    """Pick the best squad from scratch for the week after ``feature_gw``.

    Returns the optimiser result (players identified by ``player_id``) and the
    per-player predictions for players with a fixture.
    """
    preds = predict_week(phm, params, model_num, feature_gw, season)
    return best_squad(preds), preds[preds["fixtures"] > 0]


def pick_xi(squad_ids, candidates: pd.DataFrame) -> dict:
    """The best starting XI, captain and vice-captain from a fixed 15 on ``candidates``' predicted points."""
    squad = candidates[candidates["player_id"].isin(squad_ids)]
    current = squad[["player_id"]].assign(now_cost=squad["price"])
    result = TransferOptimizer(
        _optimiser_frame(squad), current, kpi_col="predicted_points", key_col="player_id"
    ).solve_transfers(budget=0, free_transfers=0, max_transfers=0, points_penalty_per_transfer=0)
    if result is None:
        raise RuntimeError("Couldn't pick a starting XI")
    return result


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TransferRules:
    """FPL's transfer rules. The defaults are 2024-25 onwards; see ``season_rules``."""
    budget: float = 100.0
    free_per_week: int = 1
    max_banked: int = 5
    hit: int = 4             # points lost per transfer beyond the free ones
    max_transfers: int = 15
    horizon: float = 1.0     # single-week picker: weeks a transfer's gain is assumed to last (hit / horizon)
    chips_keep_free_transfers: bool = True  # banked free transfers survive a wildcard or free hit


CHIPS = ("wildcard", "free_hit", "bench_boost", "triple_captain")


@dataclass(frozen=True)
class ChipSlot:
    """One chip and the gameweeks it can be played in."""
    chip: str
    first_gw: int
    last_gw: int


def season_rules(season: str) -> tuple[TransferRules, tuple[ChipSlot, ...]]:
    """FPL's transfer rules and chips for ``season``.

    - Chips from 2025-26: each chip twice, once per half of the season
      (GW1-19 and GW20-38).
    - Chips before 2025-26: two wildcards (one per half) and one free hit,
      bench boost and triple captain for the whole season. The first
      wildcard's deadline moved by a week or two between seasons; GW19 is used
      for all of them. 2024-25's one-off assistant manager chip isn't modelled.
    - Transfers from 2024-25: up to five free transfers can be banked, and
      banked transfers survive a wildcard or free hit. Before, the limit was
      two and those chips reset them to one.
    """
    halves = ((1, HALF_SEASON_GW), (HALF_SEASON_GW + 1, LAST_GW))
    if season >= "2025-26":
        chips = tuple(ChipSlot(chip, first, last) for first, last in halves for chip in CHIPS)
    else:
        chips = (tuple(ChipSlot("wildcard", first, last) for first, last in halves)
                 + tuple(ChipSlot(chip, 1, LAST_GW) for chip in CHIPS[1:]))
    if season >= "2024-25":
        return TransferRules(), chips
    return TransferRules(max_banked=2, chips_keep_free_transfers=False), chips


# --------------------------------------------------------------------------
# Transfers
# --------------------------------------------------------------------------

@dataclass
class SquadState:
    """A manager's squad between gameweeks: what they own, paid, and have in the bank."""
    owned: pd.DataFrame      # player_id, player_name, position, team_id, purchase_price, price
    bank: float
    free_transfers: int


def make_transfers(state: SquadState | None, preds: pd.DataFrame, rules: TransferRules,
                   future: list[pd.DataFrame] = (), weights=None):
    """Choose this week's transfers, starting XI and captain.

    With no ``state`` (the first week) the squad is picked from scratch for
    free. Otherwise, with no ``future``, the solver maximises this week's
    predicted points minus ``rules.hit / rules.horizon`` per transfer beyond
    the free ones. With ``future`` (predictions for the following weeks) it
    plans transfers over all of them (``plan_transfers``) and makes the first
    week's. Points actually deducted are always ``rules.hit`` per extra
    transfer. Returns the optimiser result (with ``hit_points``,
    ``transfers`` and ``transferred_in``/``transferred_out``), the
    candidates it chose from, and the state for next week.
    """
    if state is None:
        result = best_squad(preds, rules.budget)
        squad = preds[preds["player_id"].isin(result["squad"])]
        owned = squad[["player_id", "player_name", "position", "team_id", "price"]].assign(
            purchase_price=squad["price"]
        )
        result.update(transfers=0, hit_points=0, transferred_in=[], transferred_out=[])
        new_state = SquadState(owned, round(rules.budget - result["total_cost"], 1), rules.free_per_week)
        return result, preds, new_state

    # Owned players with no row this week (e.g. they've left the league) stay
    # in the squad on 0 points at their last known price until sold.
    gone = state.owned[~state.owned["player_id"].isin(preds["player_id"])]
    candidates = pd.concat(
        [preds, gone[["player_id", "player_name", "position", "team_id", "price"]].assign(predicted_points=0.0, fixtures=0)],
        ignore_index=True,
    ) if len(gone) else preds.reset_index(drop=True)
    current = state.owned[["player_id", "purchase_price"]].merge(
        candidates[["player_id", "price"]], on="player_id"
    ).rename(columns={"price": "now_cost"})

    if len(future):
        result = plan_transfers(state, candidates, current, future, rules, weights)
    else:
        optimiser = TransferOptimizer(_optimiser_frame(candidates), current, kpi_col="predicted_points", key_col="player_id")
        result = optimiser.solve_transfers(
            budget=state.bank,
            free_transfers=state.free_transfers,
            max_transfers=rules.max_transfers,
            points_penalty_per_transfer=rules.hit / rules.horizon,
        )
    if result is None:
        raise RuntimeError("Transfer optimisation failed")

    n = result["num_transfers"]
    extra = max(0, n - state.free_transfers)
    result.update(transfers=n, hit_points=extra * rules.hit, total_cost=None)

    kept = state.owned[~state.owned["player_id"].isin(result["transferred_out"])]
    bought = candidates[candidates["player_id"].isin(result["transferred_in"])]
    owned = pd.concat([
        kept.drop(columns="price").merge(candidates[["player_id", "price"]], on="player_id"),
        bought[["player_id", "player_name", "position", "team_id", "price"]].assign(purchase_price=bought["price"]),
    ], ignore_index=True)
    bank = round(state.bank - result["net_spent"], 1)
    free = min(rules.max_banked, max(state.free_transfers - n, 0) + rules.free_per_week)
    result["total_cost"] = float(owned["price"].sum())
    return result, candidates, SquadState(owned, bank, free)


SHORTLIST_PER_POSITION = 25   # best candidates per position kept for the multi-week solver
CHEAPEST_PER_POSITION = 5     # plus the cheapest, to fill the bench within budget


def _shortlist(candidates: pd.DataFrame, value: np.ndarray, owned) -> np.ndarray:
    """Rows worth considering: owned players, the best per position on ``value``, and the cheapest."""
    keep = candidates["player_id"].isin(owned).to_numpy()
    for _, group in candidates.assign(_value=value).groupby("position"):
        keep[candidates.index.get_indexer(group.nlargest(SHORTLIST_PER_POSITION, "_value").index)] = True
        keep[candidates.index.get_indexer(group.nsmallest(CHEAPEST_PER_POSITION, "price").index)] = True
    return keep


def plan_transfers(state: SquadState, candidates: pd.DataFrame, current: pd.DataFrame,
                   future: list[pd.DataFrame], rules: TransferRules, weights=None) -> dict:
    """This week's transfers from a plan over this week and the ``future`` ones.

    ``weights`` (one per week, default 1) discount later weeks, whose
    predictions are less certain. The plan's first-week squad gets its XI and
    captain from ``pick_xi``, as the single-week picker would. The result
    has the same keys as ``TransferOptimizer.solve_transfers``, plus ``plan``.
    """
    candidates = candidates.reset_index(drop=True)
    later = [candidates["player_id"].map(dict(zip(f["player_id"], f["predicted_points"]))).fillna(0.0)
             for f in future]
    points = np.column_stack([candidates["predicted_points"].to_numpy()] + [p.to_numpy() for p in later])
    weights = np.ones(points.shape[1]) if weights is None else np.asarray(weights[: points.shape[1]], dtype=float)
    keep = _shortlist(candidates, points @ weights, state.owned["player_id"])

    optimiser = MultiWeekTransferOptimizer(_optimiser_frame(candidates[keep]), points[keep], current)
    plan = optimiser.solve(bank=state.bank, free_transfers=state.free_transfers, weights=weights,
                           hit=rules.hit, free_per_week=rules.free_per_week, max_banked=rules.max_banked,
                           max_transfers=rules.max_transfers)
    if plan is None:
        return None
    week = plan["weeks"][0]
    result = pick_xi(week["squad"], candidates)
    net_spent = (sum(optimiser.buy[p] for p in week["transferred_in"])
                 - sum(optimiser.sell[p] for p in week["transferred_out"]))
    result.update(transferred_in=week["transferred_in"], transferred_out=week["transferred_out"],
                  num_transfers=week["transfers"], net_spent=round(net_spent, 1), plan=plan)
    return result


# --------------------------------------------------------------------------
# Chips
# --------------------------------------------------------------------------

MIN_CHIP_HISTORY = 5  # weeks of gains needed before a chip is played early


@dataclass
class ChipOption:
    """What playing a chip this week would do."""
    gain: float              # predicted points gained over the normal pick
    result: dict             # the pick to use if it's played
    candidates: pd.DataFrame
    state: SquadState        # squad state for next week if it's played


def per_match_predictions(preds: pd.DataFrame, last: dict) -> pd.DataFrame:
    """``preds`` with predicted points per match instead of per gameweek.

    Evens out blank and double gameweeks, to judge a squad's long-run
    strength. A player without a fixture this week gets their last per-match
    prediction from ``last`` (player_id -> points), which is updated in place.
    """
    playing = preds["fixtures"] > 0
    last.update(zip(preds.loc[playing, "player_id"],
                    preds.loc[playing, "predicted_points"] / preds.loc[playing, "fixtures"]))
    return preds.assign(predicted_points=preds["player_id"].map(last).fillna(0.0))


def chip_options(state: SquadState | None, preds: pd.DataFrame, per_match: pd.DataFrame,
                 rules: TransferRules, base) -> dict[str, ChipOption]:
    """What each chip would do this week, compared with the normal transfers in ``base``.

    ``base`` is ``make_transfers(state, preds, rules)``. Predicted gains:

    - triple captain: the captain's predicted points (counted a third time);
    - bench boost: the bench's predicted points;
    - free hit: the best squad for this week with unlimited free transfers,
      minus the normal pick net of hits. The squad reverts next week;
    - wildcard: unlimited free transfers too, but the squad is kept, so it's
      chosen on the average of this week's predictions and ``per_match`` ones
      (a typical week): a player who blanks this week counts at half value, a
      double-gameweek player at 1.5 times. The gain is how much better its
      best XI is on that measure than the squad after normal transfers, plus
      any hit the normal transfers would have taken. This week's XI and
      captain are then picked from it on this week's predictions.

    In the first week the squad is picked from scratch anyway, so only the
    triple captain and bench boost are available.
    """
    result, candidates, next_state = base
    points = candidates.set_index("player_id")["predicted_points"]
    options = {
        "triple_captain": ChipOption(float(points[result["captain"]]), result, candidates, next_state),
        "bench_boost": ChipOption(float(points[result["bench"]].sum()), result, candidates, next_state),
    }
    if state is None:
        return options

    free_next = state.free_transfers if rules.chips_keep_free_transfers else rules.free_per_week
    unlimited = replace(state, free_transfers=rules.max_transfers)

    free_hit, fh_candidates, _ = make_transfers(unlimited, preds, rules)
    options["free_hit"] = ChipOption(
        free_hit["expected_points"] - (result["expected_points"] - result["hit_points"]),
        free_hit, fh_candidates, replace(state, free_transfers=free_next),
    )

    # Picking on per-match predictions alone filled squads with players
    # blanking this week (11 of 15 in 2023-24's GW29).
    two_weeks = preds.assign(predicted_points=(preds["predicted_points"] + per_match["predicted_points"]) / 2)
    wildcard, wc_candidates, wc_state = make_transfers(unlimited, two_weeks, rules)
    normal_two_weeks = pick_xi(result["squad"], wc_candidates)
    this_week = pick_xi(wildcard["squad"], candidates)
    wildcard_week = {**wildcard, **{k: this_week[k] for k in
                                    ("starters", "bench", "captain", "vice_captain", "formation", "expected_points")}}
    options["wildcard"] = ChipOption(
        wildcard["expected_points"] - normal_two_weeks["expected_points"] + result["hit_points"],
        wildcard_week, candidates, replace(wc_state, free_transfers=free_next),
    )
    return options


def stopping_value(history: np.ndarray, weeks: int) -> float:
    """What holding a chip for ``weeks`` more weeks is worth, if each week's gain is a draw from ``history``.

    The optimal-stopping recursion: with no weeks left, waiting is worth
    nothing (-inf, so play now); with one, it's worth the average gain; each
    extra week makes it worth E[max(gain, value of waiting one week fewer)].
    Playing the chip now is best when this week's gain is at least this value.
    """
    value = -np.inf
    for _ in range(weeks):
        value = float(np.mean(np.maximum(history, value)))
    return value


def choose_chip(gw: int, gains: dict[str, float], unused, history: pd.DataFrame,
                min_history: int = MIN_CHIP_HISTORY) -> tuple[ChipSlot | None, float]:
    """Pick at most one chip to play in ``gw``.

    ``gains`` is each chip's predicted gain this week; ``unused`` the
    ``ChipSlot``s not yet played. ``history`` has a row per earlier week with
    ``gameweek`` and ``gain_<chip>`` columns; a chip is judged only against the
    weeks of its own window (e.g. GW20-38 for a second-half chip), from
    earlier seasons and earlier in this one.

    A chip's weeks to wait are the weeks left in its window, less one for
    every other open chip whose window ends no later (only one chip can be
    played a week). It's a candidate if its gain is at least
    ``stopping_value`` for those weeks, so with none to spare it has to be
    played. It isn't played early on fewer than ``min_history`` weeks of
    history. Of the candidates, the one that beats its threshold by the most
    points is played. Returns that slot (or None) and its threshold.
    """
    open_slots = [s for s in unused if s.first_gw <= gw <= s.last_gw]
    best, best_key, best_threshold = None, None, np.nan
    for slot in open_slots:
        gain = gains.get(slot.chip, np.nan)
        if not np.isfinite(gain):
            continue
        others = sum(1 for o in open_slots if o != slot and o.last_gw <= slot.last_gw)
        weeks = max(0, slot.last_gw - gw - others)
        in_window = history["gameweek"].between(slot.first_gw, slot.last_gw)
        past = history.loc[in_window, f"gain_{slot.chip}"].dropna().to_numpy()
        if weeks > 0 and len(past) < min_history:
            continue
        threshold = stopping_value(past, weeks)
        if gain < threshold:
            continue
        key = (gain - threshold, gain)
        if best_key is None or key > best_key:
            best, best_key, best_threshold = slot, key, threshold
    return best, best_threshold


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_pick(squad: pd.DataFrame, captain, vice_captain, key: str = "player_name",
               captain_multiplier: int = 2, bench_boost: bool = False) -> pd.DataFrame:
    """Score a squad against actual results using FPL's automatic-substitution rules.

    ``squad`` has one row per player with columns ``player_name``, ``position``,
    ``is_starter``, ``predicted_points``, ``actual_points`` and ``actual_minutes``.
    Returns ``squad`` with ``counted`` (the player's points count) and
    ``multiplier`` (``captain_multiplier`` for whoever ends up as captain)
    columns added.

    Substitution rules: a starter with 0 minutes is replaced by the first bench
    player (bench ordered by predicted points) who played and keeps the
    formation valid. A goalkeeper can only be replaced by the bench
    goalkeeper. The captain's points are multiplied (3 with a triple
    captain); if the captain didn't play, the vice-captain's are. With a
    bench boost all 15 count and there are no substitutions. ``captain`` and
    ``vice_captain`` are values of the ``key`` column.
    """
    squad = squad.copy()
    played = squad["actual_minutes"] > 0
    if bench_boost:
        squad["counted"] = True
    else:
        squad["counted"] = squad["is_starter"]
        bench = squad[~squad["is_starter"] & played].sort_values("predicted_points", ascending=False)
        used = set()

        for idx in squad.index[squad["is_starter"] & ~played]:
            pos = squad.at[idx, "position"]
            for b_idx, b in bench.iterrows():
                if b_idx in used:
                    continue
                if (pos == "Goalkeeper") != (b["position"] == "Goalkeeper"):
                    continue
                trial = squad["counted"].copy()
                trial[idx], trial[b_idx] = False, True
                counts = squad.loc[trial, "position"].value_counts()
                if all(counts.get(p, 0) >= n for p, n in MIN_STARTERS.items()):
                    squad["counted"] = trial
                    used.add(b_idx)
                    break

    squad["multiplier"] = squad["counted"].astype(int)
    for name in (captain, vice_captain):
        row = squad[key] == name
        if (played & row).any():
            squad.loc[row, "multiplier"] = captain_multiplier
            break
    return squad


CHIP_SCORING = {"triple_captain": {"captain_multiplier": 3}, "bench_boost": {"bench_boost": True}}


def _squad_frame(result: dict, predictions: pd.DataFrame) -> pd.DataFrame:
    squad = predictions[predictions["player_id"].isin(result["squad"])].copy()
    squad["is_starter"] = squad["player_id"].isin(result["starters"])
    squad["is_captain"] = squad["player_id"] == result["captain"]
    squad["is_vice_captain"] = squad["player_id"] == result["vice_captain"]
    squad["transferred_in"] = squad["player_id"].isin(result.get("transferred_in", []))
    return squad


def _score(result: dict, candidates: pd.DataFrame, chip: str | None = None) -> tuple[pd.DataFrame, int]:
    """The scored squad and its points net of hits. Players with no row that week score 0."""
    candidates = candidates.fillna({"actual_points": 0, "actual_minutes": 0})
    squad = score_pick(_squad_frame(result, candidates), result["captain"], result["vice_captain"],
                       key="player_id", **CHIP_SCORING.get(chip, {}))
    return squad, int((squad["actual_points"] * squad["multiplier"]).sum()) - result["hit_points"]


def _actuals(phm: pd.DataFrame, season: str, gw: int) -> pd.DataFrame:
    """Points and minutes per player in gameweek ``gw`` of ``season`` (one row per player per gameweek)."""
    rows = phm[(phm["season"] == season) & (phm["round"] == gw)]
    return rows[["player_id", "round_points", "round_minutes"]].rename(
        columns={"round_points": "actual_points", "round_minutes": "actual_minutes"}
    )


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Strategy:
    transfers: bool = True   # False: a new squad from scratch every week, ignoring transfers
    chips: bool = False
    horizon: int = 1         # weeks transfers are planned over (1: this week only)
    decay: float = 1.0       # weight of each later week relative to the one before

    def weights(self) -> list[float]:
        return [self.decay ** k for k in range(self.horizon)]


STRATEGIES = {
    "chips": Strategy(chips=True),
    "transfers": Strategy(),
    "free_rebuild": Strategy(transfers=False),
}

CHIP_HISTORY_COLS = ["season", "gameweek"] + [f"gain_{c}" for c in CHIPS]


def chip_history(gameweeks: pd.DataFrame) -> pd.DataFrame:
    """The weekly chip gains from a backtest's gameweek rows, for judging later chips."""
    if gameweeks is None or "gain_wildcard" not in gameweeks:
        return pd.DataFrame(columns=CHIP_HISTORY_COLS)
    return gameweeks.loc[gameweeks["strategy"] == "chips", CHIP_HISTORY_COLS].reset_index(drop=True)


def backtest(phm: pd.DataFrame, params: dict, model_num: int, season: str,
             target_gws: range, averages: dict[int, tuple[float, float]],
             strategies: dict[str, Strategy] = STRATEGIES, past_chip_gains: pd.DataFrame | None = None,
             team_fixtures: pd.DataFrame | None = None):
    """Walk forward through ``season``: for each target gameweek, train only on earlier data.

    The model is trained once per week and each strategy picks from the same
    predictions:

    - ``"chips"`` plays the season as a manager would: a free squad in the
      first week, then the season's transfer rules (``season_rules``) with
      hits deducted, and each chip played when ``choose_chip`` says so.
      ``past_chip_gains`` (``chip_history`` of earlier seasons) seeds the
      history chips are judged against.
    - ``"transfers"`` is the same without chips.
    - ``"free_rebuild"`` picks the best squad from scratch every week.

    A strategy with ``horizon`` > 1 plans its transfers over that many weeks
    (``plan_transfers``), which needs ``team_fixtures`` for the later weeks.

    ``averages`` maps gameweek -> (average manager score, highest score);
    missing gameweeks get NaN. Returns gameweek, pick and player frames whose
    rows carry a ``strategy`` column. For the chips strategy the gameweek rows
    also hold every chip's predicted gain (``gain_<chip>``) and actual gain
    that week (``actual_gain_<chip>``; for a wildcard, that week only).
    """
    rules, slots = season_rules(season)
    gw_rows, pick_rows, player_rows = [], [], []
    states = dict.fromkeys(strategies)
    unused = {name: list(slots) if s.chips else [] for name, s in strategies.items()}
    history = chip_history(None) if past_chip_gains is None else past_chip_gains[CHIP_HISTORY_COLS]
    season_gains = {name: [] for name in strategies}
    last_per_match = {}
    horizon = max((s.horizon for s in strategies.values() if s.transfers), default=1)
    if horizon > 1 and team_fixtures is None:
        raise ValueError("Planning over several weeks needs team_fixtures")

    for target_gw in target_gws:
        # Skip a gameweek with no matches (2022-23 GW7 was postponed entirely),
        # and the one after it: there's no previous week's data to predict from.
        latest = phm[(phm["season"] == season) & (phm["round"] == target_gw - 1)]
        if not (latest["next_week_fixture_count"] > 0).any():
            logger.info("Skipping %s GW%d: no matches that week or the week before", season, target_gw)
            continue
        logger.info("Backtesting %s GW%d", season, target_gw)
        if horizon > 1:
            weekly = predict_weeks(phm, team_fixtures, params, model_num, target_gw - 1, season, horizon)
            preds, later = weekly[0], weekly[1:]
        else:
            preds, later = predict_week(phm, params, model_num, target_gw - 1, season), []
        preds = preds.merge(_actuals(phm, season, target_gw), on="player_id", how="left")
        preds[["actual_points", "actual_minutes"]] = preds[["actual_points", "actual_minutes"]].fillna(0)
        player_rows.append(preds[preds["fixtures"] > 0].assign(season=season, gameweek=target_gw))
        per_match = per_match_predictions(preds, last_per_match)
        avg, highest = averages.get(target_gw, (np.nan, np.nan))
        mae = float(np.mean(np.abs(preds.loc[preds["fixtures"] > 0, "predicted_points"]
                                   - preds.loc[preds["fixtures"] > 0, "actual_points"])))

        for name, strategy in strategies.items():
            chip, chip_cols = None, {}
            if not strategy.transfers:
                result, candidates = best_squad(preds), preds
                result.update(transfers=np.nan, hit_points=0)
            else:
                previous = states[name]
                base = make_transfers(previous, preds, rules, later[: strategy.horizon - 1], strategy.weights())
                result, candidates, states[name] = base
                if strategy.chips:
                    options = chip_options(previous, preds, per_match, rules, base)
                    gains = {c: options[c].gain if c in options else np.nan for c in CHIPS}
                    judged_on = pd.concat([history, pd.DataFrame(season_gains[name], columns=CHIP_HISTORY_COLS)],
                                          ignore_index=True)
                    slot, threshold = choose_chip(target_gw, gains, unused[name], judged_on)
                    season_gains[name].append({"season": season, "gameweek": target_gw,
                                               **{f"gain_{c}": g for c, g in gains.items()}})

                    _, base_points = _score(result, candidates)
                    actual = {c: _score(o.result, o.candidates, c)[1] - base_points for c, o in options.items()}
                    if slot is not None:
                        chip = slot.chip
                        unused[name].remove(slot)
                        option = options[chip]
                        result, candidates, states[name] = option.result, option.candidates, option.state
                        logger.info("%s GW%d: %s, predicted gain %.1f (threshold %.1f), actual %+d",
                                    season, target_gw, chip, gains[chip], threshold, actual[chip])
                    chip_cols = {
                        "chip_threshold": threshold if chip else np.nan,
                        "chip_predicted_gain": gains[chip] if chip else np.nan,
                        "chip_actual_gain": actual[chip] if chip else np.nan,
                        **{f"gain_{c}": g for c, g in gains.items()},
                        **{f"actual_gain_{c}": actual.get(c, np.nan) for c in CHIPS},
                    }

            squad, points = _score(result, candidates, chip)
            pick_rows.append(squad.assign(season=season, gameweek=target_gw, strategy=name, chip=chip))
            extra_predicted = gains[chip] if chip in CHIP_SCORING else 0.0
            gw_rows.append({
                "season": season,
                "gameweek": target_gw,
                "strategy": name,
                "model_points": points,
                "model_predicted_points": float(result["expected_points"]) + extra_predicted - result["hit_points"],
                "average_manager_points": avg,
                "highest_points": highest,
                "player_mae": mae,
                "captain": squad.loc[squad["is_captain"], "player_name"].iloc[0],
                "captain_points": int(squad.loc[squad["is_captain"], "actual_points"].sum()),
                "chip": chip,
                "transfers": result["transfers"],
                "hit_points": result["hit_points"],
                "free_transfers_next": states[name].free_transfers if strategy.transfers else np.nan,
                "bank": states[name].bank if strategy.transfers else np.nan,
                "squad_cost": float(result["total_cost"]),
                "formation": result["formation"],
                **chip_cols,
            })

    return pd.DataFrame(gw_rows), pd.concat(pick_rows), pd.concat(player_rows)
