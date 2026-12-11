"""Runs the modelling-table SQL from the catalog against a tiny synthetic league."""
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import yaml

CATALOG = Path(__file__).resolve().parents[1] / "conf/base/catalog/query_tables.yml"


def sql():
    return yaml.safe_load(CATALOG.read_text())["_players_hist_merged_sql"] + "\nORDER BY ph.season, ph.player_id, ph.round"


# Season 2025-26: three teams, one player each.
#   GW1: Ars (1) v Bur (2)     Che (3) blank
#   GW2: Bur (2) v Che (3)     Ars blank
#   GW3: Ars (1) v Che (3)     Bur blank
FIXTURES = [  # season, id, gameweek, team_h, team_a, team_h_score, team_a_score
    ("2025-26", 1, 1, 1, 2, 2, 0),
    ("2025-26", 2, 2, 2, 3, 1, 1),
    ("2025-26", 3, 3, 1, 3, 0, 0),
    ("2024-25", 1, 1, 1, 2, 1, 0),
    ("2024-25", 2, 2, 2, 1, 0, 3),
]
TEAM_OF = {10: 1, 11: 2, 12: 3, 7: 1}   # player_id -> team (2025-26 ids 10-12; 7 is player 10 last season)
CODE_OF = {10: 500, 11: 501, 12: 502, 7: 500}
XG = {  # (season, fixture, player) -> xG
    ("2025-26", 1, 10): 1.5, ("2025-26", 1, 11): 0.3,
    ("2025-26", 2, 11): 1.0, ("2025-26", 2, 12): 0.8,
    ("2025-26", 3, 10): 0.6, ("2025-26", 3, 12): 0.2,
    ("2024-25", 1, 7): 0.9, ("2024-25", 2, 7): 2.1,
}
POINTS = {("2024-25", 1, 7): 6, ("2024-25", 2, 7): 12}
# 2025-26 flags as shown before each gameweek's deadline: (gameweek, player) -> (status, chance)
AVAILABILITY = {(2, 11): ("d", 75), (3, 11): ("i", 0), (3, 12): ("a", 100)}


def build_db():
    con = sqlite3.connect(":memory:")
    fx = pd.DataFrame(FIXTURES, columns=["season", "id", "gameweek", "team_h", "team_a", "team_h_score", "team_a_score"])
    fx.to_sql("fixtures", con, index=False)

    rows = []
    for (season, fid, pid), xg in XG.items():
        f = fx[(fx.season == season) & (fx.id == fid)].iloc[0]
        home = int(f.team_h == TEAM_OF[pid])
        rows.append(dict(
            season=season, player_id=pid, round=int(f.gameweek), fixture=fid, player_name=f"P{pid}",
            team_id=TEAM_OF[pid], position_id=4, was_home=home, team_h_score=f.team_h_score,
            team_a_score=f.team_a_score, minutes=90, starts=1, total_points=POINTS.get((season, fid, pid), 2),
            ict_index="5.0", goals_scored=0, assists=0, clean_sheets=0, goals_conceded=0, saves=0, bonus=0,
            bps=10, defensive_contribution=None, expected_goals=str(xg), expected_assists="0.1",
            expected_goal_involvements=str(xg + 0.1), expected_goals_conceded="1.0", value=50,
            transfers_balance=0, selected=100 * (pid % 10 + 1), transfers_in=10, transfers_out=5,
        ))
    pd.DataFrame(rows).to_sql("players_hist", con, index=False)

    pd.DataFrame([dict(season=s, player_id=p, player_name=f"P{p}", web_name=f"P{p}", first_name="F",
                       second_name=f"P{p}", code=CODE_OF[p])
                  for s, p in {(s, p) for s, _, p in XG}]).to_sql("players", con, index=False)
    pd.DataFrame([dict(season=s, team_id=t, team_name=n) for s in ("2024-25", "2025-26")
                  for t, n in {1: "Ars", 2: "Bur", 3: "Che"}.items()]).to_sql("teams", con, index=False)
    pd.DataFrame([dict(position_id=4, position_name="Forward", singular_name_short="FWD")]).to_sql("positions", con, index=False)
    pd.DataFrame([dict(season="2025-26", gameweek=gw, player_id=pid, status=status, chance_of_playing=chance)
                  for (gw, pid), (status, chance) in AVAILABILITY.items()]).to_sql("player_availability", con, index=False)
    return con


@pytest.fixture(scope="module")
def table():
    df = pd.read_sql(sql(), build_db())
    return df.set_index(["season", "player_id", "round"])


def test_one_row_per_player_per_gameweek(table):
    assert not table.index.duplicated().any()
    assert len(table) == len(XG)


def test_blank_next_week_has_no_target_and_no_fixture(table):
    row = table.loc[("2025-26", 10, 1)]      # Ars blank in GW2
    assert pd.isna(row.next_week_round_points)
    assert row.next_week_fixture_count == 0


def test_team_form_is_xg_per_match_so_far(table):
    # Bur after GW2: matches in GW1 (for 0.3, against 1.5) and GW2 (for 1.0, against 0.8)
    row = table.loc[("2025-26", 11, 2)]
    assert row.team_xg_for == pytest.approx((0.3 + 1.0) / 2)
    assert row.team_xg_against == pytest.approx((1.5 + 0.8) / 2)


def test_next_opponent_form_is_as_of_this_week(table):
    # Che plays Ars in GW3. Ars after GW2 have one match (GW1: for 1.5, against 0.3).
    row = table.loc[("2025-26", 12, 2)]
    assert row.next_week_opponent_team_name == "Ars"
    assert row.next_week_opp_xg_for == pytest.approx(1.5)
    assert row.next_week_opp_xg_against == pytest.approx(0.3)
    # Bur's GW2 opponent Che hadn't played by the end of GW1: no form yet.
    assert pd.isna(table.loc[("2025-26", 11, 1)].next_week_opp_xg_for)


def test_previous_season_matched_by_code_not_id(table):
    row = table.loc[("2025-26", 10, 1)]      # was player 7 last season: 6 + 12 points in 2 matches
    assert row.prev_points_per_match == pytest.approx(9.0)
    assert row.prev_xgi_per_match == pytest.approx((1.0 + 2.2) / 2)
    assert pd.isna(table.loc[("2025-26", 11, 1)].prev_points_per_match)   # new this season
    assert pd.isna(table.loc[("2024-25", 7, 1)].prev_points_per_match)    # no earlier season loaded


def test_ownership_shares_sum_to_squad_size(table):
    shares = table["selected_share"].groupby(level=["season", "round"]).sum()
    assert shares.to_numpy() == pytest.approx(15.0)


def test_availability_is_next_weeks_flag(table):
    # The GW2 row predicts GW3, so it gets the flag shown before GW3's deadline.
    assert table.loc[("2025-26", 11, 2)].next_week_chance_of_playing == 0
    assert table.loc[("2025-26", 11, 1)].next_week_chance_of_playing == 75
    assert table.loc[("2025-26", 12, 2)].next_week_chance_of_playing == 100
    assert pd.isna(table.loc[("2025-26", 10, 1)].next_week_chance_of_playing)   # no snapshot
    assert pd.isna(table.loc[("2024-25", 7, 1)].next_week_chance_of_playing)
