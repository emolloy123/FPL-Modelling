"""Nodes for the ``load_past_seasons`` pipeline: finished FPL seasons, for training on past seasons.

The FPL API only serves gameweek history for the current season, so past
seasons come from the public archive at
https://github.com/vaastav/Fantasy-Premier-League, which snapshots the same API.
Rows are written with the season-aware datasets, so they sit alongside the
current season and re-running a load replaces only the seasons loaded.

Run from the ``fpl-modelling`` directory::

    kedro run --pipeline load_past_seasons                            # seasons in parameters/past_seasons.yml
    kedro run --pipeline load_past_seasons --params past_seasons=2025-26
    kedro run --pipeline load_past_seasons --params "past_seasons=2024-25 2025-26"
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_modelling.FPL_API import FPLClient

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}"
POSITION_IDS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}

# Columns the archive adds that aren't in the API's gameweek history.
ARCHIVE_ONLY_COLS = ["name", "position", "team", "xP", "GW"]

# Stats that weren't always recorded: in a gameweek where they weren't, every
# player has 0 (e.g. starts and xG before GW16 of 2022-23). A real gameweek
# with matches played is never all zero for these, so those zeros mean missing.
SOMETIMES_UNRECORDED = [
    "starts", "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "influence", "creativity", "threat", "ict_index",
]


def blank_unrecorded_stats(gws: pd.DataFrame) -> pd.DataFrame:
    """Replace a stat's zeros with NaN in gameweeks where it wasn't recorded."""
    gws = gws.copy()
    played = gws.groupby("round")["minutes"].transform("sum") > 0
    for col in SOMETIMES_UNRECORDED:
        if col not in gws.columns:
            continue
        values = pd.to_numeric(gws[col], errors="coerce").fillna(0)
        all_zero = values.abs().groupby(gws["round"]).transform("sum") == 0
        blank = played & all_zero
        if blank.any():
            logger.info("%s not recorded in GW%s: storing as missing",
                        col, ",".join(map(str, sorted(gws.loc[blank, "round"].unique()))))
            gws[col] = pd.to_numeric(gws[col], errors="coerce").where(~blank, np.nan)
    return gws


def read_season(season: str, source: str | None = None) -> dict[str, pd.DataFrame]:
    """Read the archive's CSVs for ``season`` (e.g. "2025-26") from a URL or local folder."""
    base = source or ARCHIVE_URL.format(season=season)
    paths = {
        "gws": f"{base}/gws/merged_gw.csv",
        "players": f"{base}/players_raw.csv",
        "teams": f"{base}/teams.csv",
        "fixtures": f"{base}/fixtures.csv",
    }
    if source and Path(source).is_dir() and not Path(paths["gws"]).exists():
        paths["gws"] = f"{base}/merged_gw.csv"  # flat folder layout
    return {name: pd.read_csv(path, encoding="utf-8") for name, path in paths.items()}


def to_tables(raw: dict[str, pd.DataFrame], season: str) -> dict[str, pd.DataFrame]:
    """Map the archive's format onto this project's table schemas."""
    teams = raw["teams"].rename(columns={"id": "team_id", "name": "team_name"})
    team_ids = dict(zip(teams["team_name"], teams["team_id"]))

    players = raw["players"].rename(
        columns={"id": "player_id", "team": "team_id", "element_type": "position_id"}
    )
    players["player_name"] = players["first_name"] + " " + players["second_name"]
    players["now_cost"] = players["now_cost"] / 10
    players["points_per_game"] = players["points_per_game"].astype(float)
    player_names = dict(zip(players["player_id"], players["player_name"]))

    gws = raw["gws"].copy()
    unknown = set(gws["team"]) - set(team_ids)
    if unknown:
        raise ValueError(f"Gameweek rows reference unknown teams: {unknown}")
    # Team and position at the time of each match (the API pipeline can only
    # use a player's current team).
    gws["player_id"] = gws["element"]
    gws["team_id"] = gws["team"].map(team_ids)
    gws["position_id"] = gws["position"].map(POSITION_IDS)
    gws = gws[gws["position_id"].notna()]  # drops assistant-manager rows in some seasons
    gws["player_name"] = gws["player_id"].map(player_names).fillna(gws["name"])
    gws = gws.drop(columns=[c for c in ARCHIVE_ONLY_COLS if c in gws.columns])
    gws = blank_unrecorded_stats(gws)

    fixtures = raw["fixtures"].rename(columns={"event": "gameweek"}).drop(columns=["stats"], errors="ignore")

    tables = {"players_hist": gws, "players": players, "teams": teams, "fixtures": fixtures}
    for df in tables.values():
        df["season"] = season
    return tables


def _season_list(seasons) -> list[str]:
    """Seasons from the parameter: a list, or one string with seasons separated by spaces."""
    seasons = seasons.split() if isinstance(seasons, str) else list(seasons)
    if not seasons:
        raise ValueError("No seasons given: set past_seasons in parameters/past_seasons.yml or with --params")
    return sorted(set(seasons))


def load_past_seasons(seasons, source: str | None = None):
    """Read finished seasons from the archive and map them onto the project's tables.

    ``seasons`` is a list (or a space-separated string) like "2025-26".
    ``source`` is a folder or URL holding each season's CSVs, with
    ``{season}`` where the season goes; by default the GitHub archive.
    Returns ``players_hist``, ``players``, ``teams`` and ``fixtures`` for all of
    them; saving replaces just those seasons' rows.
    """
    seasons = _season_list(seasons)
    current = FPLClient().get_season()
    unfinished = [s for s in seasons if s >= current]
    if unfinished:
        raise ValueError(
            f"{', '.join(unfinished)} isn't a finished season (current is {current}); "
            "the current season comes from the API via `kedro run --pipeline update_tables`."
        )

    loaded = []
    for season in seasons:
        tables = to_tables(read_season(season, source.format(season=season) if source else None), season)
        rounds = tables["players_hist"]["round"]
        logger.info(
            "%s: %d gameweek rows (GW%d-%d), %d players, %d fixtures",
            season, len(rounds), rounds.min(), rounds.max(),
            len(tables["players"]), len(tables["fixtures"]),
        )
        loaded.append(tables)

    names = ("players_hist", "players", "teams", "fixtures")
    return tuple(pd.concat([t[name] for t in loaded], ignore_index=True) for name in names)
