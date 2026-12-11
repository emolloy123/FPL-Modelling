"""Nodes for the ``manager_ranks`` pipeline: how many points it took to reach each overall rank.

FPL doesn't publish the full distribution of season scores, but every
manager's public history lists their final points and overall rank for each
past season, and their total and rank after each gameweek this season. Rank
is an exact function of points, so a random sample of managers maps points to
rank across the whole range. The ``app_data`` pipeline uses it to estimate
where the model's team would have finished.

Only points, ranks, season and gameweek are kept: no manager IDs or names.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from requests import HTTPError

from fpl_modelling.FPL_API import FPLClient

logger = logging.getLogger(__name__)

FINAL_GW = 38


def sample_manager_ranks(settings: dict) -> pd.DataFrame:
    """Points and overall rank from a random sample of managers' histories.

    ``settings``: ``sample_size`` managers, drawn with ``seed`` from every
    team registered this season, one request each, ``delay_seconds`` apart.
    Past seasons give one row per manager per season (``gameweek`` 38, their
    final total); this season gives one per gameweek so far.
    """
    client = FPLClient()
    total_players = client.get_metadata()["total_players"]
    season = client.get_season()
    rng = np.random.default_rng(settings["seed"])
    entries = rng.choice(total_players, size=settings["sample_size"], replace=False) + 1

    rows, missing = [], 0
    for i, entry in enumerate(entries, 1):
        try:
            history = client.get_entry_history(int(entry))
        except HTTPError:
            missing += 1  # deleted teams leave gaps in the IDs
            continue
        rows += [{"season": p["season_name"].replace("/", "-"), "gameweek": FINAL_GW,
                  "total_points": p["total_points"], "overall_rank": p["rank"]}
                 for p in history.get("past", [])]
        rows += [{"season": season, "gameweek": c["event"],
                  "total_points": c["total_points"], "overall_rank": c["overall_rank"]}
                 for c in history.get("current", [])]
        if i % 100 == 0:
            logger.info("Sampled %d of %d managers", i, len(entries))
        time.sleep(settings["delay_seconds"])

    df = pd.DataFrame(rows).dropna()
    df = df[df["overall_rank"] > 0]  # unranked (e.g. joined after that gameweek)
    logger.info("%d managers sampled (%d missing); rows per season: %s", len(entries) - missing, missing,
                df[df["gameweek"] == FINAL_GW].groupby("season").size().to_dict())
    return df.reset_index(drop=True)
