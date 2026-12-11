"""Nodes for FPL's injury and suspension flags, as known before each gameweek's deadline.

FPL's ``bootstrap-static`` lists every player's ``status`` (a available,
d doubtful, i injured, s suspended, u unavailable, n not in the squad) and
``chance_of_playing_next_round`` (0/25/50/75/100). The live API only shows the
latest flags, so past seasons come from Wayback Machine snapshots: for each
gameweek, the last snapshot between the previous deadline and that
gameweek's deadline, which is what a manager saw before picking their team.

One row per (season, gameweek, player). ``gameweek`` is the week the flag is
for. ``chance_of_playing`` fills FPL's blanks: no news on an available player
means 100, and a flagged player without a percentage gets 0 (50 if doubtful).
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
CDX_URL = "https://web.archive.org/cdx/search/cdx"
SNAPSHOT_URL = "https://web.archive.org/web/{timestamp}id_/" + BOOTSTRAP_URL
AVAILABILITY_COLS = ["season", "gameweek", "player_id", "status", "chance_of_playing",
                     "snapshot_time", "hours_before_deadline"]
NO_CHANCE_STATUSES = {"i", "s", "u", "n"}


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def season_of(bootstrap: dict) -> str:
    """The season a ``bootstrap-static`` payload belongs to, from its GW1 deadline, e.g. "2023-24"."""
    start = pd.Timestamp(bootstrap["events"][0]["deadline_time"]).year
    return f"{start}-{(start + 1) % 100:02d}"


def chance_of_playing(status: pd.Series, chance: pd.Series) -> pd.Series:
    """FPL's ``chance_of_playing_next_round`` with its blanks filled from ``status``."""
    filled = pd.Series(100.0, index=status.index)
    filled[status.isin(NO_CHANCE_STATUSES)] = 0.0
    filled[status == "d"] = 50.0
    return pd.to_numeric(chance, errors="coerce").fillna(filled)


def availability_rows(bootstrap: dict, snapshot_time: pd.Timestamp) -> pd.DataFrame:
    """Every player's flag for the next gameweek in a ``bootstrap-static`` payload.

    Empty when the payload has no next gameweek (the season is over).
    """
    upcoming = [e for e in bootstrap["events"] if e.get("is_next")]
    if not upcoming:
        return pd.DataFrame(columns=AVAILABILITY_COLS)
    event = upcoming[0]
    deadline = pd.Timestamp(event["deadline_time"])
    snapshot_time = pd.Timestamp(snapshot_time)
    snapshot_time = snapshot_time.tz_localize("UTC") if snapshot_time.tzinfo is None else snapshot_time
    players = pd.DataFrame(bootstrap["elements"])
    return pd.DataFrame({
        "season": season_of(bootstrap),
        "gameweek": int(event["id"]),
        "player_id": players["id"].astype(int),
        "status": players["status"],
        "chance_of_playing": chance_of_playing(players["status"], players["chance_of_playing_next_round"]),
        "snapshot_time": snapshot_time.isoformat(),
        "hours_before_deadline": round((deadline - snapshot_time).total_seconds() / 3600, 1),
    })


def current_availability(client) -> pd.DataFrame:
    """This week's flags from the live API (``update_tables``): replaces the upcoming gameweek's rows."""
    rows = availability_rows(client.get_metadata(), pd.Timestamp.now(tz="UTC"))
    logger.info("Availability flags for %s GW%s: %d players, %d flagged", rows["season"].iloc[0] if len(rows) else "-",
                rows["gameweek"].iloc[0] if len(rows) else "-", len(rows), int((rows["chance_of_playing"] < 100).sum()))
    return rows


# --------------------------------------------------------------------------
# Wayback Machine
# --------------------------------------------------------------------------

def _session() -> requests.Session:
    retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "fpl-modelling research script"
    return session


def _snapshot_times(session, season: str) -> list[str]:
    """Wayback timestamps (YYYYmmddHHMMSS) of successful captures in ``season``'s July-June window."""
    start = int(season[:4])
    response = session.get(CDX_URL, timeout=120, params={
        "url": BOOTSTRAP_URL, "from": f"{start}0701", "to": f"{start + 1}0630",
        "output": "json", "fl": "timestamp", "filter": "statuscode:200", "collapse": "timestamp:12",
    })
    response.raise_for_status()
    rows = response.json()
    return sorted(r[0] for r in rows[1:])


def _fetch_snapshot(session, timestamp: str) -> dict:
    response = session.get(SNAPSHOT_URL.format(timestamp=timestamp), timeout=(15, 60))
    response.raise_for_status()
    body = response.content
    if body[:2] == b"\x1f\x8b":  # some captures are stored gzipped
        body = gzip.decompress(body)
    return json.loads(body)


def _utc(timestamp: str) -> pd.Timestamp:
    return pd.Timestamp(timestamp).tz_localize("UTC")


def _deadlines(session, season: str, times: list[str], cache: Path, delay: float) -> pd.Series:
    """Each gameweek's deadline (gameweek -> UTC time), from the season's latest snapshot.

    Cached once every gameweek in it is finished, as deadlines can still move
    until then.
    """
    path = cache / f"{season}_deadlines.json"
    if path.exists():
        return pd.Series({int(k): pd.Timestamp(v) for k, v in json.loads(path.read_text()).items()})
    for timestamp in reversed(times):
        bootstrap = _fetch_snapshot(session, timestamp)
        time.sleep(delay)
        if season_of(bootstrap) == season:
            break
    else:
        raise RuntimeError(f"No Wayback snapshot of {season}'s bootstrap-static")
    deadlines = {e["id"]: e["deadline_time"] for e in bootstrap["events"]}
    if all(e["finished"] for e in bootstrap["events"]):
        path.write_text(json.dumps(deadlines))
    return pd.Series({int(k): pd.Timestamp(v) for k, v in deadlines.items()})


def _gameweek_flags(session, season: str, gw: int, candidates: list[str], delay: float,
                    tries: int = 3) -> pd.DataFrame | None:
    """The flags for ``gw`` from the latest usable snapshot in ``candidates`` (oldest first)."""
    for timestamp in list(reversed(candidates))[:tries]:
        try:
            bootstrap = _fetch_snapshot(session, timestamp)
        except (requests.RequestException, ValueError) as error:
            logger.warning("%s GW%d: snapshot %s failed (%s)", season, gw, timestamp, error)
            continue
        finally:
            time.sleep(delay)
        rows = availability_rows(bootstrap, _utc(timestamp))
        if len(rows) and season_of(bootstrap) == season and rows["gameweek"].iloc[0] == gw:
            return rows
        logger.warning("%s GW%d: snapshot %s is for another gameweek; trying an earlier one", season, gw, timestamp)
    return None


def archived_availability(settings: dict) -> pd.DataFrame:
    """Every gameweek's pre-deadline flags for ``settings["seasons"]``, from the Wayback Machine.

    Each gameweek is fetched once and cached in ``settings["cache_dir"]``, so
    re-runs only fetch gameweeks whose deadline has passed since. Gameweeks
    without a snapshot between the previous deadline and their own are left
    out (their features are missing).
    """
    cache = Path(settings["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    delay = settings.get("delay_seconds", 1.0)
    session = _session()
    now = pd.Timestamp.now(tz="UTC")
    frames, missing = [], []

    for season in settings["seasons"]:
        times = _snapshot_times(session, season)
        deadlines = _deadlines(session, season, times, cache, delay)
        previous = _utc(f"{season[:4]}0701")
        for gw, deadline in deadlines.sort_index().items():
            window_start, previous = previous, deadline
            if deadline > now:
                break
            path = cache / f"{season}_gw{gw:02d}.parquet"
            if path.exists():
                frames.append(pd.read_parquet(path))
                continue
            candidates = [t for t in times if window_start < _utc(t) < deadline]
            rows = _gameweek_flags(session, season, gw, candidates, delay) if candidates else None
            if rows is None:
                missing.append(f"{season} GW{gw}")
                continue
            rows.to_parquet(path, index=False)
            frames.append(rows)
            logger.info("%s GW%d: snapshot %.0f hours before the deadline, %d players flagged",
                        season, gw, rows["hours_before_deadline"].iloc[0], int((rows["chance_of_playing"] < 100).sum()))

    if missing:
        logger.warning("No usable snapshot for %d gameweek(s): %s", len(missing), ", ".join(missing))
    return pd.concat(frames, ignore_index=True)[AVAILABILITY_COLS]
