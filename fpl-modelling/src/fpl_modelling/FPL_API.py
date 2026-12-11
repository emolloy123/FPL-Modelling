import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Without a timeout, one stalled request hangs a data refresh indefinitely
# (seen in practice with ~700 parallel player-history calls).
TIMEOUT_SECONDS = 20


def _session() -> requests.Session:
    """Session that retries transient failures and rate limiting with backoff."""
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class FPLClient:
    def __init__(self, base_url="https://fantasy.premierleague.com/api/"):
        self.base_url = base_url
        self._metadata = None  # private cache
        self._session = _session()

    def _get(self, url: str, **kwargs):
        r = self._session.get(url, timeout=TIMEOUT_SECONDS, **kwargs)
        r.raise_for_status()
        return r.json()

    def get_metadata(self, force_refresh=False):
        """Fetch and cache FPL bootstrap-static data (general game metadata)."""
        if self._metadata is None or force_refresh:
            endpoint = "bootstrap-static"
            self._metadata = self._get(self.base_url + endpoint)
        return self._metadata

    def get_players(self):
        """Return current players dataframe."""
        r = self.get_metadata()
        # price_change_projections was added to the API in 2026/27; it's a nested
        # field that SQL can't store. errors="ignore" keeps older payloads working.
        return pd.json_normalize(r['elements']).drop(
            columns=["price_change_projections"], errors="ignore"
        )

    def get_season(self) -> str:
        """Return the current season label, e.g. "2026-27".

        Derived from the GW1 deadline, so it changes automatically when the
        API rolls over to a new season.
        """
        events = self.get_metadata()["events"]
        start_year = pd.Timestamp(events[0]["deadline_time"]).year
        return f"{start_year}-{(start_year + 1) % 100:02d}"
    
    def get_teams(self):
        """Return current teams dataframe."""
        r = self.get_metadata()
        return pd.json_normalize(r['teams'])

    def get_positions(self):
        r = self.get_metadata()
        return pd.json_normalize(r['element_types'])

    def get_players_hist(self, player_id):

        endpoint = f"{self.base_url}element-summary/{player_id}/"

        r = self._get(endpoint)
        return  pd.json_normalize(r.get("history", []))

    def get_gameweek_fixtures(self, gameweek_number, keep_stats=False):
        endpoint = f"{self.base_url}fixtures/?event={gameweek_number}"
        r = self._get(endpoint)   # r is a list of dicts (one per fixture)

        if not keep_stats:
            for fixture in r:
                fixture.pop("stats", None)  # safely remove "stats" if present

        return pd.json_normalize(r)

    def get_team_on_gameweek(self, team_id: int, gameweek: int):

        endpoint = f"{self.base_url}entry/{team_id}/event/{gameweek}/picks/"

        r = self._get(endpoint)   
        
        gameweek_team = pd.json_normalize(r['picks'])
        gameweek_summary = r['entry_history']

        return {
            "gameweek_team": gameweek_team,
            "gameweek_summary": gameweek_summary
        }

    def get_entry_history(self, team_id: int) -> dict:
        """A manager's season so far (``current``, per gameweek) and past seasons (``past``)."""
        return self._get(f"{self.base_url}entry/{team_id}/history/")

    def get_team_transfers(self, team_id: int):

        endpoint = f"{self.base_url}entry/{team_id}/transfers/"

        r = self._get(endpoint)  

        return pd.DataFrame(r)
    
    def get_current_team(self, team_id: int, bearer: str):

        endpoint = f"{self.base_url}my-team/{team_id}"
        return self._get(endpoint, headers={"X-Api-Authorization": f"Bearer {bearer}"})