"""HTTP clients for football-data.org, CFBD, CBBD, and The Odds API."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import requests

from betting_edge.config import (
    REQUEST_TIMEOUT_SECONDS,
    SPORT_DEFINITIONS,
    football_competition_code,
    get_secret,
)
from security import odds_cache_ttl_seconds, redact_secrets, safe_log

_ODDS_CACHE: Dict = {}


def reset_odds_cache() -> None:
    _ODDS_CACHE.clear()


def _sport_api_key(sport_type: str) -> Optional[str]:
    definition = SPORT_DEFINITIONS.get(sport_type, SPORT_DEFINITIONS["football"])
    api_key = get_secret(str(definition["api_key_name"]))
    if not api_key:
        api_key = get_secret("API_KEY_FOOTBALL_DATA")
    return api_key


def sport_request_config(sport_type: str, api_key: Optional[str] = None) -> Dict[str, object]:
    """Return base URL and headers for a sport provider."""
    if sport_type not in SPORT_DEFINITIONS:
        raise ValueError(f"Unsupported sport_type: {sport_type}")
    key = api_key if api_key else _sport_api_key(sport_type)
    definition = SPORT_DEFINITIONS[sport_type]
    if sport_type == "football":
        headers = {"X-Auth-Token": key}
    else:
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    return {
        "api_key": key,
        "base_url": definition["base_url"],
        "headers": headers,
    }


def fetch_matches(
    sport_type: str,
    api_key: Optional[str] = None,
    league_id: Optional[int] = None,
    season: Optional[int] = None,
    year: Optional[int] = None,
    week: Optional[int] = None,
    logger=None,
) -> List[Dict]:
    """Fetch matches in the converted dict shape used by DataAgent.store_match."""
    config = sport_request_config(sport_type, api_key=api_key)
    if sport_type in {"college_football", "basketball"}:
        return fetch_college_games(
            sport_type=sport_type,
            year=year or season,
            base_url=str(config["base_url"]),
            headers=config["headers"],
            week=week,
            logger=logger,
        )
    competition_code = football_competition_code(league_id)
    return fetch_football_matches(
        competition_code=competition_code,
        season=season,
        base_url=str(config["base_url"]),
        headers=config["headers"],
        logger=logger,
    )


def fetch_football_matches(
    competition_code: str,
    season: Optional[int],
    base_url: str,
    headers: Dict,
    logger=None,
) -> List[Dict]:
    url = f"{base_url}/competitions/{competition_code}/matches"
    params = {"season": season}
    try:
        response = requests.get(
            url, headers=headers, params=params, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        data = response.json()
        raw_matches = data.get("matches", [])
        converted_games = []
        for match in raw_matches:
            converted_games.append(
                {
                    "fixture": {
                        "id": match["id"],
                        "date": match["utcDate"],
                        "status": {"long": match["status"]},
                        "venue": {"name": "Unknown"},
                    },
                    "league": {
                        "id": data["competition"]["id"],
                        "name": data["competition"]["name"],
                        "season": season,
                    },
                    "teams": {
                        "home": {
                            "id": match["homeTeam"]["id"],
                            "name": match["homeTeam"]["name"],
                        },
                        "away": {
                            "id": match["awayTeam"]["id"],
                            "name": match["awayTeam"]["name"],
                        },
                    },
                    "goals": {
                        "home": match["score"]["fullTime"]["home"],
                        "away": match["score"]["fullTime"]["away"],
                    },
                }
            )
        return converted_games
    except Exception as exc:
        message = f"Error fetching from football-data.org: {redact_secrets(exc)}"
        if logger is not None:
            logger.error(message)
        return []


def fetch_college_games(
    sport_type: str,
    year: Optional[int],
    base_url: str,
    headers: Dict,
    week: Optional[int] = None,
    logger=None,
) -> List[Dict]:
    # `week` is accepted for DataAgent signature compatibility and is unused,
    # matching the previous fetch behavior.
    del week
    endpoint = f"{base_url}/games"
    params = {"year": year}
    try:
        response = requests.get(
            endpoint, headers=headers, params=params, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        if "application/json" not in response.headers.get("Content-Type", ""):
            return []
        data = response.json()
        converted_games = []
        league_name = SPORT_DEFINITIONS[sport_type]["college_league_name"]
        for game in data:
            if game.get("season") == year:
                converted_games.append(
                    {
                        "fixture": {
                            "id": game.get("id", 0),
                            "date": game.get("startDate", ""),
                            "status": {
                                "long": "completed" if game.get("completed") else "scheduled"
                            },
                            "venue": {"name": game.get("venue") or "TBD"},
                        },
                        "league": {
                            "id": 0,
                            "name": league_name,
                            "season": game.get("season", year),
                        },
                        "teams": {
                            "home": {
                                "id": game.get("homeId", 0),
                                "name": game.get("homeTeam", "TBD"),
                            },
                            "away": {
                                "id": game.get("awayId", 0),
                                "name": game.get("awayTeam", "TBD"),
                            },
                        },
                        "goals": {
                            "home": game.get("homePoints"),
                            "away": game.get("awayPoints"),
                        },
                    }
                )
        return converted_games
    except Exception as exc:
        message = f"Error fetching college games: {redact_secrets(exc)}"
        if logger is not None:
            logger.error(message)
        return []


class OddsAgent:
    """
    Fetches betting odds (future + live) using The Odds API.
    Docs: https://the-odds-api.com/
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key if api_key else get_secret("ODDS_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Missing ODDS_API_KEY. Please provide it or set it in Streamlit secrets / .env."
            )

        self.base_url = "https://api.the-odds-api.com/v4"

    def _get(self, endpoint, params):
        cache_key = (endpoint, tuple(sorted((params or {}).items())))
        cached = _ODDS_CACHE.get(cache_key)
        now = time.time()
        if cached and cached[0] > now:
            return cached[1]

        params_with_key = params.copy()
        params_with_key["apiKey"] = self.api_key

        full_url = f"{self.base_url}{endpoint}"
        safe_log(f"DEBUG: OddsAgent attempting to call URL: {full_url} with params: {params}")

        try:
            response = requests.get(
                f"{self.base_url}{endpoint}",
                params=params_with_key,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            _ODDS_CACHE[cache_key] = (now + odds_cache_ttl_seconds(), payload)
            return payload
        except requests.exceptions.HTTPError as http_err:
            safe_log(f"Odds API HTTP Error: {redact_secrets(http_err)}")
            safe_log(f"Response content: {redact_secrets(getattr(response, 'text', ''))}")
            return []
        except requests.exceptions.ConnectionError as conn_err:
            safe_log(f"Odds API Connection Error: {redact_secrets(conn_err)}")
            return []
        except requests.exceptions.Timeout as timeout_err:
            safe_log(f"Odds API Timeout Error: {redact_secrets(timeout_err)}")
            return []
        except requests.exceptions.RequestException as req_err:
            safe_log(f"Odds API Request Error: {redact_secrets(req_err)}")
            return []
        except Exception as exc:
            safe_log(f"An unexpected error occurred in Odds API _get: {redact_secrets(exc)}")
            return []

    def get_upcoming_odds(
        self, sport="soccer_epl", regions="us,eu", markets="h2h,totals,spreads"
    ):
        safe_log(
            f"DEBUG: OddsAgent.get_upcoming_odds called with sport='{sport}', regions='{regions}', markets='{markets}'"
        )
        params = {
            "regions": regions,
            "markets": markets,
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
        endpoint = f"/sports/{sport}/odds"
        return self._get(endpoint, params)

    def get_live_odds(self, sport="soccer_epl"):
        """
        Odds API supports recent scores via the /scores endpoint, typically for
        events that have recently commenced or completed. Not true real-time in-play odds.
        """
        params = {
            "daysFrom": 3,
            "dateFormat": "iso",
        }
        endpoint = f"/sports/{sport}/scores"
        return self._get(endpoint, params)

    def list_sports(self):
        endpoint = "/sports"
        params = {}
        return self._get(endpoint, params)
