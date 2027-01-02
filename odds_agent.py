import time
from typing import Optional

import requests

from config import REQUEST_TIMEOUT_SECONDS, get_secret
from security import odds_cache_ttl_seconds, redact_secrets, safe_log

_ODDS_CACHE = {}


class OddsAgent:
    """
    Fetches betting odds (future + live) using The Odds API.
    Docs: https://the-odds-api.com/
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key if api_key else get_secret("ODDS_API_KEY")

        if not self.api_key:
            raise ValueError("Missing ODDS_API_KEY. Please provide it or set it in Streamlit secrets / .env.")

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
        except Exception as e:
            safe_log(f"An unexpected error occurred in Odds API _get: {redact_secrets(e)}")
            return []

    def get_upcoming_odds(self, sport="soccer_epl", regions="us,eu", markets="h2h,totals,spreads"):
        safe_log(f"DEBUG: OddsAgent.get_upcoming_odds called with sport='{sport}', regions='{regions}', markets='{markets}'")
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
