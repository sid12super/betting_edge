"""Shared configuration, secret loading, and sport helpers.

Secrets are read from Streamlit secrets when available, then environment
variables / a local .env file. Importing this module never requires API keys.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from dotenv import load_dotenv

load_dotenv()

DB_PATH = "betting_edge.db"
REQUEST_TIMEOUT_SECONDS = 20
LLM_TIMEOUT_SECONDS = 60
# Current Claude Haiku as of the Anthropic models overview (Jan 2027).
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
DEFAULT_CLAUDE_SONNET_MODEL = "claude-sonnet-5-6"

SECRET_NAMES = (
    "ANTHROPIC_API_KEY",
    "API_KEY_FOOTBALL",
    "API_KEY_CFB",
    "API_KEY_BASKETBALL",
    "ODDS_API_KEY",
)

SPORT_API_KEY_NAMES = {
    "football": "API_KEY_FOOTBALL",
    "college_football": "API_KEY_CFB",
    "basketball": "API_KEY_BASKETBALL",
}

# Odds API keys used by the Odds tab (broader than per-league lookup).
ODDS_TAB_SPORT_KEYS = {
    "football": "soccer",
    "college_football": "americanfootball_ncaaf",
    "basketball": "basketball_ncaab",
}

# Per-league Odds API mapping used when fetching odds for a stored match.
ODDS_API_SPORT_MAP = {
    "football": {
        "Premier League": "soccer_epl",
        "La Liga": "soccer_spain_la_liga",
        "Primera Division": "soccer_spain_la_liga",
        "Serie A": "soccer_italy_serie_a",
        "Bundesliga": "soccer_germany_bundesliga1",
        "Ligue 1": "soccer_france_ligue_1",
        "UEFA Champions League": "soccer_uefa_champs_league",
        "DEFAULT": "soccer",
    },
    "college_football": {
        "NCAAF": "americanfootball_ncaaf",
        "College Football": "americanfootball_ncaaf",
        "DEFAULT": "americanfootball_ncaaf",
    },
    "basketball": {
        "NBA": "basketball_nba",
        "NCAAB": "basketball_ncaab",
        "College Basketball": "basketball_ncaab",
        "DEFAULT": "basketball_ncaab",
    },
}


class MissingSecretError(RuntimeError):
    """Raised when a required API key is not configured."""

    def __init__(self, secret_name: str):
        self.secret_name = secret_name
        super().__init__(
            f"Missing {secret_name}. Set it in Streamlit secrets or in your .env file."
        )


def _secrets_file_available() -> bool:
    """Avoid touching st.secrets when no secrets.toml exists.

    Streamlit 1.29 renders a FileNotFoundError in the UI if st.secrets is
    accessed and no secrets file is present.
    """
    candidates = (
        Path.home() / ".streamlit" / "secrets.toml",
        Path(".streamlit") / "secrets.toml",
        Path("/app/.streamlit/secrets.toml"),
    )
    return any(path.is_file() for path in candidates)


def _streamlit_secret(name: str) -> Optional[str]:
    """Return a Streamlit secret if the runtime and secrets file provide one."""
    if not _secrets_file_available():
        return None
    try:
        import streamlit as st

        secrets = st.secrets
        if name in secrets:
            value = secrets[name]
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        return None
    return None


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from Streamlit secrets, then env / .env."""
    value = _streamlit_secret(name)
    if value:
        return value
    env_value = os.getenv(name)
    if env_value is not None and str(env_value).strip():
        return str(env_value).strip()
    return default


def secret_is_set(name: str) -> bool:
    return bool(get_secret(name))


def missing_secrets(names: Iterable[str] = SECRET_NAMES) -> List[str]:
    return [name for name in names if not secret_is_set(name)]


def require_secret(name: str) -> str:
    value = get_secret(name)
    if not value:
        raise MissingSecretError(name)
    return value


def get_int_setting(name: str, default: int) -> int:
    raw = get_secret(name)
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def sport_has_draw(sport_type: Optional[str]) -> bool:
    """Soccer/association football has draws. College football and basketball do not."""
    sport = (sport_type or "").strip().lower()
    return sport in {"football", "soccer"}


def odds_api_sport_key(sport_type: str, league_name: Optional[str] = None) -> Optional[str]:
    """Map an internal sport/league pair to an Odds API sport key."""
    sport_map = ODDS_API_SPORT_MAP.get(sport_type)
    if not sport_map:
        sport_lower = (sport_type or "").lower()
        if sport_lower in {"football", "soccer"}:
            return "soccer"
        if "basketball" in sport_lower:
            return "basketball_ncaab"
        if "college_football" in sport_lower or "ncaaf" in sport_lower:
            return "americanfootball_ncaaf"
        return None

    if league_name and league_name in sport_map:
        return sport_map[league_name]
    return sport_map.get("DEFAULT")


def current_calendar_year(now: Optional[datetime] = None) -> int:
    return (now or datetime.now()).year


def default_football_season(now: Optional[datetime] = None) -> int:
    """Football-data.org seasons are labeled by the year they start (July cutoff)."""
    now = now or datetime.now()
    return now.year if now.month >= 7 else now.year - 1


def default_college_year(now: Optional[datetime] = None) -> int:
    """Default college fetch year: current calendar year."""
    return current_calendar_year(now)


def season_input_max(now: Optional[datetime] = None) -> int:
    return current_calendar_year(now) + 1


def key_status_label(is_set: bool) -> str:
    return "Set" if is_set else "Missing"


def sport_key_name(sport_type: str) -> str:
    return SPORT_API_KEY_NAMES.get(sport_type, "API_KEY_FOOTBALL")
