"""Single source for settings, secrets, sports, leagues, seasons, and limits.

Secrets are read from Streamlit secrets when available, then environment
variables / a local .env file. Importing this module never requires API keys.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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

SPORT_TYPES: Tuple[str, ...] = ("football", "college_football", "basketball")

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

# Manual Data Tools league labels → the numeric ids DataAgent.fetch_matches expects.
# These are the historical API-Football ids; football-data.org codes are mapped below.
FOOTBALL_LEAGUE_IDS = {
    "Premier League": 39,
    "La Liga": 140,
    "Serie A": 135,
    "Bundesliga": 78,
    "Ligue 1": 61,
    "Champions League": 2001,
}

FOOTBALL_COMPETITION_CODES = {
    39: "PL",
    140: "PD",
    135: "SA",
    78: "BL1",
    61: "FL1",
    2001: "CL",
}

# Scan Mode UI labels → league_name values stored in SQLite.
SCAN_LEAGUES = {
    "Premier League": "Premier League",
    "La Liga": "Primera Division",
    "Bundesliga": "Bundesliga",
    "Serie A": "Serie A",
    "Ligue 1": "Ligue 1",
    "Champions League": "UEFA Champions League",
}

SPORT_DEFINITIONS: Dict[str, Dict[str, object]] = {
    "football": {
        "label": "Soccer",
        "has_draw": True,
        "api_key_name": "API_KEY_FOOTBALL",
        "provider": "football-data.org",
        "base_url": "https://api.football-data.org/v4",
        "odds_tab_key": ODDS_TAB_SPORT_KEYS["football"],
        "default_odds_key": "soccer",
        "college_league_name": None,
    },
    "college_football": {
        "label": "College Football",
        "has_draw": False,
        "api_key_name": "API_KEY_CFB",
        "provider": "collegefootballdata.com",
        "base_url": "https://api.collegefootballdata.com",
        "odds_tab_key": ODDS_TAB_SPORT_KEYS["college_football"],
        "default_odds_key": "americanfootball_ncaaf",
        "college_league_name": "College Football",
    },
    "basketball": {
        "label": "College Basketball",
        "has_draw": False,
        "api_key_name": "API_KEY_BASKETBALL",
        "provider": "collegebasketballdata.com",
        "base_url": "https://api.collegebasketballdata.com",
        "odds_tab_key": ODDS_TAB_SPORT_KEYS["basketball"],
        "default_odds_key": "basketball_ncaab",
        "college_league_name": "College Basketball",
    },
}

# Rate-limit defaults. Each tuple is:
# (max_calls_setting, max_calls, window_setting, window_seconds, cooldown_setting, cooldown_seconds)
RATE_LIMIT_DEFAULTS = {
    "llm": ("LLM_MAX_CALLS_PER_WINDOW", 12, "LLM_WINDOW_SECONDS", 600, "LLM_COOLDOWN_SECONDS", 8),
    "scan": ("SCAN_MAX_CALLS_PER_WINDOW", 4, "SCAN_WINDOW_SECONDS", 600, "SCAN_COOLDOWN_SECONDS", 30),
    "odds": ("ODDS_MAX_CALLS_PER_WINDOW", 8, "ODDS_WINDOW_SECONDS", 600, "ODDS_COOLDOWN_SECONDS", 15),
    "data_fetch": (
        "DATA_FETCH_MAX_CALLS_PER_WINDOW",
        6,
        "DATA_FETCH_WINDOW_SECONDS",
        600,
        "DATA_FETCH_COOLDOWN_SECONDS",
        20,
    ),
}

MAX_QUERY_CHARS_DEFAULT = 400
SCAN_MATCH_LIMIT_DEFAULT = 12
SCAN_MATCH_LIMIT_MAX = 20
ODDS_CACHE_TTL_SECONDS_DEFAULT = 300
ODDS_CACHE_TTL_SECONDS_MIN = 30

FINISHED_MATCH_STATUSES = ("FINISHED", "COMPLETED", "MATCH FINISHED")

# Stored odds older than this many hours are stale. Override with ODDS_STALENESS_HOURS.
ODDS_STALENESS_HOURS = 6

# Value-edge size labels. Scan cards and recommendation text must use these cutovers.
# small: edge < 5%; medium: 5% <= edge < 15%; large: edge >= 15%.
VALUE_EDGE_SMALL_MAX = 0.05
VALUE_EDGE_LARGE_MIN = 0.15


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


def odds_staleness_hours() -> float:
    """Freshness window for stored odds, in hours."""
    value = get_int_setting("ODDS_STALENESS_HOURS", ODDS_STALENESS_HOURS)
    return float(value) if value > 0 else float(ODDS_STALENESS_HOURS)


def value_edge_size_label(raw_edge: object) -> str:
    """Label a raw value edge using the configured size thresholds."""
    try:
        edge = float(raw_edge or 0.0)
    except (TypeError, ValueError):
        edge = 0.0
    if edge < VALUE_EDGE_SMALL_MAX:
        return "small"
    if edge < VALUE_EDGE_LARGE_MIN:
        return "medium"
    return "large"


def format_value_edge_percent(raw_edge: object) -> str:
    """Format a raw value edge as a percentage for user-facing text."""
    try:
        edge = float(raw_edge or 0.0)
    except (TypeError, ValueError):
        edge = 0.0
    return f"{edge:.2%}"


def sport_has_draw(sport_type: Optional[str]) -> bool:
    """Soccer/association football has draws. College football and basketball do not."""
    sport = (sport_type or "").strip().lower()
    definition = SPORT_DEFINITIONS.get(sport)
    if definition is not None:
        return bool(definition["has_draw"])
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


def football_competition_code(league_id: Optional[int]) -> str:
    """Map a Manual Data Tools league id to a football-data.org competition code."""
    if league_id is None:
        return "PL"
    return FOOTBALL_COMPETITION_CODES.get(league_id, "PL")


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


def sport_definition(sport_type: str) -> Dict[str, object]:
    if sport_type not in SPORT_DEFINITIONS:
        raise ValueError(f"Unsupported sport_type: {sport_type}")
    return SPORT_DEFINITIONS[sport_type]
