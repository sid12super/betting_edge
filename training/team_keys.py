"""Canonical team keys so sample-data names and app API names can share ratings."""

from __future__ import annotations

import unicodedata
from typing import Optional

# football-data.co.uk short names and football-data.org official names -> canonical key
FOOTBALL_ALIASES = {
    "man city": "manchester city",
    "manchester city": "manchester city",
    "manchester city fc": "manchester city",
    "man united": "manchester united",
    "manchester united": "manchester united",
    "manchester united fc": "manchester united",
    "nott'm forest": "nottingham forest",
    "nottingham forest": "nottingham forest",
    "nottingham forest fc": "nottingham forest",
    "wolves": "wolves",
    "wolverhampton": "wolves",
    "wolverhampton wanderers": "wolves",
    "wolverhampton wanderers fc": "wolves",
    "west ham": "west ham",
    "west ham united": "west ham",
    "west ham united fc": "west ham",
    "tottenham": "tottenham",
    "tottenham hotspur": "tottenham",
    "tottenham hotspur fc": "tottenham",
    "spurs": "tottenham",
    "newcastle": "newcastle",
    "newcastle united": "newcastle",
    "newcastle united fc": "newcastle",
    "brighton": "brighton",
    "brighton and hove albion": "brighton",
    "brighton & hove albion": "brighton",
    "brighton & hove albion fc": "brighton",
    "leicester": "leicester",
    "leicester city": "leicester",
    "leicester city fc": "leicester",
    "ipswich": "ipswich",
    "ipswich town": "ipswich",
    "ipswich town fc": "ipswich",
    "sheffield united": "sheffield united",
    "sheffield utd": "sheffield united",
    "luton": "luton",
    "luton town": "luton",
    "ath madrid": "atletico madrid",
    "atletico madrid": "atletico madrid",
    "club atletico de madrid": "atletico madrid",
    "ath bilbao": "athletic bilbao",
    "athletic club": "athletic bilbao",
    "athletic bilbao": "athletic bilbao",
    "betis": "real betis",
    "real betis": "real betis",
    "real betis balompie": "real betis",
    "espanol": "espanyol",
    "espanyol": "espanyol",
    "sociedad": "real sociedad",
    "real sociedad": "real sociedad",
    "vallecano": "rayo vallecano",
    "rayo vallecano": "rayo vallecano",
    "celta": "celta vigo",
    "celta vigo": "celta vigo",
    "rc celta de vigo": "celta vigo",
    "bayern munich": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "dortmund": "dortmund",
    "borussia dortmund": "dortmund",
    "ein frankfurt": "frankfurt",
    "eintracht frankfurt": "frankfurt",
    "leverkusen": "leverkusen",
    "bayer leverkusen": "leverkusen",
    "bayer 04 leverkusen": "leverkusen",
    "m'gladbach": "gladbach",
    "gladbach": "gladbach",
    "borussia monchengladbach": "gladbach",
    "fc koln": "koln",
    "koln": "koln",
    "1. fc koln": "koln",
    "mainz": "mainz",
    "1. fsv mainz 05": "mainz",
    "stuttgart": "stuttgart",
    "vfb stuttgart": "stuttgart",
    "werder bremen": "werder bremen",
    "hoffenheim": "hoffenheim",
    "tsg 1899 hoffenheim": "hoffenheim",
    "union berlin": "union berlin",
    "heidenheim": "heidenheim",
    "st pauli": "st pauli",
    "fc st. pauli": "st pauli",
    "paris sg": "paris saint-germain",
    "paris saint-germain": "paris saint-germain",
    "paris saint-germain fc": "paris saint-germain",
    "psg": "paris saint-germain",
    "marseille": "marseille",
    "olympique de marseille": "marseille",
    "lyon": "lyon",
    "olympique lyonnais": "lyon",
    "monaco": "monaco",
    "as monaco": "monaco",
    "as monaco fc": "monaco",
    "lille": "lille",
    "losc lille": "lille",
    "rennes": "rennes",
    "stade rennais fc": "rennes",
    "nice": "nice",
    "ogc nice": "nice",
    "lens": "lens",
    "rc lens": "lens",
    "inter": "inter milan",
    "inter milan": "inter milan",
    "fc internazionale milano": "inter milan",
    "milan": "milan",
    "ac milan": "milan",
    "roma": "roma",
    "as roma": "roma",
    "juventus": "juventus",
    "juventus fc": "juventus",
    "napoli": "napoli",
    "ssc napoli": "napoli",
    "lazio": "lazio",
    "ss lazio": "lazio",
    "s.s. lazio": "lazio",
    "verona": "verona",
    "hellas verona": "verona",
    "hellas verona fc": "verona",
}


def _strip_accents(value: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", value) if unicodedata.category(c) != "Mn"
    )


def team_key(name: Optional[str], sport_type: Optional[str] = None) -> str:
    """Return a stable lookup key for a team name."""
    if not name:
        return ""
    key = _strip_accents(str(name)).lower().strip()
    key = " ".join(key.replace("&", " and ").split())
    sport = (sport_type or "").strip().lower()
    if sport in {"", "football", "soccer"}:
        if key in FOOTBALL_ALIASES:
            return FOOTBALL_ALIASES[key]
        for suffix in (" fc", " afc", " cf"):
            if key.endswith(suffix):
                trimmed = key[: -len(suffix)].strip()
                return FOOTBALL_ALIASES.get(trimmed, trimmed)
        if key.startswith("fc "):
            trimmed = key[3:].strip()
            return FOOTBALL_ALIASES.get(trimmed, trimmed)
    return key
