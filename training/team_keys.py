"""Canonical team keys so sample-data names and app API names can share ratings."""

from __future__ import annotations

import csv
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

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

# CFBD school / alternate names -> sample college-football training keys.
COLLEGE_FOOTBALL_ALIASES = {
    "appalachian state": "app state",
    "app state": "app state",
    "app state mountaineers": "app state",
    "hawaii": "hawai'i",
    "hawai'i": "hawai'i",
    "hawai i": "hawai'i",
    "san jose state": "san jose state",
    "san josé state": "san jose state",
    "connecticut": "uconn",
    "uconn": "uconn",
    "uconn huskies": "uconn",
    "umass": "massachusetts",
    "massachusetts": "massachusetts",
    "umass minutemen": "massachusetts",
    "louisiana monroe": "ul monroe",
    "louisiana-monroe": "ul monroe",
    "louisiana monroe warhawks": "ul monroe",
    "ul monroe": "ul monroe",
    "ulm": "ul monroe",
    "southern mississippi": "southern miss",
    "southern miss": "southern miss",
    "southern miss golden eagles": "southern miss",
    "pitt": "pittsburgh",
    "pittsburgh": "pittsburgh",
    "pittsburgh panthers": "pittsburgh",
    "miami fl": "miami",
    "miami (fl)": "miami",
    "miami florida": "miami",
    "miami hurricanes": "miami",
    "miami": "miami",
    "miami oh": "miami (oh)",
    "miami (oh)": "miami (oh)",
    "miami ohio": "miami (oh)",
    "miami (oh) redhawks": "miami (oh)",
    "miami oh redhawks": "miami (oh)",
    "fiu": "florida international",
    "florida international": "florida international",
    "florida international panthers": "florida international",
    "fau": "florida atlantic",
    "florida atlantic": "florida atlantic",
    "florida atlantic owls": "florida atlantic",
    "nc state": "nc state",
    "north carolina state": "nc state",
    "n.c. state": "nc state",
    "nc state wolfpack": "nc state",
    "ole miss": "ole miss",
    "ole miss rebels": "ole miss",
    "louisiana lafayette": "louisiana",
    "louisiana-lafayette": "louisiana",
    "louisiana ragin cajuns": "louisiana",
    "louisiana": "louisiana",
    "sam houston state": "sam houston",
    "sam houston": "sam houston",
    "sam houston bearkats": "sam houston",
    "middle tennessee state": "middle tennessee",
    "middle tennessee": "middle tennessee",
    "mtsu": "middle tennessee",
    "florida state": "florida state",
    "florida state seminoles": "florida state",
    "louisiana tech": "louisiana tech",
    "louisiana tech bulldogs": "louisiana tech",
}

# CBBD school names and common short forms -> sample basketball training keys.
BASKETBALL_ALIASES = {
    "duke": "duke blue devils",
    "duke blue devils": "duke blue devils",
    "alabama": "alabama crimson tide",
    "alabama crimson tide": "alabama crimson tide",
    "connecticut": "uconn huskies",
    "uconn": "uconn huskies",
    "uconn huskies": "uconn huskies",
    "north carolina": "north carolina tar heels",
    "unc": "north carolina tar heels",
    "north carolina tar heels": "north carolina tar heels",
    "miami": "miami hurricanes",
    "miami fl": "miami hurricanes",
    "miami (fl)": "miami hurricanes",
    "miami florida": "miami hurricanes",
    "miami hurricanes": "miami hurricanes",
    "miami oh": "miami (oh) redhawks",
    "miami (oh)": "miami (oh) redhawks",
    "miami ohio": "miami (oh) redhawks",
    "miami (oh) redhawks": "miami (oh) redhawks",
    "ole miss": "ole miss rebels",
    "ole miss rebels": "ole miss rebels",
    "usc": "usc trojans",
    "usc trojans": "usc trojans",
    "southern california": "usc trojans",
    "ucf": "ucf knights",
    "ucf knights": "ucf knights",
    "central florida": "ucf knights",
    "byu": "byu cougars",
    "byu cougars": "byu cougars",
    "smu": "smu mustangs",
    "smu mustangs": "smu mustangs",
    "lsu": "lsu tigers",
    "lsu tigers": "lsu tigers",
    "app state": "app state mountaineers",
    "appalachian state": "appalachian state mountaineers",
    "app state mountaineers": "app state mountaineers",
    "hawaii": "hawaii rainbow warriors",
    "hawai'i": "hawaii rainbow warriors",
    "hawaii rainbow warriors": "hawaii rainbow warriors",
    "san jose state": "san jose state spartans",
    "san jose state spartans": "san jose state spartans",
    "pittsburgh": "pittsburgh panthers",
    "pitt": "pittsburgh panthers",
    "pittsburgh panthers": "pittsburgh panthers",
    "florida international": "florida international panthers",
    "fiu": "florida international panthers",
    "massachusetts": "massachusetts minutemen",
    "umass": "massachusetts minutemen",
    "umass minutemen": "massachusetts minutemen",
    "southern miss": "southern miss golden eagles",
    "southern mississippi": "southern miss golden eagles",
    "nc state": "nc state wolfpack",
    "north carolina state": "nc state wolfpack",
    "nc state wolfpack": "nc state wolfpack",
    "kansas": "kansas jayhawks",
    "kansas jayhawks": "kansas jayhawks",
    "kentucky": "kentucky wildcats",
    "kentucky wildcats": "kentucky wildcats",
    "houston": "houston cougars",
    "houston cougars": "houston cougars",
    "purdue": "purdue boilermakers",
    "purdue boilermakers": "purdue boilermakers",
    "arizona": "arizona wildcats",
    "arizona wildcats": "arizona wildcats",
    "arizona state": "arizona state sun devils",
    "tennessee": "tennessee volunteers",
    "tennessee volunteers": "tennessee volunteers",
    "texas": "texas longhorns",
    "texas longhorns": "texas longhorns",
    "michigan": "michigan wolverines",
    "michigan wolverines": "michigan wolverines",
    "michigan state": "michigan state spartans",
    "indiana": "indiana hoosiers",
    "indiana hoosiers": "indiana hoosiers",
    "illinois": "illinois fighting illini",
    "illinois fighting illini": "illinois fighting illini",
    "florida": "florida gators",
    "florida gators": "florida gators",
    "georgia": "georgia bulldogs",
    "georgia bulldogs": "georgia bulldogs",
    "auburn": "auburn tigers",
    "auburn tigers": "auburn tigers",
    "arkansas": "arkansas razorbacks",
    "arkansas razorbacks": "arkansas razorbacks",
    "missouri": "missouri tigers",
    "missouri tigers": "missouri tigers",
    "oklahoma": "oklahoma sooners",
    "oklahoma sooners": "oklahoma sooners",
    "iowa": "iowa hawkeyes",
    "iowa hawkeyes": "iowa hawkeyes",
    "minnesota": "minnesota golden gophers",
    "maryland": "maryland terrapins",
    "virginia": "virginia cavaliers",
    "virginia cavaliers": "virginia cavaliers",
    "notre dame": "notre dame fighting irish",
    "xavier": "xavier musketeers",
    "cincinnati": "cincinnati bearcats",
    "penn state": "penn state nittany lions",
    "ohio state": "ohio state buckeyes",
    "ohio": "ohio bobcats",
    "louisiana": "louisiana ragin cajuns",
    "south carolina": "south carolina gamecocks",
    "south carolina upstate": "south carolina upstate spartans",
    "utah": "utah utes",
    "utah state": "utah state aggies",
    "washington": "washington huskies",
    "washington state": "washington state cougars",
    "west virginia": "west virginia mountaineers",
    "iowa state": "iowa state cyclones",
    "kansas state": "kansas state wildcats",
    "oklahoma state": "oklahoma state cowboys",
    "texas tech": "texas tech red raiders",
    "texas a&m": "texas a&m aggies",
    "texas a and m": "texas a&m aggies",
    "florida state": "florida state seminoles",
    "boston college": "boston college eagles",
    "boston university": "boston university terriers",
    "st. john's": "st. john's red storm",
    "st johns": "st. john's red storm",
    "saint john's": "st. john's red storm",
    "saint mary's": "saint mary's gaels",
    "saint marys": "saint mary's gaels",
    "st. mary's": "saint mary's gaels",
    "gonzaga": "gonzaga bulldogs",
    "ucla": "ucla bruins",
    "ucla bruins": "ucla bruins",
    "baylor": "baylor bears",
    "wisconsin": "wisconsin badgers",
    "villanova": "villanova wildcats",
    "creighton": "creighton bluejays",
    "butler": "butler bulldogs",
    "marquette": "marquette golden eagles",
    "seton hall": "seton hall pirates",
    "providence": "providence friars",
    "georgetown": "georgetown hoyas",
    "depaul": "depaul blue demons",
    "memphis": "memphis tigers",
    "wichita state": "wichita state shockers",
    "dayton": "dayton flyers",
    "syracuse": "syracuse orange",
    "clemson": "clemson tigers",
    "louisville": "louisville cardinals",
    "wake forest": "wake forest demon deacons",
    "virginia tech": "virginia tech hokies",
    "california": "california golden bears",
    "cal": "california golden bears",
    "stanford": "stanford cardinal",
    "oregon": "oregon ducks",
    "oregon state": "oregon state beavers",
    "colorado": "colorado buffaloes",
    "colorado state": "colorado state rams",
    "utah valley": "utah valley wolverines",
}

_SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def _strip_accents(value: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", value) if unicodedata.category(c) != "Mn"
    )


def normalize_key(name: Optional[str]) -> str:
    """Lowercase, strip accents, and collapse punctuation/whitespace."""
    if not name:
        return ""
    key = _strip_accents(str(name)).lower().strip()
    key = key.replace("&", " and ").replace("ʻ", "'")
    key = " ".join(key.replace("_", " ").split())
    return key


def _alias_lookup(table: Dict[str, str], key: str) -> Optional[str]:
    if key in table:
        return table[key]
    folded = key.replace("'", "")
    if folded in table:
        return table[folded]
    return None


@lru_cache(maxsize=1)
def _sample_keys(filename: str) -> Tuple[str, ...]:
    path = _SAMPLE_DIR / filename
    if not path.is_file():
        return tuple()
    names: Set[str] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names.add(normalize_key(row.get("home_team_name")))
            names.add(normalize_key(row.get("away_team_name")))
    names.discard("")
    return tuple(sorted(names))


def _unique_prefix_match(key: str, samples: Iterable[str]) -> Optional[str]:
    matches = [sample for sample in samples if sample == key or sample.startswith(key + " ")]
    if len(matches) == 1:
        return matches[0]
    preferred = [
        match
        for match in matches
        if "(" not in match and " - " not in match and match != key
    ]
    if len(preferred) == 1:
        return preferred[0]
    return None


def _college_football_key(key: str) -> str:
    aliased = _alias_lookup(COLLEGE_FOOTBALL_ALIASES, key)
    if aliased:
        return aliased
    samples = _sample_keys("college_football_matches.csv")
    if key in samples:
        return key
    prefixed = _unique_prefix_match(key, samples)
    if prefixed:
        return prefixed
    return key


def _basketball_key(key: str) -> str:
    aliased = _alias_lookup(BASKETBALL_ALIASES, key)
    if aliased:
        return normalize_key(aliased)
    samples = _sample_keys("basketball_matches.csv")
    if key in samples:
        return key
    prefixed = _unique_prefix_match(key, samples)
    if prefixed:
        return prefixed
    return key


def canonical_team_name(name: Optional[str], sport_type: Optional[str] = None) -> str:
    """Return the training/API lookup key for a team name."""
    return team_key(name, sport_type)


def team_key(name: Optional[str], sport_type: Optional[str] = None) -> str:
    """Return a stable lookup key for a team name."""
    if not name:
        return ""
    key = normalize_key(name)
    sport = (sport_type or "").strip().lower()
    if sport in {"college_football", "ncaaf", "cfb"}:
        return _college_football_key(key)
    if sport in {"basketball", "ncaab", "cbb", "college_basketball"}:
        return _basketball_key(key)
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
