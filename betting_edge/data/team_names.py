"""Team-name aliases, Odds API normalization, and query-time fuzzy matching."""

from __future__ import annotations

import difflib
import unicodedata
from typing import List, Optional, Tuple

from betting_edge.config import DB_PATH
from betting_edge.data.repository import load_query_vocab
from training.team_keys import team_key

# Manual alias map: DB name fragment → Odds API name fragment (both lowercased, accent-stripped)
TEAM_ALIASES = {
    # UCL / international
    "sporting clube de portugal": "sporting lisbon",
    "sporting cp": "sporting lisbon",
    "club atletico de madrid": "atletico madrid",
    "atletico de madrid": "atletico madrid",
    "fc internazionale milano": "inter milan",
    "inter milano": "inter milan",
    "internazionale": "inter milan",
    "borussia dortmund": "dortmund",
    "rb leipzig": "leipzig",
    "rasenballsport leipzig": "leipzig",
    "arsenal fc": "arsenal",
    "chelsea fc": "chelsea",
    "manchester city fc": "manchester city",
    "manchester united fc": "manchester united",
    "liverpool fc": "liverpool",
    "tottenham hotspur fc": "tottenham hotspur",
    "aston villa fc": "aston villa",
    "newcastle united fc": "newcastle united",
    "west ham united fc": "west ham",
    "wolverhampton wanderers fc": "wolves",
    "wolverhampton wanderers": "wolves",
    "nottingham forest fc": "nottingham forest",
    "brighton & hove albion fc": "brighton",
    "brighton and hove albion": "brighton",
    "brentford fc": "brentford",
    "fulham fc": "fulham",
    "crystal palace fc": "crystal palace",
    "everton fc": "everton",
    "ipswich town fc": "ipswich",
    "leicester city fc": "leicester",
    "southampton fc": "southampton",
    "paris saint-germain fc": "paris saint-germain",
    "paris saint germain": "paris saint-germain",
    "olympique de marseille": "marseille",
    "olympique lyonnais": "lyon",
    "stade rennais fc": "rennes",
    "rc lens": "lens",
    "ogc nice": "nice",
    "as monaco fc": "monaco",
    "fc girondins de bordeaux": "bordeaux",
    "fc nantes": "nantes",
    "fc lorient": "lorient",
    "fc metz": "metz",
    "stade brestois 29": "brest",
    "bayer 04 leverkusen": "bayer leverkusen",
    "bayer leverkusen": "leverkusen",
    "fc bayern munchen": "bayern munich",
    "fc bayern münchen": "bayern munich",
    "vfb stuttgart": "stuttgart",
    "eintracht frankfurt": "frankfurt",
    "sc freiburg": "freiburg",
    "1. fc union berlin": "union berlin",
    "1. fsv mainz 05": "mainz",
    "tsg 1899 hoffenheim": "hoffenheim",
    "sv werder bremen": "werder bremen",
    "vfl wolfsburg": "wolfsburg",
    "vfl bochum 1848": "bochum",
    "fc augsburg": "augsburg",
    "1. fc heidenheim 1846": "heidenheim",
    "fc st. pauli 1910": "st. pauli",
    "ac milan": "milan",
    "as roma": "roma",
    "ssc napoli": "napoli",
    "juventus fc": "juventus",
    "acf fiorentina": "fiorentina",
    "s.s. lazio": "lazio",
    "ss lazio": "lazio",
    "atalanta bc": "atalanta",
    "torino fc": "torino",
    "udinese calcio": "udinese",
    "us sassuolo calcio": "sassuolo",
    "fc empoli": "empoli",
    "hellas verona fc": "verona",
    "cagliari calcio": "cagliari",
    "bologna fc 1909": "bologna",
    "real madrid cf": "real madrid",
    "fc barcelona": "barcelona",
    "sevilla fc": "sevilla",
    "villarreal cf": "villarreal",
    "real betis balompie": "real betis",
    "real betis balompié": "real betis",
    "athletic club": "athletic bilbao",
    "real sociedad de futbol": "real sociedad",
    "deportivo alaves": "alaves",
    "getafe cf": "getafe",
    "rayo vallecano de madrid": "rayo vallecano",
    "ud las palmas": "las palmas",
    "cd leganes": "leganes",
    "real valladolid cf": "valladolid",
    "girona fc": "girona",
    "osasuna": "osasuna",
    "cd espanyol de barcelona": "espanyol",
}

# Query-parser aliases: user shorthand → canonical DB team name.
QUERY_TEAM_ALIASES = {
    "man city": "Manchester City FC",
    "man utd": "Manchester United FC",
    "man united": "Manchester United FC",
    "arsenal": "Arsenal FC",
    "liverpool": "Liverpool FC",
    "chelsea": "Chelsea FC",
    "spurs": "Tottenham Hotspur FC",
    "tottenham": "Tottenham Hotspur FC",
    "barca": "FC Barcelona",
    "barcelona": "FC Barcelona",
    "real madrid": "Real Madrid CF",
    "atletico": "Club Atlético de Madrid",
    "atletico madrid": "Club Atlético de Madrid",
    "psg": "Paris Saint-Germain FC",
    "paris sg": "Paris Saint-Germain FC",
    "paris saint germain": "Paris Saint-Germain FC",
    "juventus": "Juventus FC",
    "inter milan": "FC Internazionale Milano",
    "inter": "FC Internazionale Milano",
    "ac milan": "AC Milan",
    "milan": "AC Milan",
    "ajax": "AFC Ajax",
    "porto": "FC Porto",
    "benfica": "SL Benfica",
    "celtic": "Celtic FC",
    "rangers": "Rangers FC",
    "dortmund": "Borussia Dortmund",
    "bvb": "Borussia Dortmund",
    "leverkusen": "Bayer 04 Leverkusen",
    "bayern": "FC Bayern München",
    "munich": "FC Bayern München",
    "frankfurt": "Eintracht Frankfurt",
    "napoli": "SSC Napoli",
    "roma": "AS Roma",
    "lazio": "SS Lazio",
    "sevilla": "Sevilla FC",
    "villarreal": "Villarreal CF",
    "valencia": "Valencia CF",
    "athletic bilbao": "Athletic Club",
    "bilbao": "Athletic Club",
    "osasuna": "CA Osasuna",
    "alaves": "Deportivo Alavés",
    "girona": "Girona FC",
    "brighton": "Brighton & Hove Albion FC",
    "newcastle": "Newcastle United FC",
    "aston villa": "Aston Villa FC",
    "west ham": "West Ham United FC",
    "brentford": "Brentford FC",
    "fulham": "Fulham FC",
    "everton": "Everton FC",
    "wolves": "Wolverhampton Wanderers FC",
    "wolverhampton": "Wolverhampton Wanderers FC",
    "crystal palace": "Crystal Palace FC",
    "nottingham forest": "Nottingham Forest FC",
    "forest": "Nottingham Forest FC",
    "bournemouth": "AFC Bournemouth",
    "burnley": "Burnley FC",
    "leeds": "Leeds United FC",
    "club brugge": "Club Brugge KV",
    "brugge": "Club Brugge KV",
    "monaco": "AS Monaco FC",
    "galatasaray": "Galatasaray SK",
    "copenhagen": "FC København",
    "bodo glimt": "FK Bodø/Glimt",
    "duke": "Duke",
    "uconn": "Connecticut",
    "connecticut": "Connecticut",
    "unc": "North Carolina",
    "north carolina": "North Carolina",
    "ole miss": "Ole Miss",
    "pitt": "Pittsburgh",
    "pittsburgh": "Pittsburgh",
    "umass": "Massachusetts",
    "app state": "Appalachian State",
    "appalachian state": "Appalachian State",
    "fiu": "Florida International",
    "miami fl": "Miami",
    "miami oh": "Miami (OH)",
}

LEAGUE_ALIASES = {
    "pl": "Premier League",
    "epl": "Premier League",
    "premier league": "Premier League",
    "la liga": "Primera Division",
    "primera division": "Primera Division",
    "pd": "Primera Division",
    "sa": "Serie A",
    "serie a": "Serie A",
    "bundesliga": "Bundesliga",
    "bl1": "Bundesliga",
    "ligue 1": "Ligue 1",
    "fl1": "Ligue 1",
    "champions league": "UEFA Champions League",
    "ucl": "UEFA Champions League",
    "cl": "UEFA Champions League",
    "uefa champions league": "UEFA Champions League",
}

TEAM_VOCAB: List[str] = []
LEAGUE_VOCAB: List[str] = []


def reload_vocab(db_path: str = DB_PATH) -> Tuple[List[str], List[str]]:
    """Reload canonical team and league names from SQLite."""
    global TEAM_VOCAB, LEAGUE_VOCAB
    TEAM_VOCAB, LEAGUE_VOCAB = load_query_vocab(db_path)
    return TEAM_VOCAB, LEAGUE_VOCAB


reload_vocab()


def names_refer_to_same_team(
    left: Optional[str],
    right: Optional[str],
    sport_type: Optional[str] = None,
) -> bool:
    """True when two labels resolve to the same soccer or college team key."""
    if not left or not right:
        return False
    left_norm = normalize_team_name(left, sport_type=sport_type)
    right_norm = normalize_team_name(right, sport_type=sport_type)
    if left_norm == right_norm or left_norm in right_norm or right_norm in left_norm:
        return True
    sports = [sport_type] if sport_type else ["football", "college_football", "basketball"]
    for sport in sports:
        left_key = team_key(left, sport)
        right_key = team_key(right, sport)
        if left_key and left_key == right_key:
            return True
    return False


def normalize_team_name(name: Optional[str], sport_type: Optional[str] = None) -> str:
    """Remove common prefixes/suffixes and extra words for better matching."""
    if not name:
        return ""
    sport = (sport_type or "").strip().lower()
    if sport in {"college_football", "ncaaf", "cfb", "basketball", "ncaab", "cbb"}:
        return team_key(name, sport)
    name = str(name).lower().strip()
    name = "".join(
        c for c in unicodedata.normalize("NFD", name) if unicodedata.category(c) != "Mn"
    )
    name = name.replace(" & ", " and ")

    if name in TEAM_ALIASES:
        return TEAM_ALIASES[name]

    prefixes = ["afc ", "fc ", "club ", "ca "]
    for prefix in prefixes:
        if name.startswith(prefix):
            name = name[len(prefix) :].strip()
    name = name.replace(" de futbol", "").replace(" de futbol", "")
    suffixes = [" fc", " afc", " cf", " ud", " united", " city", " albion"]
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[: -len(suffix)].strip()

    if name in TEAM_ALIASES:
        return TEAM_ALIASES[name]

    return name


def fuzzy_match_team(
    raw: str,
    cutoff: float = 0.55,
    vocab: Optional[List[str]] = None,
    sport_type: Optional[str] = None,
) -> Optional[str]:
    """Map a raw team string to the best canonical DB team name."""
    if not raw:
        return raw
    key = raw.lower().strip()
    team_vocab = TEAM_VOCAB if vocab is None else vocab

    if key in QUERY_TEAM_ALIASES:
        alias = QUERY_TEAM_ALIASES[key]
        if not team_vocab or alias in team_vocab:
            return alias
        for name in team_vocab:
            if names_refer_to_same_team(alias, name, sport_type=sport_type):
                return name
        return alias

    for name in team_vocab:
        if key in name.lower() or name.lower() in key:
            return name
        if names_refer_to_same_team(raw, name, sport_type=sport_type):
            return name

    if team_vocab:
        vocab_lower = [team.lower() for team in team_vocab]
        matches = difflib.get_close_matches(key, vocab_lower, n=1, cutoff=cutoff)
        if matches:
            return team_vocab[vocab_lower.index(matches[0])]

    return raw


def fuzzy_match_league(
    raw: str,
    vocab: Optional[List[str]] = None,
) -> Optional[str]:
    """Map a raw league string to the best canonical DB league name."""
    if not raw:
        return raw
    key = raw.lower().strip()
    league_vocab = LEAGUE_VOCAB if vocab is None else vocab

    if key in LEAGUE_ALIASES:
        return LEAGUE_ALIASES[key]

    for name in league_vocab:
        if key in name.lower() or name.lower() in key:
            return name

    if league_vocab:
        vocab_lower = [league.lower() for league in league_vocab]
        matches = difflib.get_close_matches(key, vocab_lower, n=1, cutoff=0.6)
        if matches:
            return league_vocab[vocab_lower.index(matches[0])]

    return raw
