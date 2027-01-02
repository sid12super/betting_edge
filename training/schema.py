"""Load matches and odds through betting_edge.data.repository."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from betting_edge.config import DB_PATH
from betting_edge.data import repository
from training.constants import FINISHED_STATUSES, normalize_sport


MATCH_COLUMNS = [
    "match_id",
    "sport_type",
    "league_id",
    "league_name",
    "season",
    "match_date",
    "home_team_id",
    "home_team_name",
    "away_team_id",
    "away_team_name",
    "home_score",
    "away_score",
    "status",
]


def table_exists(db_path: str, table: str) -> bool:
    if not db_path or not Path(db_path).is_file():
        return False
    return repository.table_exists(table, db_path)


def load_matches(
    db_path: str = DB_PATH,
    sport_type: Optional[str] = None,
    finished_only: bool = True,
) -> pd.DataFrame:
    """Load matches from the app `matches` table via the repository connection."""
    if not table_exists(db_path, "matches"):
        return pd.DataFrame(columns=MATCH_COLUMNS)

    conn = repository.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM matches", conn)
    finally:
        conn.close()

    if df.empty:
        return df

    if sport_type:
        sport = normalize_sport(sport_type)
        df = df[df["sport_type"].map(normalize_sport) == sport]

    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True, errors="coerce")
    if finished_only:
        status = df["status"].fillna("").astype(str).str.lower()
        df = df[status.isin(FINISHED_STATUSES)]
        df = df[df["home_score"].notna() & df["away_score"].notna()]
        df = df[df["match_date"].notna()]
        df = df[df["home_team_name"].notna() & df["away_team_name"].notna()]

    df = df.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    return df


def load_odds(db_path: str = DB_PATH, match_id: Optional[int] = None) -> pd.DataFrame:
    empty = pd.DataFrame(
        columns=[
            "odds_id",
            "match_id",
            "bookmaker",
            "bet_type",
            "home_team_odds",
            "draw_odds",
            "away_team_odds",
            "last_updated",
        ]
    )
    if not table_exists(db_path, "odds"):
        return empty
    conn = repository.connect(db_path)
    try:
        if match_id is None:
            df = pd.read_sql_query("SELECT * FROM odds", conn)
        else:
            df = pd.read_sql_query(
                "SELECT * FROM odds WHERE match_id = ?",
                conn,
                params=(int(match_id),),
            )
    finally:
        conn.close()
    return df


def ensure_schema(db_path: str = DB_PATH) -> None:
    """Create the app tables if they do not already exist."""
    repository.init_database(db_path)
