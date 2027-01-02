"""SQLite access for matches, stats, odds, and dashboard queries."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

from betting_edge.config import DB_PATH


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    return sqlite3.connect(db_path, check_same_thread=False)


def init_database(db_path: str = DB_PATH) -> None:
    """Create the matches, match_stats, odds, and user_profiles tables if needed."""
    conn = connect(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS matches (
            match_id INTEGER PRIMARY KEY, sport_type TEXT, league_id INTEGER,
            league_name TEXT, season INTEGER, match_date TEXT, home_team_id INTEGER,
            home_team_name TEXT, away_team_id INTEGER, away_team_name TEXT,
            home_score INTEGER, away_score INTEGER, status TEXT, venue TEXT, last_updated TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS match_stats (
            stat_id INTEGER PRIMARY KEY AUTOINCREMENT, match_id INTEGER, team_id INTEGER,
            team_name TEXT, shots_on_goal INTEGER, total_shots INTEGER, ball_possession INTEGER,
            last_updated TEXT, FOREIGN KEY (match_id) REFERENCES matches(match_id)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS odds (
            odds_id INTEGER PRIMARY KEY AUTOINCREMENT, match_id INTEGER, bookmaker TEXT,
            bet_type TEXT, home_team_odds REAL, draw_odds REAL, away_team_odds REAL, last_updated TEXT,
            FOREIGN KEY (match_id) REFERENCES matches(match_id)
        )
        """
    )

    cursor.execute(
        "CREATE TABLE IF NOT EXISTS user_profiles (user_id INTEGER PRIMARY KEY, username TEXT UNIQUE)"
    )

    conn.commit()
    conn.close()


def store_match(match_data: Dict, sport_type: str, db_path: str = DB_PATH) -> None:
    conn = connect(db_path)
    cursor = conn.cursor()
    try:
        fixture, league, teams, goals = (
            match_data["fixture"],
            match_data["league"],
            match_data["teams"],
            match_data["goals"],
        )
        cursor.execute(
            """
            INSERT OR REPLACE INTO matches (
                match_id, sport_type, league_id, league_name, season, match_date,
                home_team_id, home_team_name, away_team_id, away_team_name,
                home_score, away_score, status, venue, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fixture["id"],
                sport_type,
                league["id"],
                league["name"],
                league["season"],
                fixture["date"],
                teams["home"]["id"],
                teams["home"]["name"],
                teams["away"]["id"],
                teams["away"]["name"],
                goals["home"],
                goals["away"],
                fixture["status"]["long"],
                fixture["venue"]["name"],
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def store_odds(
    match_id: int,
    bookmaker: str,
    home_team_odds,
    draw_odds,
    away_team_odds,
    db_path: str = DB_PATH,
    bet_type: str = "h2h",
) -> None:
    conn = connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO odds (
                match_id, bookmaker, bet_type, home_team_odds, draw_odds, away_team_odds, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                bookmaker,
                bet_type,
                home_team_odds,
                draw_odds,
                away_team_odds,
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _safe_fetch_one(query: str, params: tuple, db_path: str = DB_PATH) -> Dict:
    conn = connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    try:
        cursor.execute(query, params)
        row = cursor.fetchone()
        return dict(row) if row is not None else {}
    except Exception:
        # Missing tables or malformed SQL return an empty dict, matching DataAgent.
        return {}
    finally:
        conn.close()


def get_full_match_context(match_id: int, db_path: str = DB_PATH) -> Dict:
    match_details = _safe_fetch_one(
        "SELECT * FROM matches WHERE match_id = ?",
        (match_id,),
        db_path,
    )
    home_team_id = match_details.get("home_team_id", -1)
    home_stats = _safe_fetch_one(
        "SELECT ball_possession, total_shots, shots_on_goal FROM match_stats WHERE match_id = ? AND team_id = ?",
        (match_id, home_team_id),
        db_path,
    )
    latest_odds = _safe_fetch_one(
        "SELECT bookmaker, home_team_odds, away_team_odds, draw_odds FROM odds WHERE match_id = ? ORDER BY last_updated DESC LIMIT 1",
        (match_id,),
        db_path,
    )
    return {
        "match_details": match_details,
        "home_team_stats": home_stats,
        "latest_odds": latest_odds,
    }


def get_latest_odds_tuple(match_id: int, db_path: str = DB_PATH) -> Optional[Tuple]:
    conn = connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT home_team_odds, away_team_odds, draw_odds FROM odds WHERE match_id = ? ORDER BY last_updated DESC LIMIT 1",
        (match_id,),
    )
    row = cursor.fetchone()
    conn.close()
    return row


def get_latest_odds_row(match_id: int, db_path: str = DB_PATH) -> Optional[Dict]:
    """Return the newest stored odds row, including last_updated, or None."""
    row = _safe_fetch_one(
        """
        SELECT home_team_odds, away_team_odds, draw_odds, last_updated
        FROM odds WHERE match_id = ? ORDER BY last_updated DESC LIMIT 1
        """,
        (match_id,),
        db_path,
    )
    return row or None


def get_match_odds_lookup(match_id: int, db_path: str = DB_PATH) -> Optional[Tuple]:
    conn = connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT home_team_name, away_team_name, sport_type, league_name, status FROM matches WHERE match_id = ?",
        (match_id,),
    )
    row = cursor.fetchone()
    conn.close()
    return row


def get_recent_matches(team_id: int, limit: int = 5, db_path: str = DB_PATH) -> List[Dict]:
    conn = connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT * FROM matches
        WHERE (home_team_id = ? OR away_team_id = ?)
          AND (status = 'FINISHED' OR status = 'completed' OR status = 'Match Finished')
        ORDER BY match_date DESC
        LIMIT ?
        """,
        (team_id, team_id, limit),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def fetch_matches(
    sport_type: str,
    team_name: Optional[str] = None,
    away_team_name: Optional[str] = None,
    league_name: Optional[str] = None,
    season: Optional[int] = None,
    year: Optional[int] = None,
    db_path: str = DB_PATH,
) -> pd.DataFrame:
    conn = connect(db_path)
    query = "SELECT * FROM matches WHERE sport_type = ?"
    params: List = [sport_type]

    if team_name and away_team_name:
        query += (
            " AND ("
            "(home_team_name LIKE ? AND away_team_name LIKE ?) OR "
            "(home_team_name LIKE ? AND away_team_name LIKE ?)"
            ")"
        )
        params.extend(
            [
                f"%{team_name}%",
                f"%{away_team_name}%",
                f"%{away_team_name}%",
                f"%{team_name}%",
            ]
        )
    elif team_name:
        query += " AND (home_team_name LIKE ? OR away_team_name LIKE ?)"
        params.extend([f"%{team_name}%", f"%{team_name}%"])

    if league_name and league_name != "All Leagues":
        query += " AND league_name LIKE ?"
        params.append(f"%{league_name}%")

    if sport_type == "football" and season is not None:
        query += " AND season = ?"
        params.append(season)
    elif sport_type in ["college_football", "basketball"] and year is not None:
        query += " AND season = ?"
        params.append(year)

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def get_unique_leagues(sport_type: str, db_path: str = DB_PATH) -> List[str]:
    if not os.path.exists(db_path):
        return ["All Leagues"]
    conn = connect(db_path)
    query = "SELECT DISTINCT league_name FROM matches WHERE sport_type = ? ORDER BY league_name"
    try:
        df = pd.read_sql_query(query, conn, params=(sport_type,))
        conn.close()
        return ["All Leagues"] + df["league_name"].tolist()
    except Exception:
        conn.close()
        raise


def table_exists(table_name: str, db_path: str = DB_PATH) -> bool:
    conn = connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    exists = cursor.fetchone() is not None
    conn.close()
    return exists


def database_status(db_path: str = DB_PATH) -> Optional[Dict[str, int]]:
    """Return sidebar table counts, or None when the matches table is missing."""
    conn = connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='matches'"
        )
        if not cursor.fetchone():
            return None
        cursor.execute("SELECT COUNT(*) FROM matches")
        match_count = cursor.fetchone()[0]
        cursor.execute(
            "SELECT COUNT(*) FROM match_stats"
            if _table_exists_cursor(cursor, "match_stats")
            else "SELECT 0"
        )
        stats_count = cursor.fetchone()[0]
        cursor.execute(
            "SELECT COUNT(*) FROM odds"
            if _table_exists_cursor(cursor, "odds")
            else "SELECT 0"
        )
        odds_count = cursor.fetchone()[0]
        return {
            "matches": match_count,
            "stats": stats_count,
            "odds": odds_count,
        }
    finally:
        conn.close()


def _table_exists_cursor(cursor: sqlite3.Cursor, table_name: str) -> bool:
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cursor.fetchone() is not None


def scan_upcoming_matches(
    league_name: str,
    limit: int,
    db_path: str = DB_PATH,
) -> pd.DataFrame:
    conn = connect(db_path)
    df = pd.read_sql_query(
        """SELECT match_id, match_date, home_team_id, home_team_name,
                  away_team_id, away_team_name, league_name, season, status, sport_type
           FROM matches
           WHERE sport_type = 'football'
             AND league_name = ?
             AND status NOT IN (
                 'FINISHED','COMPLETED','MATCH FINISHED','Match Finished',
                 'finished','completed','Match Cancelled'
             )
             AND match_date >= datetime('now', '-1 day')
             AND match_id IS NOT NULL
             AND home_team_name IS NOT NULL AND home_team_name != ''
             AND away_team_name IS NOT NULL AND away_team_name != ''
           ORDER BY match_date ASC
           LIMIT ?""",
        conn,
        params=(league_name, limit),
    )
    conn.close()
    return df


def dashboard_counts(sport_type: str, db_path: str = DB_PATH) -> Dict[str, int]:
    conn = connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) FROM matches WHERE match_date >= datetime('now', '-7 days') AND sport_type = ?",
        (sport_type,),
    )
    recent_matches = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(*) FROM matches WHERE match_date >= datetime('now') "
        "AND status NOT IN ('Match Finished', 'Match Cancelled', 'completed') "
        "AND sport_type = ?",
        (sport_type,),
    )
    upcoming_matches = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(DISTINCT m.match_id) "
        "FROM odds o JOIN matches m ON o.match_id = m.match_id "
        "WHERE m.sport_type = ?",
        (sport_type,),
    )
    matches_with_odds = cursor.fetchone()[0]
    conn.close()
    return {
        "recent_matches": recent_matches,
        "upcoming_matches": upcoming_matches,
        "matches_with_odds": matches_with_odds,
    }


def league_coverage(sport_type: str, db_path: str = DB_PATH) -> pd.DataFrame:
    conn = connect(db_path)
    df = pd.read_sql_query(
        "SELECT league_name, COUNT(*) as matches FROM matches "
        "WHERE sport_type = ? AND league_name IS NOT NULL "
        "GROUP BY league_name ORDER BY matches DESC",
        conn,
        params=(sport_type,),
    )
    conn.close()
    return df


def list_teams(sport_type: str, db_path: str = DB_PATH) -> pd.DataFrame:
    conn = connect(db_path)
    query = (
        "SELECT DISTINCT home_team_name as team_name, home_team_id as team_id "
        "FROM matches WHERE sport_type = ? "
        "UNION "
        "SELECT DISTINCT away_team_name, away_team_id FROM matches WHERE sport_type = ? "
        "ORDER BY team_name"
    )
    df = pd.read_sql_query(query, conn, params=(sport_type, sport_type))
    conn.close()
    return df


def stored_odds(sport_type: str, db_path: str = DB_PATH, limit: int = 50) -> pd.DataFrame:
    conn = connect(db_path)
    query = """
        SELECT
            m.league_name,
            m.match_date,
            m.home_team_name,
            o.home_team_odds,
            o.draw_odds,
            o.away_team_odds,
            m.away_team_name,
            o.bookmaker
        FROM odds o
        JOIN matches m ON o.match_id = m.match_id
        WHERE m.sport_type = ?
        ORDER BY m.match_date DESC
        LIMIT ?;
    """
    df = pd.read_sql_query(query, conn, params=(sport_type, limit))
    conn.close()
    return df


def load_team_vocab(db_path: str = DB_PATH) -> List[str]:
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT DISTINCT home_team_name FROM matches WHERE home_team_name IS NOT NULL "
            "UNION "
            "SELECT DISTINCT away_team_name FROM matches WHERE away_team_name IS NOT NULL"
        )
        teams = sorted({row[0] for row in cursor.fetchall()})
        conn.close()
        return teams
    except Exception:
        return []


def load_league_vocab(db_path: str = DB_PATH) -> List[str]:
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT league_name FROM matches WHERE league_name IS NOT NULL")
        leagues = sorted({row[0] for row in cursor.fetchall()})
        conn.close()
        return leagues
    except Exception:
        return []


def load_query_vocab(db_path: str = DB_PATH) -> Tuple[List[str], List[str]]:
    return load_team_vocab(db_path), load_league_vocab(db_path)
