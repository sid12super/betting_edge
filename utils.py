# /utils.py

import streamlit as st
import pandas as pd
import sqlite3
import os
from data_agent import DataAgent
from typing import Optional

from config import DB_PATH, get_secret
from security import safe_error_message, safe_log


def init_data_agent(sport_type: str = "football"):
    odds_api_key = get_secret("ODDS_API_KEY")

    if "data_agent" not in st.session_state or \
       (st.session_state.data_agent is None) or \
       (st.session_state.data_agent.sport_type != sport_type):

        if odds_api_key is None:
            st.warning("ODDS_API_KEY not found. Live odds fetching will be disabled.")

        try:
            st.session_state.data_agent = DataAgent(
                sport_type=sport_type,
                db_path=DB_PATH,
                odds_api_key=odds_api_key
            )
            st.session_state.current_sport_type = sport_type
            st.success(f"DataAgent initialized for {sport_type}.")
        except ValueError as e:
            safe_log(f"Failed to initialize DataAgent for {sport_type}: {e}")
            st.error(safe_error_message(e, "Failed to initialize the data agent. Check that the sport API key is set."))
            st.session_state.data_agent = None
            st.session_state.current_sport_type = None
            return None
    return st.session_state.data_agent


def get_db_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def fetch_matches_from_db(sport_type: str, team_name: Optional[str] = None,
                          away_team_name: Optional[str] = None,
                          league_name: Optional[str] = None, season: Optional[int] = None,
                          year: Optional[int] = None) -> pd.DataFrame:
    conn = get_db_connection()
    query = "SELECT * FROM matches WHERE sport_type = ?"
    params = [sport_type]

    if team_name and away_team_name:
        query += (
            " AND ("
            "(home_team_name LIKE ? AND away_team_name LIKE ?) OR "
            "(home_team_name LIKE ? AND away_team_name LIKE ?)"
            ")"
        )
        params.extend([
            f"%{team_name}%", f"%{away_team_name}%",
            f"%{away_team_name}%", f"%{team_name}%",
        ])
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


def get_unique_leagues(sport_type: str) -> list[str]:
    """Get all unique leagues for the selected sport_type from the DB."""
    if not os.path.exists(DB_PATH):
        return ["All Leagues"]
    conn = get_db_connection()
    query = "SELECT DISTINCT league_name FROM matches WHERE sport_type = ? ORDER BY league_name"
    try:
        df = pd.read_sql_query(query, conn, params=(sport_type,))
        conn.close()
        return ["All Leagues"] + df["league_name"].tolist()
    except Exception as e:
        safe_log(f"Error getting unique leagues for sport_type {sport_type}: {e}")
        conn.close()
        return ["All Leagues"]
