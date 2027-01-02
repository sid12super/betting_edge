# /utils.py

import streamlit as st
import pandas as pd
from data_agent import DataAgent
from typing import Optional

from betting_edge.config import DB_PATH, get_secret
from betting_edge.data import repository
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
    return repository.connect(DB_PATH)


def fetch_matches_from_db(sport_type: str, team_name: Optional[str] = None,
                          away_team_name: Optional[str] = None,
                          league_name: Optional[str] = None, season: Optional[int] = None,
                          year: Optional[int] = None) -> pd.DataFrame:
    return repository.fetch_matches(
        sport_type=sport_type,
        team_name=team_name,
        away_team_name=away_team_name,
        league_name=league_name,
        season=season,
        year=year,
        db_path=DB_PATH,
    )


def get_unique_leagues(sport_type: str) -> list[str]:
    """Get all unique leagues for the selected sport_type from the DB."""
    try:
        return repository.get_unique_leagues(sport_type, DB_PATH)
    except Exception as e:
        safe_log(f"Error getting unique leagues for sport_type {sport_type}: {e}")
        return ["All Leagues"]
