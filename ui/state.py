"""Session-state defaults, cached agents, and Odds API helpers."""

from __future__ import annotations

import uuid
from typing import Optional

import streamlit as st

from betting_edge.agents.prediction import PredictionAgent, load_prediction_agent
from betting_edge.agents.verification import VerificationAgent, load_verification_agent
from betting_edge.config import secret_is_set
from betting_edge.data.providers import OddsAgent
from betting_edge.pipeline import BettingEdgePipeline, load_pipeline
from security import odds_cache_ttl_seconds, safe_error_message
from utils import init_data_agent


def ensure_session_state() -> None:
    """Initialize session keys. Secret values are never copied into session state."""
    if "data_agent" not in st.session_state:
        st.session_state.data_agent = None
    if "sport_type" not in st.session_state:
        st.session_state.sport_type = "football"
    if "db_initialized" not in st.session_state:
        st.session_state.db_initialized = False
    if "odds_agent" not in st.session_state:
        st.session_state.odds_agent = None
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "scan_results" not in st.session_state:
        st.session_state.scan_results = None
    if "scan_league_label" not in st.session_state:
        st.session_state.scan_league_label = ""


@st.cache_resource(show_spinner=False)
def get_cached_pipeline() -> BettingEdgePipeline:
    return load_pipeline()


@st.cache_resource(show_spinner=False)
def get_cached_prediction_agent() -> PredictionAgent:
    return load_prediction_agent()


@st.cache_resource(show_spinner=False)
def get_cached_verification_agent(sport_type: str) -> VerificationAgent:
    return load_verification_agent(sport_type=sport_type)


@st.cache_data(ttl=odds_cache_ttl_seconds(), show_spinner=False)
def cached_upcoming_odds(sport: str, regions: str, markets: str):
    agent = OddsAgent()
    return agent.get_upcoming_odds(sport=sport, regions=regions, markets=markets)


def get_odds_agent() -> Optional[OddsAgent]:
    if st.session_state.odds_agent is None:
        try:
            if not secret_is_set("ODDS_API_KEY"):
                st.error("Odds API Key not found. Please set ODDS_API_KEY in Streamlit secrets or your .env file.")
                return None
            st.session_state.odds_agent = OddsAgent()
        except ValueError as exc:
            st.error(safe_error_message(exc, "Failed to initialize the Odds API. Check that ODDS_API_KEY is set."))
            st.session_state.odds_agent = None
        except Exception as exc:
            st.error(safe_error_message(exc, "An unexpected error occurred initializing the Odds API."))
            st.session_state.odds_agent = None
    return st.session_state.odds_agent


def initialize_selected_agent(sport_type: str):
    """Warm up the DataAgent for the selected sport using the current public helper."""
    return init_data_agent(sport_type)
