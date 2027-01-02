"""Sidebar configuration, key status, database counts, and session export."""

from __future__ import annotations

import streamlit as st

from agent_modules.ethics_agent_wrapper import ethics_check_status
from betting_edge.config import (
    DB_PATH,
    SPORT_TYPES,
    key_status_label,
    secret_is_set,
    sport_key_name,
)
from betting_edge.data import repository
from ui.admin import render_admin_tools
from ui.helpers import SESSION_LOG_DIR, ethics_status_label, session_log_path
from ui.state import initialize_selected_agent

SPORT_LABELS = {
    "football": "⚽ Soccer (Football-Data.org)",
    "college_football": "🏈 College Football",
    "basketball": "🏀 College Basketball",
}


def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Configuration")

        sport_type = st.radio(
            "Select Sport",
            options=list(SPORT_TYPES),
            format_func=lambda value: SPORT_LABELS.get(value),
            index=list(SPORT_TYPES).index(st.session_state.sport_type),
        )

        # API key status only — never display key material
        st.text_input(
            "Data Source API Key",
            value=key_status_label(secret_is_set(sport_key_name(sport_type))),
            disabled=True,
        )
        st.text_input(
            "Odds API Key (TheOddsAPI)",
            value=key_status_label(secret_is_set("ODDS_API_KEY")),
            disabled=True,
        )
        st.text_input(
            "Anthropic API Key",
            value=key_status_label(secret_is_set("ANTHROPIC_API_KEY")),
            disabled=True,
        )
        st.text_input(
            "Ethics Check",
            value=ethics_status_label(ethics_check_status()),
            disabled=True,
        )

        st.subheader("💵 Bet Budget per Pick")
        bet_budget = st.slider(
            "Max amount to stake on a single recommendation ($)",
            min_value=0,
            max_value=100,
            value=20,
            step=5,
        )
        st.session_state.bet_budget = bet_budget

        if st.button("🔌 Initialize Agent"):
            with st.spinner(f"Initializing {sport_type.replace('_', ' ').title()} Agent..."):
                initialized_agent = initialize_selected_agent(sport_type)

                if initialized_agent:
                    st.session_state.data_agent = initialized_agent
                    st.session_state.sport_type = sport_type
                    st.session_state.db_initialized = True
                    st.success(f"✅ {sport_type.replace('_', ' ').title()} Agent Connected!")
                    st.rerun()
                else:
                    st.session_state.data_agent = None
                    st.session_state.db_initialized = False
                    st.error("Failed to initialize agent. Check API key and logs.")

        st.divider()

        st.subheader("📊 Database Status")
        try:
            status = repository.database_status(DB_PATH)
            if status is not None:
                st.metric("Matches", status["matches"])
                st.metric("Statistics", status["stats"])
                st.metric("Odds Entries", status["odds"])
            else:
                st.info("Click 'Initialize Agent' to set up the database.")
        except Exception:
            st.info("Database not yet initialized")

        st.divider()
        st.subheader("📁 Session & Export")

        session_id = st.session_state.get("session_id", "unknown_session")
        log_path = session_log_path(session_id, SESSION_LOG_DIR)

        if log_path.exists():
            with open(log_path, "r") as handle:
                session_json_bytes = handle.read().encode("utf-8")

            st.text(f"Session ID: {session_id[:8]}...")
            st.download_button(
                label="⬇️ Download Session JSON",
                data=session_json_bytes,
                file_name=f"betting_edge_session_{session_id}.json",
                mime="application/json",
            )
        else:
            st.info("No deep analysis runs logged yet for this session.")

        st.divider()
        render_admin_tools()
