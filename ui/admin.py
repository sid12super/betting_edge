"""Admin-gated Manual Data Tools in the sidebar."""

from __future__ import annotations

import streamlit as st

from betting_edge.config import (
    FOOTBALL_LEAGUE_IDS,
    default_college_year,
    default_football_season,
    season_input_max,
)
from security import (
    admin_password_configured,
    admin_password_matches,
    check_rate_limit,
    safe_error_message,
)


def render_admin_tools() -> None:
    # Manual data fetching is an admin-only, DB-writing surface.
    if not st.session_state.data_agent:
        return

    if not admin_password_configured():
        st.caption("Manual data tools are disabled until ADMIN_PASSWORD is set.")
    else:
        if "admin_unlocked" not in st.session_state:
            st.session_state.admin_unlocked = False
        if not st.session_state.admin_unlocked:
            admin_candidate = st.text_input("Admin password", type="password", key="admin_password_input")
            if st.button("Unlock admin tools"):
                if admin_password_matches(admin_candidate):
                    st.session_state.admin_unlocked = True
                    st.rerun()
                else:
                    st.error("Incorrect admin password.")
    if st.session_state.get("admin_unlocked"):
        with st.expander("🛠️ Manual Data Tools"):
            st.subheader("Fetch Data Manually")

            if st.session_state.sport_type == "football":
                league_options = FOOTBALL_LEAGUE_IDS
                selected_league = st.selectbox(
                    "Select League", options=list(league_options.keys())
                )
                season = st.number_input(
                    "Season",
                    min_value=2020,
                    max_value=season_input_max(),
                    value=default_football_season(),
                )

                if st.button("📥 Fetch Matches"):
                    allowed, wait_msg = check_rate_limit(
                        "data_fetch", st.session_state.get("session_id", "anon")
                    )
                    if not allowed:
                        st.warning(wait_msg)
                    else:
                        with st.spinner("Fetching..."):
                            try:
                                league_id = league_options[selected_league]
                                matches = st.session_state.data_agent.fetch_matches(
                                    league_id=league_id, season=season
                                )
                                if matches:
                                    count = 0
                                    for match in matches:
                                        st.session_state.data_agent.store_match(match)
                                        count += 1
                                    st.success(f"Stored {count} matches!")
                                    st.rerun()
                                else:
                                    st.warning("No matches found.")
                            except Exception as exc:
                                st.error(safe_error_message(exc, "Could not fetch matches."))

            else:
                year = st.number_input(
                    "Year",
                    min_value=2020,
                    max_value=season_input_max(),
                    value=default_college_year(),
                )
                if st.button("📥 Fetch Games"):
                    allowed, wait_msg = check_rate_limit(
                        "data_fetch", st.session_state.get("session_id", "anon")
                    )
                    if not allowed:
                        st.warning(wait_msg)
                    else:
                        with st.spinner("Fetching..."):
                            try:
                                matches = st.session_state.data_agent.fetch_matches(
                                    year=year
                                )
                                if matches:
                                    count = 0
                                    for match in matches:
                                        st.session_state.data_agent.store_match(match)
                                        count += 1
                                    st.success(f"Stored {count} games!")
                                    st.rerun()
                                else:
                                    st.warning("No games found.")
                            except Exception as exc:
                                st.error(safe_error_message(exc, "Could not fetch games."))
