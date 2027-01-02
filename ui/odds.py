"""Live and stored odds tab."""

from __future__ import annotations

import streamlit as st

from betting_edge.config import DB_PATH
from betting_edge.data import repository
from security import check_rate_limit, safe_error_message
from ui.components import render_card
from ui.helpers import build_odds_dataframe, map_sport_to_odds_api
from ui.state import cached_upcoming_odds, get_odds_agent


def render_odds_tab() -> None:
    st.header("Betting Odds")

    odds_agent = get_odds_agent()
    if odds_agent is None:
        st.info("Unable to fetch live odds. Please ensure Odds API Key is set and agent initialized.")
    else:
        current_sport_type = st.session_state.sport_type
        sport_key = map_sport_to_odds_api(current_sport_type)

        render_card(
            "Live Odds Source",
            icon="💰",
            gradient="linear-gradient(135deg,#00D2FF 0%,#7B2FFF 100%)",
            content_html=f"""
            <div class="card-metric-row">
              <div class="card-metric">
                <div class="cm-label">Sport</div>
                <div class="cm-value" style="font-size:1.1rem;">{current_sport_type.replace("_", " ").title()}</div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Odds API Key</div>
                <div class="cm-value" style="font-size:1rem;"><code style="color:#00D2FF;">{sport_key}</code></div>
              </div>
            </div>
            <div class="cm-sub">Select regions &amp; markets below, then fetch live odds.</div>
            """,
        )

        regions = st.multiselect(
            "Regions",
            options=["us", "uk", "eu", "au", "us2"],
            default=["us", "eu"],
        )
        markets = st.multiselect(
            "Markets",
            options=["h2h", "spreads", "totals"],
            default=["h2h"],
        )

        if st.button("🔍 Fetch Latest Odds (Live)"):
            allowed, wait_msg = check_rate_limit(
                "odds", st.session_state.get("session_id", "anon")
            )
            if not allowed:
                st.warning(wait_msg)
            else:
                with st.spinner("Fetching odds from The Odds API..."):
                    try:
                        odds_data = cached_upcoming_odds(
                            sport=sport_key,
                            regions=",".join(regions) if regions else "us",
                            markets=",".join(markets) if markets else "h2h",
                        )
                        if odds_data:
                            odds_df = build_odds_dataframe(odds_data, error_handler=st.error)
                            if not odds_df.empty:
                                st.success("Odds fetched successfully!")
                                st.dataframe(odds_df, use_container_width=True)
                            else:
                                st.warning("No odds found for the selected criteria.")
                        else:
                            st.warning("No odds data returned from the API.")
                    except Exception as exc:
                        st.error(safe_error_message(exc, "Could not fetch odds."))

        st.markdown("### 🗄️ Stored Odds (Database)")
        stored_odds_df = repository.stored_odds(st.session_state.sport_type, DB_PATH)

        if not stored_odds_df.empty:
            st.dataframe(stored_odds_df, use_container_width=True)
        else:
            st.info("No odds stored in the database for the current sport type.")
