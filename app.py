"""Betting Edge Streamlit entrypoint."""

from __future__ import annotations

import streamlit as st

from agent_modules.ethics_agent_wrapper import ethics_check_status
from betting_edge.config import missing_secrets
from ui.assistant_tab import render_assistant_tab
from ui.dashboard import render_dashboard_tab
from ui.odds import render_odds_tab
from ui.sidebar import render_sidebar
from ui.state import ensure_session_state
from ui.stats import render_stats_tab
from ui.styles import apply_styles


def main() -> None:
    st.set_page_config(
        page_title="Betting Edge",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()
    ensure_session_state()

    st.markdown('<div class="be-header">⚽ Betting Edge</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="be-subtitle">AI-Powered Sports Intelligence · Prediction · Verification · Ethics</div>',
        unsafe_allow_html=True,
    )

    missing = missing_secrets()
    if missing:
        st.warning(
            "Missing API keys: "
            + ", ".join(missing)
            + ". Add them to Streamlit secrets or a local `.env` file. "
            "The app can start without them, but queries, live data, and recommendations need the matching keys."
        )
    if ethics_check_status() != "active":
        st.warning(
            "Ethics check is disabled. Recommendations will be flagged as not safety-checked "
            "and bet suggestions will be blocked until the classifier model is available."
        )

    st.divider()
    render_sidebar()

    if not st.session_state.data_agent:
        st.info("👋 Welcome! Please select a sport and click 'Initialize Agent' in the sidebar to begin.")
        return

    tab_assistant, tab_dashboard, tab_stats, tab_odds = st.tabs(
        ["🤖 AI Assistant", "🏠 Dashboard", "📊 Statistics", "💰 Odds"]
    )
    with tab_assistant:
        render_assistant_tab()
    with tab_dashboard:
        render_dashboard_tab()
    with tab_stats:
        render_stats_tab()
    with tab_odds:
        render_odds_tab()


if __name__ == "__main__":
    main()
