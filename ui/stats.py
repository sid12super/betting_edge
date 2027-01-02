"""Team statistics tab."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from betting_edge.config import DB_PATH
from betting_edge.data import repository
from ui.components import render_card
from ui.helpers import team_form_counts


def render_stats_tab() -> None:
    st.header("Team Statistics")
    if os.path.exists(DB_PATH):
        teams_df = repository.list_teams(st.session_state.sport_type, DB_PATH)

        if not teams_df.empty:
            selected_team = st.selectbox(
                "Select Team", teams_df["team_name"].tolist(), key="stats_team_select"
            )
            if selected_team:
                team_id = int(
                    teams_df[teams_df["team_name"] == selected_team]["team_id"].iloc[0]
                )
                if not st.session_state.data_agent:
                    st.info("Initialize the agent in the sidebar to load recent matches.")
                else:
                    recent = st.session_state.data_agent.get_recent_matches(team_id)
                    if not recent:
                        st.info(f"No finished matches found for {selected_team}.")
                    else:
                        form = team_form_counts(recent, team_id)
                        win_rate = form["win_rate"]
                        wr_cls = "pos" if win_rate >= 0.5 else ("warn" if win_rate >= 0.3 else "neg")
                        render_card(
                            f"Recent Form — {selected_team}",
                            icon="📈",
                            content_html=f"""
<div class="stat-strip">
<div class="stat-item"><div class="stat-num {wr_cls}">{win_rate:.0%}</div><div class="stat-lbl">Win Rate (Last {form['played']})</div></div>
<div class="stat-item"><div class="stat-num" style="color:#00E676;">{form['wins']}</div><div class="stat-lbl">Wins</div></div>
<div class="stat-item"><div class="stat-num" style="color:#8B8F97;">{form['draws']}</div><div class="stat-lbl">Draws</div></div>
<div class="stat-item"><div class="stat-num" style="color:#FF5252;">{form['losses']}</div><div class="stat-lbl">Losses</div></div>
</div>""",
                        )
                        recent_df = pd.DataFrame(recent)
                        cols_available = [
                            column
                            for column in [
                                "match_date",
                                "home_team_name",
                                "home_score",
                                "away_score",
                                "away_team_name",
                            ]
                            if column in recent_df.columns
                        ]
                        if cols_available:
                            st.dataframe(recent_df[cols_available], use_container_width=True)
