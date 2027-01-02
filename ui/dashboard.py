"""Dashboard tab: database overview, session analytics, and latest matches."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from betting_edge.config import DB_PATH
from betting_edge.data import repository
from ui.components import render_card
from ui.helpers import load_session_entries, summarize_session_entries

_DARK_LAYOUT = dict(
    paper_bgcolor="rgba(14,17,23,0)",
    plot_bgcolor="rgba(14,17,23,0)",
    font_color="#8B8F97",
    margin=dict(l=0, r=0, t=28, b=0),
)

_LEAGUE_COLORS = [
    "#00D2FF", "#2BB8FF", "#569EFF", "#7B84FF",
    "#9D6AFF", "#BF50FF", "#E036FF", "#FF0080",
]
_BUCKET_COLORS = {
    "SAFE_PICK": "#00E676",
    "Safe Pick": "#00E676",
    "Value Bet": "#FFB300",
    "VALUE_BET": "#FFB300",
    "High Risk": "#FF5252",
    "HIGH_RISK": "#FF5252",
    "Explanation Only": "#8B8F97",
    "EXPLANATION_ONLY": "#8B8F97",
}


def render_dashboard_tab() -> None:
    st.header(
        f"Dashboard Overview ({st.session_state.sport_type.replace('_', ' ').title()})"
    )

    if os.path.exists(DB_PATH):
        counts = repository.dashboard_counts(st.session_state.sport_type, DB_PATH)
        recent_matches = counts["recent_matches"]
        upcoming_matches = counts["upcoming_matches"]
        matches_with_odds = counts["matches_with_odds"]

        render_card(
            "Database Overview",
            icon="📊",
            content_html=f"""
            <div class="stat-strip">
              <div class="stat-item">
                <div class="stat-num">{recent_matches}</div>
                <div class="stat-lbl">Recent Matches (7d)</div>
              </div>
              <div class="stat-item">
                <div class="stat-num" style="color:#00D2FF;">{upcoming_matches}</div>
                <div class="stat-lbl">Upcoming Matches</div>
              </div>
              <div class="stat-item">
                <div class="stat-num" style="color:#7B2FFF;">{matches_with_odds}</div>
                <div class="stat-lbl">Matches with Odds</div>
              </div>
            </div>
            """,
        )

        st.divider()
        st.subheader("📈 Analysis Activity")

        all_entries = load_session_entries()

        if not all_entries:
            st.info("No analysis sessions logged yet. Run a deep analysis in the AI Assistant tab to start tracking.")
        else:
            summary = summarize_session_entries(all_entries)
            metric_1, metric_2, metric_3, metric_4, metric_5 = st.columns(5)
            metric_1.metric("Total Analyses", summary["total"])
            metric_2.metric(
                "Avg Value Edge",
                f"{summary['avg_edge']:.2%}" if summary["avg_edge"] is not None else "N/A",
            )
            metric_3.metric("Ethics Pass Rate", f"{summary['pass_rate']:.0%}")
            top_team = summary["top_team"]
            metric_4.metric("Top Team", top_team[:22] if top_team != "N/A" else "N/A")
            metric_5.metric("Top Bucket", summary["top_bucket_short"])

            st.markdown("")

            chart_1, chart_2 = st.columns(2)

            with chart_1:
                st.markdown("**Analyses by League**")
                league_items = sorted(summary["league_counts"].items(), key=lambda item: -item[1])[:8]
                league_labels = [item[0] for item in league_items]
                league_values = [item[1] for item in league_items]
                league_colors = [_LEAGUE_COLORS[i % len(_LEAGUE_COLORS)] for i in range(len(league_labels))]
                fig_league = px.bar(
                    x=league_values,
                    y=league_labels,
                    orientation="h",
                    labels={"x": "Analyses", "y": ""},
                    color=league_labels,
                    color_discrete_sequence=league_colors,
                )
                fig_league.update_layout(**_DARK_LAYOUT, showlegend=False)
                fig_league.update_traces(marker_line_width=0)
                fig_league.update_xaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False)
                fig_league.update_yaxes(gridcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_league, use_container_width=True)

            with chart_2:
                st.markdown("**Behavior Bucket Distribution**")
                buckets = summary["buckets"]
                if buckets:
                    from collections import Counter

                    bucket_counts = Counter(buckets)
                    bucket_short = {}
                    for key, value in bucket_counts.items():
                        short = key.split("(")[0].strip()
                        bucket_short[short] = bucket_short.get(short, 0) + value
                    bucket_labels = list(bucket_short.keys())
                    bucket_values = list(bucket_short.values())
                    bucket_colors = [_BUCKET_COLORS.get(label, "#7B2FFF") for label in bucket_labels]
                    fig_bucket = px.bar(
                        x=bucket_labels,
                        y=bucket_values,
                        labels={"x": "", "y": "Count"},
                        color=bucket_labels,
                        color_discrete_sequence=bucket_colors,
                    )
                    fig_bucket.update_layout(**_DARK_LAYOUT, showlegend=False)
                    fig_bucket.update_traces(marker_line_width=0)
                    fig_bucket.update_xaxes(gridcolor="rgba(0,0,0,0)")
                    fig_bucket.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False)
                    st.plotly_chart(fig_bucket, use_container_width=True)

            st.markdown("**Matches Stored in Database by League**")
            st.caption("Shows what's already fetched — gaps here = use Manual Data Tools to fill")
            pie_df = repository.league_coverage(st.session_state.sport_type, DB_PATH)
            if not pie_df.empty:
                pie_colors = [_LEAGUE_COLORS[i % len(_LEAGUE_COLORS)] for i in range(len(pie_df))]
                fig_pie = px.pie(
                    pie_df,
                    values="matches",
                    names="league_name",
                    hole=0.45,
                    color_discrete_sequence=pie_colors,
                )
                fig_pie.update_traces(
                    textposition="outside",
                    textinfo="label+percent",
                    textfont_color="#E8EAED",
                    marker=dict(line=dict(color="rgba(14,17,23,1)", width=2)),
                )
                fig_pie.update_layout(
                    **_DARK_LAYOUT,
                    showlegend=True,
                    legend=dict(
                        font_color="#8B8F97",
                        orientation="v",
                    ),
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No matches in database yet for this sport type.")

        st.divider()
        st.subheader("📅 Latest Matches")

        try:
            leagues = repository.get_unique_leagues(st.session_state.sport_type, DB_PATH)
        except Exception:
            leagues = ["All Leagues"]
        col_f1, col_f2, col_f3, col_f4 = st.columns([2, 1, 1, 2])

        with col_f1:
            selected_league_filter = st.selectbox(
                "Filter by League",
                options=leagues,
                key="dash_league_filter",
            )
        with col_f2:
            st.checkbox("Past", value=True, key="dash_past")
        with col_f3:
            st.checkbox("Future", value=True, key="dash_future")
        with col_f4:
            st.slider("Show", 10, 100, 20)

        matches_df = repository.fetch_matches(
            sport_type=st.session_state.sport_type,
            league_name=selected_league_filter,
            db_path=DB_PATH,
        )

        if not matches_df.empty:
            matches_df["match_date"] = pd.to_datetime(
                matches_df["match_date"]
            ).dt.strftime("%Y-%m-%d %H:%M")
            matches_df["Score"] = matches_df.apply(
                lambda row: f"{int(row['home_score']) if pd.notna(row['home_score']) else 0} - "
                f"{int(row['away_score']) if pd.notna(row['away_score']) else 0}",
                axis=1,
            )
            st.dataframe(
                matches_df[
                    [
                        "league_name",
                        "match_date",
                        "home_team_name",
                        "Score",
                        "away_team_name",
                        "status",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No matches in database. Use the AI Assistant or sidebar tools.")
    else:
        st.info("🔧 Database not found.")
