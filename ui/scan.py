"""League scan mode for upcoming football fixtures."""

from __future__ import annotations

import streamlit as st

from betting_edge.config import DB_PATH, SCAN_LEAGUES
from betting_edge.data import repository
from security import check_rate_limit, scan_match_limit
from ui.components import render_card
from ui.helpers import (
    filter_scan_results,
    format_scan_bet_side,
    scan_edge_style,
    scan_row_to_match,
)
from ui.state import get_cached_prediction_agent, get_cached_verification_agent


def render_scan_mode() -> None:
    render_card(
        "League Scanner",
        """
        <div class="card-metric-row">
          <div class="card-metric">
            <div class="cm-label">How it works</div>
            <div class="cm-sub">Pick a league → hit Scan. The system fetches all upcoming fixtures
            from the database, runs XGBoost + value verification on every match, then ranks
            by value edge. Use the sidebar Manual Data Tools to fetch the latest fixtures first.</div>
          </div>
        </div>
        """,
        icon="🔍",
        gradient="linear-gradient(135deg,#00D2FF 0%,#7B2FFF 100%)",
    )

    scan_col1, scan_col2, scan_col3 = st.columns([2, 1, 1])
    with scan_col1:
        scan_league_label = st.selectbox(
            "Select League to Scan",
            options=list(SCAN_LEAGUES.keys()),
            key="scan_league_select",
        )
    with scan_col2:
        scan_min_edge = st.select_slider(
            "Min Edge Filter",
            options=["All", "5%+", "10%+", "15%+"],
            value="All",
            key="scan_min_edge",
        )
    with scan_col3:
        scan_positive_only = st.checkbox(
            "Positive edge only",
            value=False,
            key="scan_positive_only",
        )

    if st.button("Scan League", key="scan_run_btn", type="primary"):
        allowed, wait_msg = check_rate_limit(
            "scan", st.session_state.get("session_id", "anon")
        )
        if not allowed:
            st.warning(wait_msg)
            st.stop()
        scan_league_db = SCAN_LEAGUES[scan_league_label]
        scan_df = repository.scan_upcoming_matches(
            scan_league_db, scan_match_limit(), DB_PATH
        )

        if scan_df.empty:
            st.warning(
                f"No upcoming {scan_league_label} fixtures found in the database. "
                "Use the **Manual Data Tools** expander in the sidebar to fetch the latest matches first."
            )
            st.session_state.scan_results = None
        else:
            pred_agent = get_cached_prediction_agent()
            verif_agent = get_cached_verification_agent("football")
            scan_results = []
            progress = st.progress(0, text="Starting scan…")
            for idx, (_, row) in enumerate(scan_df.iterrows()):
                match_dict = scan_row_to_match(row)
                prediction = pred_agent.invoke(match_dict)
                verification = verif_agent.invoke({"match": match_dict, "prediction": prediction})
                raw_edge = verification.get("raw_value_edge")
                if not isinstance(raw_edge, (int, float)):
                    raw_edge = 0.0
                scan_results.append({
                    "match": match_dict,
                    "prediction": prediction,
                    "verification": verification,
                    "raw_edge": float(raw_edge),
                })
                progress.progress(
                    (idx + 1) / len(scan_df),
                    text=f"Scanning {idx + 1}/{len(scan_df)}: "
                         f"{row['home_team_name']} vs {row['away_team_name']}",
                )

            scan_results.sort(key=lambda item: item["raw_edge"], reverse=True)
            st.session_state.scan_results = scan_results
            st.session_state.scan_league_label = scan_league_label
            progress.empty()
            st.rerun()

    if st.session_state.get("scan_results"):
        results = st.session_state.scan_results
        cached_league = st.session_state.get("scan_league_label", "")
        filtered = filter_scan_results(results, scan_positive_only, scan_min_edge)
        top = filtered[:7]
        st.markdown(f"### Top Opportunities — {cached_league}")
        st.caption(
            f"Showing {len(top)} of {len(filtered)} matches · sorted by value edge · "
            f"{len(results)} total scanned"
        )

        if not top:
            st.info("No matches meet the current filter criteria.")
        else:
            for rank, result in enumerate(top, 1):
                match = result["match"]
                prediction = result["prediction"]
                verification = result["verification"]
                raw_edge = result["raw_edge"]

                home = match["teams"]["home"]["name"]
                away = match["teams"]["away"]["name"]
                kickoff = str(match["fixture"]["date"])[:16].replace("T", " ")
                winner = prediction.get("predicted_winner_model", "N/A")
                confidence = verification.get("confidence", "--")
                rec_display = format_scan_bet_side(verification.get("recommended_bet_side") or "None")
                if prediction.get("status") == "insufficient_history":
                    winner = "Insufficient history"
                    rec_display = "None"
                    confidence = "Low"
                gradient, edge_tag = scan_edge_style(raw_edge)

                edge_display = f"{raw_edge:.2%}" if raw_edge != 0.0 else "N/A"
                edge_cls = "pos" if raw_edge > 0 else ("neg" if raw_edge < 0 else "mute")
                home_prob = prediction.get("home_win_probability", 0.0)
                draw_prob = prediction.get("draw_probability", 0.0)
                away_prob = prediction.get("away_win_probability", 0.0)

                render_card(
                    f"#{rank} · {home} vs {away}",
                    icon="⚽",
                    gradient=gradient,
                    content_html=f"""
                    <div class="card-metric-row">
                      <div class="card-metric" style="flex:2;min-width:150px;">
                        <div class="cm-label">Kickoff</div>
                        <div class="cm-value" style="font-size:1rem;">{kickoff}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Value Edge</div>
                        <div class="cm-value xl {edge_cls}">{edge_display}</div>
                        <div class="cm-sub">{edge_tag}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Predicted Winner</div>
                        <div class="cm-value" style="font-size:1.1rem;">{winner}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Confidence</div>
                        <div class="cm-value" style="font-size:1.1rem;">{confidence}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Bet Side</div>
                        <div class="cm-value" style="font-size:1.1rem;">{rec_display}</div>
                      </div>
                    </div>
                    <div class="card-metric-row" style="margin-top:2px;">
                      <div class="card-metric">
                        <div class="cm-label">Home {home[:18]}</div>
                        <div style="font-size:.9rem;color:#8B8F97;">{home_prob:.1%}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Draw</div>
                        <div style="font-size:.9rem;color:#8B8F97;">{draw_prob:.1%}</div>
                      </div>
                      <div class="card-metric">
                        <div class="cm-label">Away {away[:18]}</div>
                        <div style="font-size:.9rem;color:#8B8F97;">{away_prob:.1%}</div>
                      </div>
                    </div>
                    """,
                )
