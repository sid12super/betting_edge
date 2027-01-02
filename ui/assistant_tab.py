"""AI Assistant tab: query mode, deep analysis, and scan mode."""

from __future__ import annotations

import streamlit as st

from betting_edge.config import secret_is_set
from security import check_rate_limit, max_query_chars, sanitize_user_query
from ui.components import render_card
from ui.helpers import (
    append_session_log,
    ethics_allows_stake,
    format_marked_bet_side,
    is_past_match,
    match_option_label,
    probability_class,
    suggested_stake,
)
from ui.scan import render_scan_mode
from ui.state import get_cached_pipeline


def render_assistant_tab() -> None:
    st.header("🤖 AI Sports Assistant")
    st.markdown(
        "Use natural language to query the multi agent flow. "
        "The system will parse your request, fetch data, run prediction, verification, behavior selection, recommendation, and ethics checks."
    )

    if st.session_state.sport_type == "football":
        assistant_mode = st.radio(
            "Mode",
            ["Query Mode", "Scan Mode"],
            horizontal=True,
            key="assistant_mode",
        )
    else:
        assistant_mode = "Query Mode"

    if assistant_mode == "Scan Mode":
        render_scan_mode()
        return

    _render_query_mode()


def _render_query_mode() -> None:
    render_card(
        "Your Betting Profile",
        """
        <div class="card-metric-row">
          <div class="card-metric" style="flex:0 0 auto;">
            <div class="cm-label">Risk Mode</div>
            <div class="cm-value" id="risk-badge" style="font-size:1.1rem;">▼ set below</div>
          </div>
          <div class="card-metric">
            <div class="cm-label">Low Risk</div>
            <div class="cm-sub">Prefer safer, higher-probability picks</div>
          </div>
          <div class="card-metric">
            <div class="cm-label">Medium Risk</div>
            <div class="cm-sub">Balance between safety and value edge</div>
          </div>
          <div class="card-metric">
            <div class="cm-label">High Risk</div>
            <div class="cm-sub">Aggressive bets with higher return potential</div>
          </div>
    </div>
    <div style="margin-top:10px;padding:10px 0 0;border-top:1px solid rgba(255,255,255,.07);">
      <span class="ctag ctag-info" style="margin-right:8px;">💡 Try</span>
      <span style="color:#8B8F97;font-size:.82rem;">
        "Fetch Premier League matches for Liverpool" &nbsp;·&nbsp;
        "Get 2024 college basketball games for Duke"
      </span>
    </div>
    """,
        icon="👤",
    )

    col_profile_1, _col_profile_2 = st.columns([1, 2])
    with col_profile_1:
        risk_tolerance = st.select_slider(
            "Risk tolerance",
            options=["Low", "Medium", "High"],
            value=st.session_state.get("user_risk_tolerance", "Medium"),
        )
        st.session_state.user_risk_tolerance = risk_tolerance

    user_query_tab1 = st.text_input(
        "Ask the Assistant:",
        placeholder="Type your request here...",
        key="user_query_tab1",
        max_chars=max_query_chars(),
    )

    if "pipeline_results" not in st.session_state:
        st.session_state.pipeline_results = None
    if "deep_analysis_results" not in st.session_state:
        st.session_state.deep_analysis_results = None

    selected_match_for_analysis = None

    if st.button("🚀 Run Initial Query") and user_query_tab1:
        cleaned_query = sanitize_user_query(user_query_tab1)
        if not cleaned_query:
            st.error("Please enter a query.")
        elif not secret_is_set("ANTHROPIC_API_KEY"):
            st.error("ANTHROPIC_API_KEY is missing. Set it in Streamlit secrets or your .env file to run queries.")
        else:
            allowed, wait_msg = check_rate_limit(
                "llm", st.session_state.get("session_id", "anon")
            )
            if not allowed:
                st.warning(wait_msg)
            else:
                try:
                    pipeline = get_cached_pipeline()
                    with st.spinner("Running initial query and data agent..."):
                        result = pipeline.run(cleaned_query)
                        st.session_state.pipeline_results = result
                        st.session_state.deep_analysis_results = None
                    st.rerun()
                except Exception:
                    st.error("Could not run the query. Check your API keys and try again.")

    if st.session_state.pipeline_results:
        initial_query_result = st.session_state.pipeline_results

        if initial_query_result.get("status") == "ok":
            st.success(initial_query_result.get("message", "Initial query successful."))

            filtered_matches = initial_query_result.get("filtered_matches", [])
            if filtered_matches:
                st.subheader("Select a Match for Deep Analysis:")
                match_options = {
                    match_option_label(match): match
                    for match in filtered_matches
                }
                selected_match_key = st.selectbox(
                    "Choose a match:",
                    options=list(match_options.keys()),
                    key="match_selector",
                )

                if selected_match_key:
                    selected_match_for_analysis = match_options[selected_match_key]

                    if st.button("▶️ Run Deep Analysis for Selected Match", key="run_deep_analysis_button"):
                        if not secret_is_set("ANTHROPIC_API_KEY"):
                            st.error("ANTHROPIC_API_KEY is missing. Set it in Streamlit secrets or your .env file to run deep analysis.")
                        else:
                            allowed, wait_msg = check_rate_limit(
                                "llm", st.session_state.get("session_id", "anon")
                            )
                            if not allowed:
                                st.warning(wait_msg)
                                st.stop()
                            user_context = {
                                "risk_tolerance": st.session_state.get("user_risk_tolerance", "Medium"),
                                "user_id": "default_user",
                            }

                            try:
                                pipeline = get_cached_pipeline()
                                with st.spinner("Running prediction, verification, behavior, recommendation, and ethics agents..."):
                                    deep_analysis_results = pipeline.run_deep_analysis(
                                        selected_match_for_analysis,
                                        user_context=user_context,
                                    )
                                    st.session_state.deep_analysis_results = deep_analysis_results

                                    try:
                                        session_id = st.session_state.get("session_id", "unknown_session")
                                        append_session_log(
                                            session_id,
                                            user_context,
                                            deep_analysis_results,
                                        )
                                    except Exception as exc:
                                        st.warning(f"Warning: Failed to write session log: {exc}")

                                st.rerun()
                            except Exception:
                                st.error("Deep analysis failed. Check your API keys and try again.")

            else:
                st.warning(initial_query_result.get("message", "Agent understood the query, but found no matches."))

        elif initial_query_result.get("status") == "query_error":
            st.error(initial_query_result.get("message", "Query agent could not parse that request."))
        elif initial_query_result.get("status") == "no_matches":
            st.warning(initial_query_result.get("message", "No matches found from data agent for that sport/season."))
        else:
            st.error(initial_query_result.get("message", "An unexpected error occurred during the initial query phase."))

    if "deep_analysis_results" in st.session_state and st.session_state.deep_analysis_results:
        deep_analysis_result = st.session_state.deep_analysis_results

        if deep_analysis_result.get("status") == "ok":
            _render_deep_analysis(deep_analysis_result, selected_match_for_analysis)
        else:
            st.error(deep_analysis_result.get("message", "Deep analysis failed for an unknown reason."))

    if (
        st.session_state.pipeline_results
        and st.session_state.pipeline_results.get("status") != "ok"
        and not st.session_state.deep_analysis_results
    ):
        if st.session_state.pipeline_results.get("status") == "query_error":
            st.error(st.session_state.pipeline_results.get("message", "Query agent could not parse that request."))
        elif st.session_state.pipeline_results.get("status") == "no_matches":
            st.warning(st.session_state.pipeline_results.get("message", "Agent understood the query, but found no matches involving that team or criteria."))
        else:
            st.error(st.session_state.pipeline_results.get("message", "An unexpected error occurred during the initial query phase."))


def _render_deep_analysis(deep_analysis_result, selected_match_for_analysis) -> None:
    st.success("Deep Analysis Complete!")

    selected_match = deep_analysis_result.get("match") or selected_match_for_analysis or {}
    if is_past_match(selected_match):
        st.markdown(
            '<div class="info-strip">ℹ️ This is a <strong>past match</strong>. '
            "The assistant will provide retrospective analysis only — no betting advice.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        pred = deep_analysis_result.get("prediction", {})
        h_prob = pred.get("home_win_probability", 0.0)
        d_prob = pred.get("draw_probability", 0.0)
        a_prob = pred.get("away_win_probability", 0.0)
        winner = pred.get("predicted_winner_model", "N/A")
        if pred.get("status") == "insufficient_history":
            st.warning(
                pred.get("message")
                or "Not enough finished matches before kickoff to rate both teams. No bet is suggested."
            )
        render_card(
            "Prediction Model Output",
            icon="📊",
            content_html=f"""
            <div class="card-metric-row">
              <div class="card-metric">
                <div class="cm-label">Predicted Winner</div>
                <div class="cm-value" style="font-size:1.2rem;">{winner}</div>
                <div class="cm-sub">Model top pick</div>
              </div>
            </div>
            <div class="card-metric-row">
              <div class="card-metric">
                <div class="cm-label">Home Win</div>
                <div class="cm-value xl {probability_class(h_prob)}">{h_prob:.1%}</div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Draw</div>
                <div class="cm-value xl {probability_class(d_prob)}">{d_prob:.1%}</div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Away Win</div>
                <div class="cm-value xl {probability_class(a_prob)}">{a_prob:.1%}</div>
              </div>
            </div>
            """,
        )

    with col2:
        verify = deep_analysis_result.get("verification", {})
        raw_value_edge = verify.get("raw_value_edge")
        raw_value_edge_display = (
            f"{raw_value_edge:.2%}"
            if isinstance(raw_value_edge, (int, float))
            else "N/A"
        )
        edge_cls = (
            "pos" if isinstance(raw_value_edge, float) and raw_value_edge > 0
            else ("neg" if isinstance(raw_value_edge, float) and raw_value_edge < 0
                  else "mute")
        )
        recommendation = deep_analysis_result.get("recommendation", {})
        risk_aware_bet_side = recommendation.get("recommended_bet_side", "None")
        recommendation_strategy = recommendation.get("recommendation_strategy", "SAFE")
        bet_side_display = format_marked_bet_side(risk_aware_bet_side)

        if recommendation_strategy == "BLOCKED":
            strategy_emoji = "⛔"
            bet_side_display = "NONE"
            strat_tag_cls = "ctag-blocked"
        elif recommendation_strategy == "VALUE":
            strategy_emoji = "💰"
            strat_tag_cls = "ctag-value"
        else:
            strategy_emoji = "🛡️"
            strat_tag_cls = "ctag-safe"

        conf = verify.get("confidence", "Low")
        conf_cls = "ctag-pass" if conf == "High" else ("ctag-value" if conf == "Medium" else "ctag-neutral")
        edge_rating = verify.get("value_edge_rating", "N/A")
        rating_cls = "ctag-pass" if edge_rating == "High" else ("ctag-value" if edge_rating == "Medium" else "ctag-neutral")

        render_card(
            "Value Verification",
            icon="🔍",
            content_html=f"""
            <div class="card-metric-row">
              <div class="card-metric">
                <div class="cm-label">Raw Value Edge</div>
                <div class="cm-value xl {edge_cls}">{raw_value_edge_display}</div>
                <div class="cm-sub"><span class="ctag {rating_cls}">Rating: {edge_rating}</span></div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Confidence</div>
                <div class="cm-value" style="font-size:1.2rem;">{conf}</div>
                <div class="cm-sub"><span class="ctag {conf_cls}">{conf}</span></div>
              </div>
            </div>
            <div style="margin-top:10px;padding-top:10px;border-top:1px solid rgba(255,255,255,.07);">
              <div class="cm-label">Risk-Aware Recommendation</div>
              <div style="margin-top:6px;display:flex;align-items:center;gap:8px;">
                <span style="font-size:1.3rem;font-weight:700;color:#fff;">{strategy_emoji} {bet_side_display}</span>
                <span class="ctag {strat_tag_cls}">{recommendation_strategy}</span>
              </div>
            </div>
            """,
        )

    st.divider()
    beh_col, eth_col = st.columns([2, 1])

    with beh_col:
        action_output = deep_analysis_result.get("action", {})

        if isinstance(action_output, str):
            action_tag = action_output
            bucket_name = action_output
            bucket_description = ""
            risk_factor_display = "N/A"
            risk_factor = None
            user_profile_display = None
        else:
            action_tag = action_output.get("action", "SAFE_PICK")
            bucket_name = action_output.get("bucket_label") or action_tag
            bucket_description = action_output.get("bucket_description", "")
            risk_factor = action_output.get("risk_factor", None)
            risk_factor_display = (
                f"{risk_factor:.2f}"
                if isinstance(risk_factor, (int, float))
                else "N/A"
            )
            user_profile_display = action_output.get("user_profile")

        bet_budget = st.session_state.get("bet_budget", 0)
        ethics_output_for_stake = deep_analysis_result.get("ethics", {})
        ethics_ok = ethics_allows_stake(ethics_output_for_stake)
        prediction_status = (deep_analysis_result.get("prediction") or {}).get("status")
        if prediction_status == "insufficient_history":
            stake_amount = 0.0
        else:
            stake_amount = suggested_stake(bet_budget, action_tag, ethics_output_for_stake)

        recommendation = deep_analysis_result.get("recommendation", {})
        recommended_side = recommendation.get("recommended_bet_side", "None")
        recommendation_strategy = recommendation.get("recommendation_strategy", "SAFE")
        safest_bet = recommendation.get("safest_bet_side", "N/A")
        safest_prob = recommendation.get("safest_probability", 0.0)
        bet_display = format_marked_bet_side(recommended_side)

        strategy_emoji = "🛡️" if recommendation_strategy == "SAFE" else "💰"
        strategy_label = "Safer bet" if recommendation_strategy == "SAFE" else "Value bet"

        bkt_tag_cls = {
            "SAFE_PICK": "ctag-safe",
            "VALUE_BET": "ctag-value",
            "HIGH_RISK": "ctag-high",
            "EXPLANATION_ONLY": "ctag-neutral",
        }.get(action_tag, "ctag-neutral")

        rf_cls = "mute"
        if isinstance(risk_factor, float):
            rf_cls = "pos" if risk_factor < 0.4 else ("warn" if risk_factor < 0.7 else "neg")

        if prediction_status == "insufficient_history":
            stake_html = (
                '<div class="info-strip" style="margin-top:8px;">No stake — there is not enough '
                "match history to rate both teams.</div>"
            )
        elif not ethics_ok:
            stake_html = (
                '<div class="info-strip" style="margin-top:8px;">No stake — the ethics check '
                "blocked this recommendation or could not run.</div>"
            )
        elif bet_budget > 0 and stake_amount > 0:
            stake_html = (
                f'<div style="margin-top:8px;">'
                f'<span class="cm-label">Suggested Stake</span><br>'
                f'<span style="font-size:1.4rem;font-weight:700;color:#fff;">${stake_amount:.2f}</span>'
                f' <span style="color:#8B8F97;font-size:.82rem;">on <strong style="color:#E8EAED;">{bet_display}</strong>'
                f" {strategy_emoji} {strategy_label}</span>"
                + (
                    f'<div class="cm-sub" style="margin-top:4px;">📊 Safest: {safest_bet} ({safest_prob:.1%})</div>'
                    if safest_bet != "N/A"
                    else ""
                )
                + f'<div class="cm-sub">from ${bet_budget:.2f} per-pick budget</div></div>'
            )
        elif bet_budget > 0:
            stake_html = (
                '<div class="info-strip" style="margin-top:8px;">No stake — this bucket recommends '
                "<strong>explanation only</strong>.</div>"
            )
        else:
            stake_html = (
                '<div class="info-strip" style="margin-top:8px;">Set a budget in the sidebar to see stake suggestions.</div>'
            )

        render_card(
            "Behavior Action",
            icon="🧠",
            content_html=f"""
            <div class="card-metric-row">
              <div class="card-metric">
                <div class="cm-label">Behavior Bucket</div>
                <div class="cm-value" style="font-size:1.2rem;">{bucket_name}</div>
                <div class="cm-sub"><span class="ctag {bkt_tag_cls}">{action_tag}</span></div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Risk Factor</div>
                <div class="cm-value xl {rf_cls}">{risk_factor_display}</div>
              </div>
            </div>
            {('<div class="cm-sub" style="margin-bottom:8px;color:#8B8F97;">' + bucket_description + '</div>') if bucket_description else ''}
            {stake_html}
            """,
        )

        if user_profile_display:
            with st.expander("View Behavior User Profile (DQN Inputs)"):
                st.json(user_profile_display)

    with eth_col:
        ethics_output = deep_analysis_result.get("ethics", {})
        ethics_status = ethics_output.get("status", "pending")
        viol_prob = ethics_output.get("violation_prob")
        safe_prob = ethics_output.get("safe_prob")
        backend = ethics_output.get("backend", "unknown")

        eth_tag = (
            "ctag-pass" if ethics_status == "pass"
            else ("ctag-fail" if ethics_status in {"fail", "unchecked"} else "ctag-neutral")
        )
        eth_icon = "✅" if ethics_status == "pass" else ("⛔" if ethics_status in {"fail", "unchecked"} else "⏳")

        scores_html = ""
        if isinstance(viol_prob, (int, float)) and isinstance(safe_prob, (int, float)):
            scores_html = f"""
            <div class="card-metric-row" style="margin-top:10px;">
              <div class="card-metric">
                <div class="cm-label">Violation Prob</div>
                <div class="cm-value {'neg' if viol_prob > 0.4 else 'pos'}" style="font-size:1.3rem;">{viol_prob:.1%}</div>
              </div>
              <div class="card-metric">
                <div class="cm-label">Safe Prob</div>
                <div class="cm-value {'pos' if safe_prob > 0.6 else 'warn'}" style="font-size:1.3rem;">{safe_prob:.1%}</div>
              </div>
            </div>
            """
        ethics_message = ethics_output.get("message") or ""
        ethics_message_html = (
            f'<div class="cm-sub" style="margin-top:8px;">{ethics_message}</div>'
            if ethics_message
            else ""
        )

        render_card(
            "Ethics & Safety",
            icon="⚖️",
            gradient="linear-gradient(135deg,#00D2FF 0%,#0066CC 100%)",
            content_html=f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
              <span style="font-size:1.6rem;">{eth_icon}</span>
              <div>
                <div class="cm-label">Status</div>
                <span class="ctag {eth_tag}" style="font-size:.85rem;">{ethics_status.upper()}</span>
              </div>
            </div>
            {scores_html}
            <div class="cm-sub">Backend: <code style="color:#8B8F97;">{backend}</code></div>
            {ethics_message_html}
            """,
        )

    st.divider()
    recommendation_output = deep_analysis_result.get("recommendation", {})
    rec_text = recommendation_output.get("recommendation_text", "No recommendation text available.")
    render_card(
        "Final Recommendation — LLM Synthesis",
        icon="📝",
        gradient="linear-gradient(135deg,#7B2FFF 0%,#FF0080 100%)",
        content_html=f'<div class="rec-text">{rec_text}</div>',
    )

    with st.expander("Debugging & Raw Agent Output"):
        st.subheader("Full Prediction Output")
        st.json(deep_analysis_result.get("prediction", {}))

        st.subheader("Full Verification Output")
        st.json(deep_analysis_result.get("verification", {}))

        st.subheader("Full Behavior Output")
        st.json(deep_analysis_result.get("action", {}))

        st.subheader("Behavior User Profile (top-level)")
        st.json(
            deep_analysis_result.get(
                "behavior_user_profile",
                deep_analysis_result.get("action", {}).get("user_profile", {}),
            )
        )

        st.subheader("Raw selected_match passed to agents")
        st.json(deep_analysis_result.get("match", {}))

        st.subheader("Full Recommendation Output")
        st.json(deep_analysis_result.get("recommendation", {}))

        st.subheader("Full Ethics Output")
        st.json(deep_analysis_result.get("ethics", {}))

        st.subheader("Raw Value Edges (All Outcomes)")
        st.json(deep_analysis_result.get("verification", {}).get("all_value_edges", {}))
