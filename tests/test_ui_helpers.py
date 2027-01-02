from pathlib import Path

import pandas as pd

from ui.helpers import (
    append_session_log,
    build_odds_dataframe,
    ethics_allows_stake,
    ethics_status_label,
    filter_scan_results,
    format_marked_bet_side,
    format_scan_bet_side,
    is_past_match,
    load_session_entries,
    map_sport_to_odds_api,
    match_option_label,
    probability_class,
    scan_card_view,
    scan_edge_style,
    scan_row_to_match,
    suggested_stake,
    summarize_session_entries,
    team_form_counts,
)


def test_map_sport_to_odds_api_uses_config_keys():
    assert map_sport_to_odds_api("football") == "soccer"
    assert map_sport_to_odds_api("college_football") == "americanfootball_ncaaf"
    assert map_sport_to_odds_api("basketball") == "basketball_ncaab"
    assert map_sport_to_odds_api("unknown") == "soccer"


def test_ethics_status_and_fail_closed_stake():
    assert ethics_status_label("active") == "Active"
    assert ethics_status_label("disabled") == "Disabled"
    assert ethics_allows_stake({"status": "pass"}) is True
    assert ethics_allows_stake({"status": "fail"}) is False
    assert ethics_allows_stake({"status": "unchecked"}) is False
    assert ethics_allows_stake({}) is False
    assert suggested_stake(20, "SAFE_PICK", {"status": "pass"}) == 10.0
    assert suggested_stake(20, "VALUE_BET", {"status": "pass"}) == 7.0
    assert suggested_stake(20, "HIGH_RISK", {"status": "pass"}) == 3.0
    assert suggested_stake(20, "SAFE_PICK", {"status": "unchecked"}) == 0.0
    assert suggested_stake(20, "SAFE_PICK", {"status": "fail"}) == 0.0


def test_scan_filters_and_row_conversion():
    results = [
        {"raw_edge": 0.20},
        {"raw_edge": 0.07},
        {"raw_edge": -0.02},
        {"raw_edge": 0.0},
    ]
    assert [row["raw_edge"] for row in filter_scan_results(results, True, "All")] == [0.20, 0.07]
    assert [row["raw_edge"] for row in filter_scan_results(results, False, "10%+")] == [0.20]
    assert scan_edge_style(0.16)[1].endswith("HIGH EDGE</span>")
    assert scan_edge_style(0.06)[1].endswith("MED EDGE</span>")
    assert scan_edge_style(0.01)[1].endswith("LOW EDGE</span>")

    cold = scan_card_view(
        {
            "status": "insufficient_history",
            "predicted_winner_model": "Liverpool FC",
            "home_win_probability": 0.52,
            "draw_probability": 0.23,
            "away_win_probability": 0.25,
            "message": "Not enough finished matches before kickoff to rate both teams.",
        },
        {"recommended_bet_side": "Liverpool FC_win", "confidence": "Low"},
        0.12,
    )
    assert cold["insufficient_history"] is True
    assert cold["winner"] == "Not enough history"
    assert cold["bet_side"] == "None"
    assert cold["edge_display"] == "N/A"
    assert cold["home_prob"] is None
    assert "No bet is suggested" in cold["message"] or "Not enough" in cold["message"]
    assert "52" not in str(cold["home_prob"])

    live = scan_card_view(
        {
            "status": "ok",
            "predicted_winner_model": "Liverpool FC",
            "home_win_probability": 0.52,
            "draw_probability": 0.23,
            "away_win_probability": 0.25,
        },
        {"recommended_bet_side": "Liverpool FC_win", "confidence": "Medium"},
        0.12,
    )
    assert live["insufficient_history"] is False
    assert live["home_prob"] == 0.52
    assert live["edge_display"] == "12.00%"

    row = pd.Series(
        {
            "match_id": 11,
            "match_date": "2026-08-01T15:00:00Z",
            "status": "SCHEDULED",
            "league_name": "Premier League",
            "season": 2026,
            "home_team_id": 1,
            "home_team_name": "Liverpool FC",
            "away_team_id": 2,
            "away_team_name": "Everton FC",
        }
    )
    match = scan_row_to_match(row)
    assert match["fixture"]["id"] == 11
    assert match["teams"]["home"]["name"] == "Liverpool FC"
    assert match["sport_type"] == "football"


def test_bet_side_and_probability_formatting():
    assert format_scan_bet_side("Draw") == "Draw"
    assert format_scan_bet_side("Liverpool FC_win") == "Liverpool FC"
    assert format_scan_bet_side("None") == "None"
    assert format_marked_bet_side("draw") == "🔄 Draw"
    assert format_marked_bet_side("Arsenal FC_win") == "✓ Arsenal FC"
    assert probability_class(0.55) == "pos"
    assert probability_class(0.35) == "warn"
    assert probability_class(0.10) == "mute"
    assert probability_class(None) == "mute"
    assert is_past_match({"fixture": {"status": "Match Finished"}}) is True
    assert is_past_match({"fixture": {"status": "SCHEDULED"}}) is False
    label = match_option_label(
        {
            "teams": {"home": {"name": "Liverpool FC"}, "away": {"name": "Arsenal FC"}},
            "fixture": {"date": "2026-08-01T15:00:00Z", "id": 9},
        }
    )
    assert label == "Liverpool FC vs Arsenal FC on 2026-08-01 (ID: 9)"


def test_build_odds_dataframe_reads_first_h2h_bookmaker():
    odds_data = [
        {
            "home_team": "Liverpool",
            "away_team": "Arsenal",
            "sport_title": "EPL",
            "commence_time": "2026-08-01T15:00:00Z",
            "bookmakers": [
                {
                    "title": "Test Book",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Liverpool", "price": 1.9},
                                {"name": "Draw", "price": 3.4},
                                {"name": "Arsenal", "price": 4.1},
                            ],
                        }
                    ],
                }
            ],
        }
    ]
    frame = build_odds_dataframe(odds_data)
    assert list(frame["Home Team"]) == ["Liverpool"]
    assert frame.iloc[0]["Home Odds"] == 1.9
    assert frame.iloc[0]["Draw Odds"] == 3.4
    assert frame.iloc[0]["Bookmaker"] == "Test Book"
    assert build_odds_dataframe([]).empty


def test_session_log_helpers_and_team_form(tmp_path: Path):
    log_dir = tmp_path / "session_logs"
    append_session_log(
        "abc",
        {"risk_tolerance": "Medium"},
        {
            "behavior_bucket": "SAFE_PICK",
            "verification": {"raw_value_edge": 0.12},
            "ethics": {"status": "pass"},
            "match": {
                "league": {"name": "Premier League"},
                "teams": {"home": {"name": "Liverpool FC"}, "away": {"name": "Everton FC"}},
            },
            "action": {"bucket_label": "Safe Pick (low risk)"},
        },
        log_dir=log_dir,
    )
    entries = load_session_entries(log_dir)
    assert len(entries) == 1
    summary = summarize_session_entries(entries)
    assert summary["total"] == 1
    assert summary["avg_edge"] == 0.12
    assert summary["pass_rate"] == 1.0
    assert summary["top_team"] in {"Liverpool FC", "Everton FC"}
    assert summary["top_bucket_short"] == "SAFE_PICK"

    form = team_form_counts(
        [
            {"home_team_id": 1, "away_team_id": 2, "home_score": 2, "away_score": 1},
            {"home_team_id": 2, "away_team_id": 1, "home_score": 0, "away_score": 0},
            {"home_team_id": 1, "away_team_id": 3, "home_score": 0, "away_score": 1},
        ],
        team_id=1,
    )
    assert form == {"wins": 1, "draws": 1, "losses": 1, "win_rate": 1 / 3, "played": 3}
