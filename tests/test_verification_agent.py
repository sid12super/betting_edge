from betting_edge.agents.schemas import VerificationResult
from betting_edge.agents.verification import VerificationAgent, calculate_value_edges


MATCH = {
    "sport_type": "football",
    "fixture": {"id": 101, "status": "SCHEDULED"},
    "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
}

PREDICTION = {
    "home_win_probability": 0.55,
    "draw_probability": 0.20,
    "away_win_probability": 0.25,
}


def test_verification_agent_uses_injected_odds_and_returns_typed_result():
    agent = VerificationAgent(
        odds_fetcher=lambda match_id: {
            "home_team_odds": 2.10,
            "away_team_odds": 3.40,
            "draw_odds": 3.20,
        }
    )
    result = agent.verify(MATCH, PREDICTION)
    assert isinstance(result, VerificationResult)
    assert result.message == "Verification complete."
    assert result.market_odds is not None
    assert result.market_odds.home_team_odds == 2.10
    assert "Arsenal_win" in result.all_value_edges


def test_verification_blocks_value_bets_when_prediction_lacks_history():
    agent = VerificationAgent(
        odds_fetcher=lambda match_id: {
            "home_team_odds": 2.10,
            "away_team_odds": 3.40,
            "draw_odds": 3.20,
        }
    )
    result = agent.verify(MATCH, {**PREDICTION, "status": "insufficient_history"})
    assert result.confidence == "Low"
    assert result.recommended_bet_side == "None"
    assert result.raw_value_edge == 0.0


def test_verification_agent_reports_missing_odds():
    agent = VerificationAgent(odds_fetcher=lambda match_id: None)
    result = agent.verify(MATCH, PREDICTION)
    assert result.raw_value_edge == "--"
    assert result.recommended_bet_side == "None"


def test_verification_invoke_keeps_scan_dict_contract():
    agent = VerificationAgent(
        odds_fetcher=lambda match_id: {
            "home_team_odds": 1.80,
            "away_team_odds": 2.10,
            "draw_odds": None,
        }
    )
    payload = agent.invoke({"match": {**MATCH, "sport_type": "basketball"}, "prediction": PREDICTION})
    assert "raw_value_edge" in payload
    assert payload["market_odds"]["home_team_odds"] == 1.80


def test_calculate_value_edges_still_exported():
    result = calculate_value_edges(
        PREDICTION,
        {"home_team_odds": 2.40, "away_team_odds": 3.10, "draw_odds": 3.20},
        MATCH,
    )
    assert "Draw" in result["all_value_edges"]
    # De-vigged market probability is below the raw implied 1/odds.
    raw_home = 1 / 2.40
    assert PREDICTION["home_win_probability"] - result["all_value_edges"]["Arsenal_win"] < raw_home
