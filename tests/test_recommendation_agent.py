from betting_edge.agents.recommendation import RecommendationAgent
from betting_edge.agents.schemas import RecommendationResult


def _inputs(sport_type="football"):
    return {
        "match": {
            "sport_type": sport_type,
            "fixture": {"date": "2026-11-01", "status": "scheduled"},
            "teams": {"home": {"name": "Alabama"}, "away": {"name": "Georgia"}},
            "goals": {"home": None, "away": None},
        },
        "prediction_output": {
            "predicted_winner_model": "Alabama",
            "home_win_probability": 0.40,
            "draw_probability": 0.45,
            "away_win_probability": 0.15,
        },
        "verification_output": {
            "raw_value_edge": 0.02,
            "value_edge": "Low",
            "confidence": "Low",
            "recommended_bet_side": "Alabama_win",
        },
        "behavior_output": {"action": "SAFE_PICK", "risk_factor": 0.2},
    }


def test_recommendation_agent_calls_injected_claude_and_omits_secrets():
    captured = {}

    def fake_complete(system, user, max_tokens=1024, effort="low"):
        captured["system"] = system
        captured["user"] = user
        return "Alabama look stronger. Only bet what you can afford to lose."

    agent = RecommendationAgent(complete_fn=fake_complete)
    result = agent.recommend(**{
        "match": _inputs()["match"],
        "prediction_output": _inputs()["prediction_output"],
        "verification_output": _inputs()["verification_output"],
        "behavior_output": _inputs()["behavior_output"],
    })
    assert isinstance(result, RecommendationResult)
    assert "Alabama" in result.recommendation_text
    assert "sk-ant-" not in captured["user"]
    assert "ANTHROPIC_API_KEY" not in captured["user"]
    assert "api_key" not in captured["user"].lower()


def test_recommendation_ignores_draw_for_college_football():
    agent = RecommendationAgent(
        complete_fn=lambda **kwargs: "Analysis only. Only bet what you can afford to lose."
    )
    payload = _inputs("college_football")
    result = agent.invoke(payload)
    assert result["safest_bet_side"] == "Alabama_win"
    assert result["recommended_bet_side"] == "Alabama_win"


def test_recommendation_does_not_bet_on_insufficient_history():
    agent = RecommendationAgent(
        complete_fn=lambda **kwargs: "Analysis only. Only bet what you can afford to lose."
    )
    payload = _inputs("basketball")
    payload["prediction_output"]["status"] = "insufficient_history"
    payload["prediction_output"]["home_win_probability"] = 0.90
    payload["prediction_output"]["away_win_probability"] = 0.10
    payload["prediction_output"]["draw_probability"] = 0.0
    result = agent.invoke(payload)
    assert result["recommended_bet_side"] == "None"
    assert result["safest_bet_side"] == "EXPLANATION_ONLY"
    assert result["recommendation_strategy"] == "EXPLANATION_ONLY"
    assert result["safest_probability"] == 0.0
