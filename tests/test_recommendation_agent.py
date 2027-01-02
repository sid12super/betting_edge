from betting_edge.agents.recommendation import (
    RecommendationAgent,
    build_recommendation_prompt,
    finalize_recommendation_text,
    stake_rule_for_confidence,
    strategy_for_profile,
)
from betting_edge.agents.schemas import RecommendationResult
from betting_edge.config import format_value_edge_percent, value_edge_size_label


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


def test_recommendation_prompt_uses_percent_edge_and_config_size_label():
    captured = {}

    def fake_complete(system, user, max_tokens=1024, effort="low"):
        captured["user"] = user
        return (
            "Sunderland vs Liverpool: model Liverpool 52.1%. "
            "Value edge 5.73% (medium edge). Confidence is Low, so treat this as a lean "
            "with a minimum stake only. SAFE strategy. Only bet what you can afford to lose."
        )

    payload = {
        "match": {
            "sport_type": "football",
            "fixture": {"date": "2026-11-01", "status": "scheduled"},
            "teams": {"home": {"name": "Sunderland"}, "away": {"name": "Liverpool"}},
            "goals": {"home": None, "away": None},
        },
        "prediction_output": {
            "predicted_winner_model": "Liverpool",
            "home_win_probability": 0.252,
            "draw_probability": 0.227,
            "away_win_probability": 0.521,
        },
        "verification_output": {
            "raw_value_edge": 0.0573,
            "value_edge": "Low",
            "confidence": "Low",
            "recommended_bet_side": "Liverpool_win",
        },
        "behavior_output": {
            "action": "SAFE_PICK",
            "risk_factor": 0.2,
            "user_profile": {"risk_score": 0.8},
        },
    }
    result = RecommendationAgent(complete_fn=fake_complete).invoke(payload)
    prompt = captured["user"]
    assert "0.0573" not in prompt
    assert format_value_edge_percent(0.0573) in prompt
    assert f"{value_edge_size_label(0.0573)} edge" in prompt
    assert "High risk" in prompt
    assert "VALUE strategy" in prompt
    assert "lean" in prompt.lower()
    assert "minimum stake" in prompt.lower()
    assert "5.73%" in result["recommendation_text"]
    assert result["recommendation_strategy"] == "VALUE"


def test_low_confidence_small_edge_is_no_stake():
    rule = stake_rule_for_confidence("Low", 0.02, "Alabama_win", "SAFE")
    assert rule["code"] == "no-stake"
    text = finalize_recommendation_text(
        "Alabama look stronger. Only bet what you can afford to lose.",
        {
            "value_edge_percent": "2.00%",
            "value_edge_size": "small",
            "recommendation_strategy": "SAFE",
            "stake_rule": rule,
            "profile_disagreement_note": "",
        },
    )
    assert "2.00%" in text
    assert "small edge" in text
    assert "no-stake" in text or "no stake" in text.lower()


def test_profile_overrides_disagreeing_behavior_bucket():
    assert strategy_for_profile("Low", "VALUE_BET", 0.5) == "SAFE"
    assert strategy_for_profile("High", "SAFE_PICK", 0.2) == "VALUE"

    captured = {}

    def fake_complete(system, user, max_tokens=1024, effort="low"):
        captured["user"] = user
        return (
            "Your profile's value-bet leaning would favor a different market, "
            "but this recommendation follows the SAFE strategy."
        )

    payload = _inputs()
    payload["behavior_output"] = {"action": "SAFE_PICK", "risk_factor": 0.2}
    result = RecommendationAgent(complete_fn=fake_complete).recommend(
        match=payload["match"],
        prediction_output=payload["prediction_output"],
        verification_output=payload["verification_output"],
        behavior_output=payload["behavior_output"],
        user_risk_tolerance="High",
    )
    assert result.recommendation_strategy == "VALUE"
    assert "High risk" in captured["user"]
    assert "VALUE" in captured["user"]
    assert "behavior model suggested a SAFE approach" in result.recommendation_text
    prompt = build_recommendation_prompt(
        {
            "home_team_name": "Alabama",
            "away_team_name": "Georgia",
            "match_date": "2026-11-01",
            "sport_type": "football",
            "match_status": "scheduled",
            "score_line_if_available": "Match not yet started.",
            "is_historical": False,
            "predicted_winner_model": "Alabama",
            "home_win_probability": 0.40,
            "draw_probability": 0.45,
            "away_win_probability": 0.15,
            "raw_value_edge": 0.02,
            "recommended_bet_side": "Alabama_win",
            "safest_bet_side": "Draw",
            "safest_probability": 0.45,
            "recommendation_strategy": "SAFE",
            "confidence_level": "Low",
            "behavior_action": "SAFE_PICK",
            "behavior_risk_factor": 0.2,
        }
    )
    assert "2.00%" in prompt
    assert "small edge" in prompt
