import numpy as np
import pytest

from betting_edge.agents.behavior import BehaviorAgent, odds_spread_from_prices


class RecordingModel:
    def __init__(self, action_index=1):
        self.action_index = action_index
        self.states = []

    def predict_action(self, state_vec):
        self.states.append(np.array(state_vec, copy=True))
        return self.action_index


def test_odds_spread_uses_real_prices():
    assert odds_spread_from_prices(None, 2.0) == 0.0
    assert odds_spread_from_prices(2.0, 2.0) == 0.0
    spread = odds_spread_from_prices(1.50, 3.00)
    assert spread == 0.5


def test_behavior_agent_puts_real_odds_spread_into_state():
    model = RecordingModel(action_index=0)
    agent = BehaviorAgent(model=model)
    result = agent.decide(
        {
            "raw_value_edge": 0.12,
            "confidence": "Medium",
            "model_home_prob": 0.55,
            "model_draw_prob": 0.25,
            "model_away_prob": 0.20,
            "home_odds": 1.50,
            "away_odds": 3.00,
            "user_risk_tolerance": "Low",
            "user_id": "u1",
        }
    )
    assert result.action == "SAFE_PICK"
    assert result.match_context["odds_spread"] == 0.5
    assert result.profile_source == "risk_slider_mapping"
    # odds_spread is index 8 in the 15-dim state (7 profile + pred_win_prob).
    assert float(model.states[0][8]) == pytest.approx(0.5)
    assert float(model.states[0][7]) == pytest.approx(0.55)


def test_behavior_agent_updates_interaction_state_across_calls():
    model = RecordingModel(action_index=2)
    agent = BehaviorAgent(model=model)
    first = agent.decide({"user_id": "u1", "user_risk_tolerance": "High", "raw_value_edge": 0.1})
    second = agent.decide({"user_id": "u1", "user_risk_tolerance": "High", "raw_value_edge": 0.1})
    assert first.interaction_context["decision_count"] == 1.0
    assert second.interaction_context["decision_count"] == 2.0
    assert second.interaction_context["last_action_type"] == 2.0
    # Second forward pass sees the updated last_action_type (index 14).
    assert float(model.states[1][14]) == pytest.approx(2.0)
    assert agent.user_state["u1"]["profile"]["engagement_depth"] > 0.5


def test_behavior_agent_reuses_instance_and_refreshes_risk_slider_mapping():
    model = RecordingModel(action_index=1)
    agent = BehaviorAgent(model=model)
    low = agent.decide({"user_id": "u1", "user_risk_tolerance": "Low"})
    high = agent.decide({"user_id": "u1", "user_risk_tolerance": "High"})
    assert low.user_profile["risk_score"] == 0.2
    assert high.user_profile["risk_score"] == 0.8
    assert float(model.states[1][0]) == pytest.approx(0.8)


def test_missing_dqn_returns_neutral_fallback():
    agent = BehaviorAgent(model_path="/tmp/does-not-exist-dqn.pth")
    payload = agent.invoke({"user_risk_tolerance": "Medium"})
    assert payload["action"] == "neutral_analysis"
    assert payload["risk_factor"] == 0.5
