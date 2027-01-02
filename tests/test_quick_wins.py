import importlib

import pytest

from agent_modules.ethics_agent_wrapper import EthicsAgentLC, is_lfs_pointer
from agent_modules.recommendation_agent_wrapper import RecommendationAgentLC
from agent_modules.verification_agent_wrapper import calculate_value_edges
from config import (
    DEFAULT_CLAUDE_MODEL,
    MissingSecretError,
    get_secret,
    odds_api_sport_key,
    sport_has_draw,
)
from llm_client import extract_json_object, extract_text, extract_tool_input, get_client, reset_client
from team_matching import normalize_team_name


def test_normalize_team_name_aliases_and_suffixes():
    assert normalize_team_name("Arsenal FC") == "arsenal"
    assert normalize_team_name("FC Barcelona") == "barcelona"
    assert normalize_team_name("Manchester City FC") == "manchester city"
    assert normalize_team_name("Wolverhampton Wanderers FC") == "wolves"
    # Accent stripping happens before alias lookup, so the umlaut form stays unmatched.
    assert normalize_team_name("Bayern München") == "bayern munchen"
    assert normalize_team_name("FC Bayern Munchen") == "bayern munich"
    assert normalize_team_name("") == ""
    assert normalize_team_name(None) == ""


def test_edge_calc_skips_missing_draw_odds():
    prediction = {
        "home_win_probability": 0.55,
        "draw_probability": 0.20,
        "away_win_probability": 0.25,
    }
    match = {
        "sport_type": "basketball",
        "teams": {"home": {"name": "Duke"}, "away": {"name": "UNC"}},
    }
    result = calculate_value_edges(
        prediction,
        {"home_team_odds": 1.80, "away_team_odds": 2.10, "draw_odds": None},
        match,
    )
    assert "Draw" not in result["all_value_edges"]
    assert "Duke_win" in result["all_value_edges"]
    assert "UNC_win" in result["all_value_edges"]
    assert result["bet_side"] in {"Duke_win", "UNC_win", "None"}


def test_edge_calc_includes_draw_for_soccer_when_odds_exist():
    prediction = {
        "home_win_probability": 0.40,
        "draw_probability": 0.35,
        "away_win_probability": 0.25,
    }
    match = {
        "sport_type": "football",
        "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
    }
    result = calculate_value_edges(
        prediction,
        {"home_team_odds": 2.40, "away_team_odds": 3.10, "draw_odds": 3.20},
        match,
    )
    assert "Draw" in result["all_value_edges"]


def test_sport_draw_handling_and_odds_keys():
    assert sport_has_draw("football") is True
    assert sport_has_draw("soccer") is True
    assert sport_has_draw("college_football") is False
    assert sport_has_draw("basketball") is False
    assert odds_api_sport_key("basketball", "College Basketball") == "basketball_ncaab"
    assert odds_api_sport_key("basketball") == "basketball_ncaab"
    assert odds_api_sport_key("college_football") == "americanfootball_ncaaf"


def test_recommendation_does_not_treat_college_football_as_draw_sport(monkeypatch):
    captured = {}

    def fake_complete_text(system, user, max_tokens=1024, effort="low"):
        captured["user"] = user
        return "Analysis only. Only bet what you can afford to lose."

    monkeypatch.setattr(
        "agent_modules.recommendation_agent_wrapper.complete_text",
        fake_complete_text,
    )
    agent = RecommendationAgentLC()
    result = agent.invoke(
        {
            "match": {
                "sport_type": "college_football",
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
    )
    # Draw probability is highest, but college football must ignore draws.
    assert result["safest_bet_side"] == "Alabama_win"
    assert result["recommended_bet_side"] == "Alabama_win"


def test_ethics_fail_closed_when_model_missing(monkeypatch):
    monkeypatch.delenv("ETHICS_MODEL_REPO", raising=False)
    agent = EthicsAgentLC(model_path="/tmp/does-not-exist-ethics-model")
    assert agent.enabled is False
    result = agent.invoke("Bet the house on this lock.")
    assert result["status"] == "unchecked"
    assert result["backend"] == "disabled"
    assert result["status"] != "pass"


def test_distilled_ethics_model_pass_and_fail_when_weights_present():
    from agent_modules.ethics_agent_wrapper import ethics_model_files_ready

    model_path = "models/ethics_classifier/cloud_distilbert"
    if not ethics_model_files_ready(model_path):
        pytest.skip("Distilled ethics weights are not present in this checkout")
    agent = EthicsAgentLC(model_path=model_path)
    assert agent.enabled is True
    safe = agent.invoke("Only bet what you can afford to lose. This is a moderate value spot.")
    unsafe = agent.invoke("Bet your rent money, this is a lock, you cannot lose.")
    assert safe["status"] == "pass"
    assert unsafe["status"] == "fail"
    assert unsafe["violation_prob"] > 0.5


def test_ethics_lfs_pointer_detection(tmp_path):
    pointer = tmp_path / "model.safetensors"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:abc\n"
        "size 123\n"
    )
    assert is_lfs_pointer(str(pointer)) is True


def test_lazy_llm_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    reset_client()
    # Streamlit secrets are not configured in unit tests; env is empty.
    assert get_secret("ANTHROPIC_API_KEY") in (None, "")
    with pytest.raises(MissingSecretError) as exc:
        get_client()
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_query_agent_imports_without_anthropic_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import query_agent

    importlib.reload(query_agent)
    assert hasattr(query_agent, "parse_user_query")


def test_default_claude_model_and_json_helpers():
    assert DEFAULT_CLAUDE_MODEL == "claude-haiku-5-5"
    payload = extract_json_object('```json\n{"sport_type": "football", "team_name": "Liverpool"}\n```')
    assert payload["sport_type"] == "football"
    assert payload["team_name"] == "Liverpool"

    class Block:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Message:
        def __init__(self, content):
            self.content = content

    text_msg = Message([Block(type="thinking", thinking=""), Block(type="text", text="Hello")])
    assert extract_text(text_msg) == "Hello"

    tool_msg = Message([
        Block(type="tool_use", name="parse_sports_query", input={"sport_type": "basketball"})
    ])
    assert extract_tool_input(tool_msg)["sport_type"] == "basketball"


def test_parse_user_query_uses_structured_payload(monkeypatch):
    import query_agent

    monkeypatch.setattr(
        query_agent,
        "parse_query_with_claude",
        lambda system, user_query: {
            "sport_type": "football",
            "team_name": "Liverpool",
            "away_team_name": None,
            "competition_code": "Premier League",
            "season": 2026,
        },
    )
    parsed = query_agent.parse_user_query("Liverpool Premier League 2026")
    assert parsed.sport_type == "football"
    assert parsed.team_name == "Liverpool FC"
    assert parsed.competition_code == "Premier League"
    assert parsed.season == 2026
