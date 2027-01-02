from betting_edge.agents.query import QueryAgent, detect_fixture, resolve_temporal
from betting_edge.agents.schemas import SportsDataQuery


def test_resolve_temporal_and_fixture_detection():
    assert resolve_temporal("Liverpool matches") is None
    assert resolve_temporal("Arsenal 2023") == 2023
    fixture = detect_fixture("Arsenal vs Liverpool")
    assert fixture is not None
    assert "Arsenal" in fixture[0]
    assert "Liverpool" in fixture[1]


def test_query_agent_sanitizes_wraps_and_fuzzy_matches():
    captured = {}

    def fake_parse(system, user_query):
        captured["system"] = system
        captured["user"] = user_query
        return {
            "sport_type": "football",
            "team_name": "Man City",
            "away_team_name": None,
            "competition_code": "PL",
            "season": None,
        }

    agent = QueryAgent(parse_fn=fake_parse)
    parsed = agent.parse("  Man City Premier League matches\n" + ("x" * 500))
    assert isinstance(parsed, SportsDataQuery)
    assert parsed.sport_type == "football"
    assert parsed.team_name == "Manchester City FC"
    assert parsed.competition_code == "Premier League"
    assert "<<<USER_QUERY>>>" in captured["user"]
    assert "untrusted" in captured["system"].lower() or "untrusted" in captured["user"].lower()
    assert "ANTHROPIC" not in captured["system"]
    assert "sk-" not in captured["user"]


def test_query_agent_fills_fixture_when_model_misses_away_team():
    def fake_parse(system, user_query):
        del system, user_query
        return {
            "sport_type": "football",
            "team_name": "Arsenal",
            "away_team_name": None,
            "competition_code": None,
            "season": None,
        }

    parsed = QueryAgent(parse_fn=fake_parse).parse("Arsenal vs Liverpool")
    assert parsed.team_name == "Arsenal FC"
    assert parsed.away_team_name == "Liverpool FC"
