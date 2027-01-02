from unittest.mock import Mock

from betting_edge.data import providers
from betting_edge.data.providers import OddsAgent, fetch_college_games, fetch_football_matches, fetch_matches


class FakeResponse:
    def __init__(self, payload, status_code=200, content_type="application/json", text=""):
        self._payload = payload
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise providers.requests.exceptions.HTTPError(f"{self.status_code} error")


def test_fetch_football_matches_converts_payload(monkeypatch):
    payload = {
        "competition": {"id": 2021, "name": "Premier League"},
        "matches": [
            {
                "id": 101,
                "utcDate": "2026-08-15T14:00:00Z",
                "status": "FINISHED",
                "homeTeam": {"id": 64, "name": "Liverpool FC"},
                "awayTeam": {"id": 57, "name": "Arsenal FC"},
                "score": {"fullTime": {"home": 2, "away": 1}},
            }
        ],
    }
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["params"] = params
        captured["timeout"] = timeout
        return FakeResponse(payload)

    monkeypatch.setattr(providers.requests, "get", fake_get)
    matches = fetch_football_matches(
        "PL",
        2026,
        "https://api.football-data.org/v4",
        {"X-Auth-Token": "test-key"},
    )
    assert captured["url"].endswith("/competitions/PL/matches")
    assert captured["params"] == {"season": 2026}
    assert matches[0]["teams"]["home"]["name"] == "Liverpool FC"
    assert matches[0]["goals"]["away"] == 1
    assert matches[0]["league"]["name"] == "Premier League"


def test_fetch_matches_maps_league_id_to_competition_code(monkeypatch):
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"] = url
        return FakeResponse({"competition": {"id": 2014, "name": "Primera Division"}, "matches": []})

    monkeypatch.setattr(providers.requests, "get", fake_get)
    fetch_matches("football", api_key="k", league_id=140, season=2025)
    assert captured["url"].endswith("/competitions/PD/matches")


def test_fetch_college_games_filters_season_and_converts(monkeypatch):
    payload = [
        {
            "id": 9,
            "season": 2026,
            "startDate": "2026-11-01T00:00:00Z",
            "completed": True,
            "venue": "Bryant-Denny",
            "homeId": 1,
            "homeTeam": "Alabama",
            "awayId": 2,
            "awayTeam": "Georgia",
            "homePoints": 31,
            "awayPoints": 24,
        },
        {"id": 10, "season": 2025, "homeTeam": "Skip", "awayTeam": "Me"},
    ]

    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload),
    )
    games = fetch_college_games(
        "college_football",
        2026,
        "https://api.collegefootballdata.com",
        {"Authorization": "Bearer k", "Accept": "application/json"},
    )
    assert len(games) == 1
    assert games[0]["league"]["name"] == "College Football"
    assert games[0]["fixture"]["status"]["long"] == "completed"
    assert games[0]["goals"]["home"] == 31


def test_provider_http_errors_return_empty_list(monkeypatch):
    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *args, **kwargs: FakeResponse({}, status_code=500),
    )
    logger = Mock()
    assert fetch_football_matches("PL", 2026, "https://example.test", {}, logger=logger) == []
    logger.error.assert_called()


def test_odds_agent_uses_timeout_and_does_not_put_key_in_logs(monkeypatch, capsys):
    providers.reset_odds_cache()
    captured = {}

    def fake_get(url, params=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return FakeResponse([{"home_team": "Liverpool", "away_team": "Arsenal"}])

    monkeypatch.setattr(providers.requests, "get", fake_get)
    agent = OddsAgent(api_key="odds-secret-value-123")
    payload = agent.get_upcoming_odds(sport="soccer_epl", regions="us", markets="h2h")
    assert payload[0]["home_team"] == "Liverpool"
    assert captured["params"]["apiKey"] == "odds-secret-value-123"
    assert captured["timeout"] == 20
    logged = capsys.readouterr().out
    assert "odds-secret-value-123" not in logged


def test_odds_agent_http_error_returns_empty_list(monkeypatch):
    providers.reset_odds_cache()
    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *args, **kwargs: FakeResponse({}, status_code=401, text="nope"),
    )
    agent = OddsAgent(api_key="odds-secret-value-123")
    assert agent.list_sports() == []


def test_odds_agent_shim_reexports_class():
    from odds_agent import OddsAgent as ShimOddsAgent

    assert ShimOddsAgent is OddsAgent
