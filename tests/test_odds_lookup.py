from datetime import datetime, timedelta

from betting_edge.agents.odds import extract_h2h_odds, fetch_odds_for_match, match_odds_event
from betting_edge.data import repository


def test_match_odds_event_uses_normalized_team_names():
    events = [
        {"home_team": "Liverpool", "away_team": "Arsenal", "bookmakers": []},
        {"home_team": "Chelsea", "away_team": "Everton", "bookmakers": []},
    ]
    matched = match_odds_event(events, "Liverpool FC", "Arsenal FC")
    assert matched["home_team"] == "Liverpool"


def test_extract_h2h_odds_requires_draw_for_soccer():
    event = {
        "bookmakers": [
            {
                "title": "TestBook",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Liverpool", "price": 1.9},
                            {"name": "Arsenal", "price": 3.4},
                        ],
                    }
                ],
            }
        ]
    }
    assert extract_h2h_odds(event, "Liverpool FC", "Arsenal FC", "football") is None
    event["bookmakers"][0]["markets"][0]["outcomes"].append({"name": "Draw", "price": 3.5})
    extracted = extract_h2h_odds(event, "Liverpool FC", "Arsenal FC", "football")
    assert extracted["home_team_odds"] == 1.9
    assert extracted["draw_odds"] == 3.5


class FakeOddsAgent:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get_upcoming_odds(self, sport, regions, markets):
        self.calls.append({"sport": sport, "regions": regions, "markets": markets})
        return self.payload


def test_fetch_odds_for_match_uses_db_then_live_api(tmp_path):
    db_path = str(tmp_path / "odds.db")
    repository.init_database(db_path)
    repository.store_match(
        {
            "fixture": {
                "id": 55,
                "date": "2026-12-01T15:00:00Z",
                "status": {"long": "SCHEDULED"},
                "venue": {"name": "Anfield"},
            },
            "league": {"id": 39, "name": "Premier League", "season": 2026},
            "teams": {
                "home": {"id": 1, "name": "Liverpool FC"},
                "away": {"id": 2, "name": "Arsenal FC"},
            },
            "goals": {"home": None, "away": None},
        },
        "football",
        db_path,
    )
    fake = FakeOddsAgent(
        [
            {
                "home_team": "Liverpool",
                "away_team": "Arsenal",
                "bookmakers": [
                    {
                        "title": "TestBook",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Liverpool", "price": 1.85},
                                    {"name": "Arsenal", "price": 4.10},
                                    {"name": "Draw", "price": 3.60},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    )
    odds = fetch_odds_for_match(55, db_path=db_path, odds_agent=fake)
    assert odds["home_team_odds"] == 1.85
    assert fake.calls[0]["sport"] == "soccer_epl"

    cached = fetch_odds_for_match(55, db_path=db_path, odds_agent=FakeOddsAgent([]))
    assert cached["away_team_odds"] == 4.10


def test_fetch_odds_for_match_refreshes_stale_stored_odds(tmp_path):
    db_path = str(tmp_path / "stale.db")
    repository.init_database(db_path)
    repository.store_match(
        {
            "fixture": {
                "id": 77,
                "date": "2026-12-01T15:00:00Z",
                "status": {"long": "SCHEDULED"},
                "venue": {"name": "Anfield"},
            },
            "league": {"id": 39, "name": "Premier League", "season": 2026},
            "teams": {
                "home": {"id": 1, "name": "Liverpool FC"},
                "away": {"id": 2, "name": "Arsenal FC"},
            },
            "goals": {"home": None, "away": None},
        },
        "football",
        db_path,
    )
    repository.store_odds(77, "Old Book", 1.50, 3.10, 5.00, db_path)
    conn = repository.connect(db_path)
    stale_stamp = (datetime.utcnow() - timedelta(hours=12)).isoformat()
    conn.execute("UPDATE odds SET last_updated = ? WHERE match_id = ?", (stale_stamp, 77))
    conn.commit()
    conn.close()

    fake = FakeOddsAgent(
        [
            {
                "home_team": "Liverpool",
                "away_team": "Arsenal",
                "bookmakers": [
                    {
                        "title": "FreshBook",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Liverpool", "price": 1.95},
                                    {"name": "Arsenal", "price": 3.90},
                                    {"name": "Draw", "price": 3.40},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    )
    odds = fetch_odds_for_match(77, db_path=db_path, odds_agent=fake)
    assert odds["home_team_odds"] == 1.95
    assert fake.calls, "stale stored odds should trigger a live Odds API fetch"

    refreshed = fetch_odds_for_match(77, db_path=db_path, odds_agent=FakeOddsAgent([]))
    assert refreshed["home_team_odds"] == 1.95

    conn = repository.connect(db_path)
    conn.execute("UPDATE odds SET last_updated = ? WHERE match_id = ?", (stale_stamp, 77))
    conn.commit()
    conn.close()
    unavailable = fetch_odds_for_match(77, db_path=db_path, odds_agent=FakeOddsAgent([]))
    assert unavailable is None
