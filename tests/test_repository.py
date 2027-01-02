from betting_edge.data import repository


def _match(match_id, home, away, league="Premier League", season=2026, status="FINISHED", date="2026-08-01T15:00:00Z"):
    return {
        "fixture": {
            "id": match_id,
            "date": date,
            "status": {"long": status},
            "venue": {"name": "Test Ground"},
        },
        "league": {"id": 2021, "name": league, "season": season},
        "teams": {
            "home": {"id": match_id * 10, "name": home},
            "away": {"id": match_id * 10 + 1, "name": away},
        },
        "goals": {"home": 2, "away": 1},
    }


def test_init_store_and_fetch_matches(tmp_path):
    db_path = str(tmp_path / "repo.db")
    repository.init_database(db_path)
    repository.store_match(_match(1, "Liverpool FC", "Arsenal FC"), "football", db_path)
    repository.store_match(
        _match(2, "Duke", "UNC", league="College Basketball", season=2026),
        "basketball",
        db_path,
    )

    football = repository.fetch_matches("football", team_name="Liverpool", db_path=db_path)
    assert len(football) == 1
    assert football.iloc[0]["home_team_name"] == "Liverpool FC"

    fixture = repository.fetch_matches(
        "football",
        team_name="Arsenal FC",
        away_team_name="Liverpool FC",
        db_path=db_path,
    )
    assert len(fixture) == 1

    basketball = repository.fetch_matches("basketball", year=2026, db_path=db_path)
    assert len(basketball) == 1
    assert repository.get_unique_leagues("football", db_path) == ["All Leagues", "Premier League"]


def test_match_context_odds_and_recent_matches(tmp_path):
    db_path = str(tmp_path / "repo.db")
    repository.init_database(db_path)
    repository.store_match(_match(7, "Chelsea FC", "Fulham FC"), "football", db_path)
    repository.store_odds(7, "Test Book", 1.9, 3.4, 4.1, db_path)

    context = repository.get_full_match_context(7, db_path)
    assert context["match_details"]["home_team_name"] == "Chelsea FC"
    assert context["latest_odds"]["bookmaker"] == "Test Book"

    latest = repository.get_latest_odds_tuple(7, db_path)
    assert latest == (1.9, 4.1, 3.4)

    lookup = repository.get_match_odds_lookup(7, db_path)
    assert lookup[0] == "Chelsea FC"
    assert lookup[2] == "football"

    recent = repository.get_recent_matches(70, db_path=db_path)
    assert len(recent) == 1
    assert recent[0]["match_id"] == 7


def test_dashboard_scan_stats_and_vocab(tmp_path):
    db_path = str(tmp_path / "repo.db")
    repository.init_database(db_path)
    repository.store_match(
        _match(11, "Liverpool FC", "Everton FC", status="SCHEDULED", date="2099-01-01T12:00:00Z"),
        "football",
        db_path,
    )
    repository.store_odds(11, "Book", 2.0, 3.2, 3.8, db_path)

    status = repository.database_status(db_path)
    assert status == {"matches": 1, "stats": 0, "odds": 1}

    counts = repository.dashboard_counts("football", db_path)
    assert counts["upcoming_matches"] == 1
    assert counts["matches_with_odds"] == 1

    scan = repository.scan_upcoming_matches("Premier League", 12, db_path)
    assert len(scan) == 1
    assert scan.iloc[0]["home_team_name"] == "Liverpool FC"

    coverage = repository.league_coverage("football", db_path)
    assert coverage.iloc[0]["league_name"] == "Premier League"

    teams = repository.list_teams("football", db_path)
    assert "Liverpool FC" in set(teams["team_name"])

    stored = repository.stored_odds("football", db_path)
    assert stored.iloc[0]["bookmaker"] == "Book"

    team_vocab, league_vocab = repository.load_query_vocab(db_path)
    assert "Liverpool FC" in team_vocab
    assert "Premier League" in league_vocab


def test_database_status_without_matches_table(tmp_path):
    db_path = str(tmp_path / "empty.db")
    assert repository.database_status(db_path) is None
