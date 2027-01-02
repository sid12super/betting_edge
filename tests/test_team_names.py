from betting_edge.data.team_names import (
    fuzzy_match_league,
    fuzzy_match_team,
    normalize_team_name,
)


def test_normalize_team_name_aliases_and_suffixes():
    assert normalize_team_name("Arsenal FC") == "arsenal"
    assert normalize_team_name("FC Barcelona") == "barcelona"
    assert normalize_team_name("Manchester City FC") == "manchester city"
    assert normalize_team_name("Wolverhampton Wanderers FC") == "wolves"
    assert normalize_team_name("Bayern München") == "bayern munchen"
    assert normalize_team_name("FC Bayern Munchen") == "bayern munich"
    assert normalize_team_name("") == ""
    assert normalize_team_name(None) == ""


def test_fuzzy_match_team_aliases_and_vocab():
    vocab = ["Manchester City FC", "Liverpool FC", "FC Bayern München"]
    assert fuzzy_match_team("Man City", vocab=vocab) == "Manchester City FC"
    assert fuzzy_match_team("Liverpool", vocab=vocab) == "Liverpool FC"
    assert fuzzy_match_team("Bayern", vocab=vocab) == "FC Bayern München"
    assert fuzzy_match_team("Unknown Athletic", vocab=vocab) == "Unknown Athletic"
    assert fuzzy_match_team("", vocab=vocab) == ""


def test_fuzzy_match_league_aliases():
    vocab = ["Premier League", "Primera Division", "UEFA Champions League"]
    assert fuzzy_match_league("PL", vocab=vocab) == "Premier League"
    assert fuzzy_match_league("La Liga", vocab=vocab) == "Primera Division"
    assert fuzzy_match_league("Champions League", vocab=vocab) == "UEFA Champions League"
    assert fuzzy_match_league("Premier League", vocab=vocab) == "Premier League"


def test_college_normalize_and_same_team_matching():
    assert normalize_team_name("Duke", sport_type="basketball") == normalize_team_name(
        "Duke Blue Devils", sport_type="basketball"
    )
    assert normalize_team_name("Appalachian State", sport_type="college_football") == normalize_team_name(
        "App State", sport_type="college_football"
    )


def test_team_matching_shim_reexports_normalize():
    from team_matching import normalize_team_name as shim_normalize

    assert shim_normalize("Chelsea FC") == "chelsea"
