from datetime import datetime

from betting_edge.config import (
    DB_PATH,
    FOOTBALL_COMPETITION_CODES,
    FOOTBALL_LEAGUE_IDS,
    ODDS_STALENESS_HOURS,
    ODDS_TAB_SPORT_KEYS,
    RATE_LIMIT_DEFAULTS,
    SCAN_LEAGUES,
    SPORT_DEFINITIONS,
    SPORT_TYPES,
    VALUE_EDGE_LARGE_MIN,
    VALUE_EDGE_SMALL_MAX,
    default_college_year,
    default_football_season,
    football_competition_code,
    format_value_edge_percent,
    get_secret,
    odds_api_sport_key,
    odds_staleness_hours,
    season_input_max,
    sport_has_draw,
    sport_key_name,
    value_edge_size_label,
)


def test_db_path_and_sport_definitions():
    assert DB_PATH == "betting_edge.db"
    assert SPORT_TYPES == ("football", "college_football", "basketball")
    assert set(SPORT_DEFINITIONS) == set(SPORT_TYPES)
    assert SPORT_DEFINITIONS["football"]["has_draw"] is True
    assert SPORT_DEFINITIONS["basketball"]["base_url"] == "https://api.collegebasketballdata.com"
    assert sport_key_name("college_football") == "API_KEY_CFB"


def test_league_ids_and_scan_maps():
    assert FOOTBALL_LEAGUE_IDS["Premier League"] == 39
    assert FOOTBALL_LEAGUE_IDS["Champions League"] == 2001
    assert FOOTBALL_COMPETITION_CODES[39] == "PL"
    assert football_competition_code(140) == "PD"
    assert football_competition_code(None) == "PL"
    assert football_competition_code(999) == "PL"
    assert SCAN_LEAGUES["La Liga"] == "Primera Division"
    assert SCAN_LEAGUES["Champions League"] == "UEFA Champions League"


def test_odds_keys_and_draw_sports():
    assert ODDS_TAB_SPORT_KEYS["basketball"] == "basketball_ncaab"
    assert odds_api_sport_key("football", "Premier League") == "soccer_epl"
    assert odds_api_sport_key("football", "La Liga") == "soccer_spain_la_liga"
    assert odds_api_sport_key("basketball") == "basketball_ncaab"
    assert sport_has_draw("football") is True
    assert sport_has_draw("college_football") is False


def test_season_helpers_use_july_cutoff():
    assert default_football_season(datetime(2026, 6, 30)) == 2025
    assert default_football_season(datetime(2026, 7, 1)) == 2026
    assert default_college_year(datetime(2026, 3, 1)) == 2026
    assert season_input_max(datetime(2026, 3, 1)) == 2027


def test_odds_staleness_and_edge_size_thresholds():
    assert ODDS_STALENESS_HOURS == 6
    assert odds_staleness_hours() == 6
    assert VALUE_EDGE_SMALL_MAX == 0.05
    assert VALUE_EDGE_LARGE_MIN == 0.15
    assert value_edge_size_label(0.049) == "small"
    assert value_edge_size_label(0.0573) == "medium"
    assert value_edge_size_label(0.15) == "large"
    assert format_value_edge_percent(0.0573) == "5.73%"


def test_rate_limit_defaults_match_public_app_limits():
    assert RATE_LIMIT_DEFAULTS["llm"][1] == 12
    assert RATE_LIMIT_DEFAULTS["llm"][5] == 8
    assert RATE_LIMIT_DEFAULTS["scan"][1] == 4
    assert RATE_LIMIT_DEFAULTS["odds"][5] == 15
    assert RATE_LIMIT_DEFAULTS["data_fetch"][1] == 6


def test_get_secret_reads_environment(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "  env-odds-key  ")
    assert get_secret("ODDS_API_KEY") == "env-odds-key"
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    assert get_secret("ODDS_API_KEY") is None
    assert get_secret("ODDS_API_KEY", "fallback") == "fallback"


def test_root_config_shim_still_exports_helpers():
    import config

    assert config.DB_PATH == DB_PATH
    assert config.odds_api_sport_key("college_football") == "americanfootball_ncaaf"
