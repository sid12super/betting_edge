"""Training and verification constants.

Sport definitions and the odds staleness window come from betting_edge.config.
ODDS_STALENESS_HOURS can be overridden with the ODDS_STALENESS_HOURS secret/env.
"""

from __future__ import annotations

from pathlib import Path

from betting_edge.config import (
    FINISHED_MATCH_STATUSES,
    SPORT_TYPES,
    get_int_setting,
    sport_has_draw as config_sport_has_draw,
)

SPORTS = SPORT_TYPES

FINISHED_STATUSES = {status.lower() for status in FINISHED_MATCH_STATUSES} | {
    "ft",
    "full-time",
    "full time",
}

# Default freshness window for stored odds. Config reads the override.
ODDS_STALENESS_HOURS = 6

# proportional (default) or shin
DEVIG_METHOD = "proportional"

ELO_START = 1500.0
ELO_K = {
    "football": 20.0,
    "college_football": 24.0,
    "basketball": 20.0,
}
ELO_HOME_ADV = {
    "football": 60.0,
    "college_football": 55.0,
    "basketball": 70.0,
}
FORM_WINDOW = 5
REST_DAYS_CAP = 21.0
REST_DAYS_DEFAULT = 7.0

FEATURE_COLUMNS = [
    "elo_home",
    "elo_away",
    "elo_diff",
    "form_pts_home",
    "form_pts_away",
    "gf_home",
    "ga_home",
    "gf_away",
    "ga_away",
    "win_rate_home",
    "win_rate_away",
    "rest_home",
    "rest_away",
    "rest_diff",
    "games_home",
    "games_away",
    "home_adv",
]

# Internal class order used by the trained models.
SOCCER_CLASS_NAMES = ["home_win", "draw", "away_win"]
TWO_WAY_CLASS_NAMES = ["home_win", "away_win"]

MODEL_DIR = Path("models")
META_PATH = MODEL_DIR / "predictor_meta.json"
CALIBRATOR_PATH = MODEL_DIR / "calibrators.pkl"

XGBOOST_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.08,
    "max_depth": 3,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 4,
    "reg_lambda": 1.5,
    "n_jobs": 2,
    "random_state": 42,
}


def model_path_for_sport(sport_type: str) -> Path:
    return MODEL_DIR / f"{sport_type}_xgb.json"


def odds_staleness_hours() -> float:
    value = get_int_setting("ODDS_STALENESS_HOURS", ODDS_STALENESS_HOURS)
    return float(value) if value > 0 else float(ODDS_STALENESS_HOURS)


def sport_has_draw(sport_type: str | None) -> bool:
    return config_sport_has_draw(sport_type)


def normalize_sport(sport_type: str | None) -> str:
    sport = (sport_type or "football").strip().lower()
    if sport in {"soccer", "football"}:
        return "football"
    if sport in {"college_football", "ncaaf", "cfb"}:
        return "college_football"
    if sport in {"basketball", "ncaab", "cbb"}:
        return "basketball"
    return sport
