from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from agent_modules.prediction_agent_wrapper import PredictionAgentLC
from agent_modules.verification_agent_wrapper import calculate_value_edges, resolve_market_odds
from training.constants import FEATURE_COLUMNS
from training.features import FeatureStore, build_feature_frame, outcome_label
from training.odds_math import (
    best_available_prices,
    fair_probabilities,
    odds_are_fresh,
    proportional_devig,
    shin_devig,
)
from training.schema import ensure_schema
from training.team_keys import team_key


def _matches_frame():
    rows = [
        {
            "match_id": 1,
            "match_date": "2024-01-01",
            "home_team_name": "Alpha",
            "away_team_name": "Beta",
            "home_score": 2,
            "away_score": 0,
        },
        {
            "match_id": 2,
            "match_date": "2024-01-08",
            "home_team_name": "Beta",
            "away_team_name": "Alpha",
            "home_score": 1,
            "away_score": 1,
        },
        {
            "match_id": 3,
            "match_date": "2024-01-15",
            "home_team_name": "Alpha",
            "away_team_name": "Gamma",
            "home_score": 0,
            "away_score": 3,
        },
    ]
    return pd.DataFrame(rows)


def test_features_do_not_use_current_or_future_results():
    df = _matches_frame()
    features = build_feature_frame(df, "football")
    # First match has no history.
    assert features.loc[0, "games_home"] == 0
    assert features.loc[0, "games_away"] == 0
    assert features.loc[0, "gf_home"] == 0
    # Second match can see match 1 only.
    assert features.loc[1, "games_home"] == 1  # Beta played once
    assert features.loc[1, "gf_home"] == 0  # Beta scored 0 in match 1
    assert features.loc[1, "ga_home"] == 2
    # Third match: Alpha played two games, scored 2 then 1.
    assert features.loc[2, "games_home"] == 2
    assert features.loc[2, "gf_home"] == pytest.approx(1.5)
    # Current match result is not included in its own features.
    store = FeatureStore("football")
    before = store.features_for_match("Alpha", "Gamma", "2024-01-15")
    store.update_with_result("Alpha", "Beta", 2, 0, "2024-01-01")
    store.update_with_result("Beta", "Alpha", 1, 1, "2024-01-08")
    after_history = store.features_for_match("Alpha", "Gamma", "2024-01-15")
    store.update_with_result("Alpha", "Gamma", 0, 3, "2024-01-15")
    leaked = store.features_for_match("Alpha", "Gamma", "2024-01-15")
    assert after_history["gf_home"] != leaked["gf_home"]
    assert before["games_home"] == 0
    assert set(FEATURE_COLUMNS).issubset(features.columns)


def test_future_match_cannot_change_earlier_features():
    df = _matches_frame()
    base = build_feature_frame(df, "football")
    extra = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "match_id": 4,
                        "match_date": "2024-02-01",
                        "home_team_name": "Alpha",
                        "away_team_name": "Beta",
                        "home_score": 9,
                        "away_score": 0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    later = build_feature_frame(extra, "football")
    for col in FEATURE_COLUMNS:
        assert later.loc[0, col] == pytest.approx(base.loc[0, col])
        assert later.loc[2, col] == pytest.approx(base.loc[2, col])


def test_proportional_and_shin_devig_sum_to_one():
    odds = [2.10, 3.40, 3.60]
    proportional = proportional_devig(odds)
    shin = shin_devig(odds)
    assert proportional is not None and shin is not None
    assert sum(proportional) == pytest.approx(1.0)
    assert sum(shin) == pytest.approx(1.0)
    raw = [1 / o for o in odds]
    assert sum(raw) > 1.0
    # De-vig shrinks the raw implied probabilities.
    assert proportional[0] < raw[0]


def test_missing_draw_odds_are_devigged_as_two_way():
    fair = fair_probabilities(1.80, 2.10, None, include_draw=True)
    assert fair["draw"] is None
    assert fair["home"] is not None and fair["away"] is not None
    assert fair["home"] + fair["away"] == pytest.approx(1.0)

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
    # De-vigged home probability is below the raw 1/1.80.
    raw_home = 1 / 1.80
    fair_home = fair_probabilities(1.80, 2.10, None, include_draw=False)["home"]
    expected_edge = 0.55 - fair_home
    assert result["all_value_edges"]["Duke_win"] == pytest.approx(round(expected_edge, 4))
    assert fair_home < raw_home


def test_best_price_and_staleness():
    rows = [
        {"home_team_odds": 1.90, "draw_odds": 3.40, "away_team_odds": 4.00},
        {"home_team_odds": 2.05, "draw_odds": 3.20, "away_team_odds": 4.20},
    ]
    best = best_available_prices(rows, include_draw=True)
    assert best["home_team_odds"] == 2.05
    assert best["draw_odds"] == 3.40
    assert best["away_team_odds"] == 4.20

    now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=2)).isoformat()
    stale = (now - timedelta(hours=12)).isoformat()
    assert odds_are_fresh(fresh, now=now, max_age_hours=6) is True
    assert odds_are_fresh(stale, now=now, max_age_hours=6) is False
    assert odds_are_fresh(None, now=now, max_age_hours=6) is False


def test_resolve_market_odds_ignores_stale_rows(tmp_path):
    db_path = tmp_path / "odds.db"
    ensure_schema(str(db_path))
    from betting_edge.data import repository

    conn = repository.connect(str(db_path))
    stale = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    conn.execute(
        """
        INSERT INTO odds (match_id, bookmaker, bet_type, home_team_odds, draw_odds, away_team_odds, last_updated)
        VALUES (11, 'OldBook', 'h2h', 1.5, 4.0, 6.0, ?)
        """,
        (stale,),
    )
    conn.commit()
    conn.close()
    match = {
        "sport_type": "football",
        "fixture": {"id": 11, "status": "SCHEDULED"},
        "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
        "league": {"name": "Premier League"},
    }
    resolved = resolve_market_odds(11, match, data_agent=None, db_path=str(db_path))
    assert resolved is None


def _sample_db(tmp_path):
    from training.sample_data import load_sample_database

    db_path = tmp_path / "history.db"
    load_sample_database(str(db_path))
    return str(db_path)


def test_per_sport_outcome_shapes_and_no_college_draw(tmp_path):
    db_path = _sample_db(tmp_path)
    agent = PredictionAgentLC(db_path=db_path)
    if not agent.predictor.ready:
        pytest.skip("Trained per-sport models are not available")

    soccer = agent.invoke(
        {
            "sport_type": "football",
            "fixture": {"id": 1, "date": "2026-12-01"},
            "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
        }
    )
    college = agent.invoke(
        {
            "sport_type": "college_football",
            "fixture": {"id": 2, "date": "2026-11-01"},
            "teams": {"home": {"name": "Alabama"}, "away": {"name": "Georgia"}},
        }
    )
    basketball = agent.invoke(
        {
            "sport_type": "basketball",
            "fixture": {"id": 3, "date": "2026-03-01"},
            "teams": {"home": {"name": "Duke Blue Devils"}, "away": {"name": "North Carolina Tar Heels"}},
        }
    )
    for payload in (soccer, college, basketball):
        assert payload["status"] == "ok"
        assert set(payload) >= {
            "predicted_winner_model",
            "home_win_probability",
            "away_win_probability",
            "draw_probability",
            "raw_probabilities",
        }
        total = (
            payload["home_win_probability"]
            + payload["away_win_probability"]
            + payload["draw_probability"]
        )
        assert total == pytest.approx(1.0, abs=1e-5)

    assert soccer["draw_probability"] > 0
    assert college["draw_probability"] == 0.0
    assert basketball["draw_probability"] == 0.0
    assert college["predicted_winner_model"] != "Draw"
    assert basketball["predicted_winner_model"] != "Draw"


def test_real_teams_with_history_do_not_get_unknown_team_prior(tmp_path):
    db_path = _sample_db(tmp_path)
    agent = PredictionAgentLC(db_path=db_path)
    if not agent.predictor.ready:
        pytest.skip("Trained per-sport models are not available")

    known = agent.invoke(
        {
            "sport_type": "football",
            "fixture": {"id": 900001, "date": "2026-12-30"},
            "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
        }
    )
    unknown = agent.invoke(
        {
            "sport_type": "football",
            "fixture": {"id": 900002, "date": "2026-12-30"},
            "teams": {"home": {"name": "Unknown Athletic"}, "away": {"name": "Nobody United"}},
        }
    )
    cold = PredictionAgentLC(db_path=str(tmp_path / "missing.db")).invoke(
        {
            "sport_type": "football",
            "fixture": {"id": 900003, "date": "2026-12-30"},
            "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
        }
    )

    assert known["status"] == "ok"
    assert unknown["status"] == "insufficient_history"
    assert cold["status"] == "insufficient_history"
    known_probs = (
        known["home_win_probability"],
        known["draw_probability"],
        known["away_win_probability"],
    )
    unknown_probs = (
        unknown["home_win_probability"],
        unknown["draw_probability"],
        unknown["away_win_probability"],
    )
    assert known_probs != unknown_probs


def test_insufficient_history_is_not_treated_as_a_value_bet():
    from agent_modules.verification_agent_wrapper import VerificationAgentLC

    agent = VerificationAgentLC.__new__(VerificationAgentLC)
    agent.data_agent = object()
    result = agent.invoke(
        {
            "match": {
                "sport_type": "basketball",
                "fixture": {"id": 1, "status": "SCHEDULED"},
                "teams": {"home": {"name": "Duke"}, "away": {"name": "UNC"}},
            },
            "prediction": {
                "status": "insufficient_history",
                "home_win_probability": 0.90,
                "away_win_probability": 0.10,
                "draw_probability": 0.0,
                "message": "Not enough finished matches before kickoff to rate both teams.",
            },
        }
    )
    assert result["confidence"] == "Low"
    assert result["value_edge"] == "Low"
    assert result["recommended_bet_side"] == "None"
    assert result["raw_value_edge"] == 0.0


def test_history_cache_refreshes_after_database_is_filled(tmp_path):
    from training.predict import SportPredictor

    db_path = tmp_path / "live.db"
    predictor = SportPredictor(db_path=str(db_path))
    match = {
        "sport_type": "football",
        "fixture": {"id": 900010, "date": "2026-12-30"},
        "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
    }
    assert predictor.has_sufficient_history(match) is False
    from training.sample_data import load_sample_database

    load_sample_database(str(db_path))
    assert predictor.has_sufficient_history(match) is True


def test_recommendation_does_not_bet_on_insufficient_history(monkeypatch):
    from agent_modules.recommendation_agent_wrapper import RecommendationAgentLC

    monkeypatch.setattr(
        "agent_modules.recommendation_agent_wrapper.complete_text",
        lambda system, user, max_tokens=1024, effort="low": "Analysis only. Only bet what you can afford to lose.",
    )
    result = RecommendationAgentLC().invoke(
        {
            "match": {
                "sport_type": "basketball",
                "fixture": {"date": "2026-03-01", "status": "scheduled"},
                "teams": {"home": {"name": "Duke"}, "away": {"name": "UNC"}},
                "goals": {"home": None, "away": None},
            },
            "prediction_output": {
                "status": "insufficient_history",
                "predicted_winner_model": "Duke",
                "home_win_probability": 0.90,
                "draw_probability": 0.0,
                "away_win_probability": 0.10,
            },
            "verification_output": {
                "raw_value_edge": 0.0,
                "value_edge": "Low",
                "confidence": "Low",
                "recommended_bet_side": "None",
            },
            "behavior_output": {"action": "SAFE_PICK", "risk_factor": 0.2},
        }
    )
    assert result["recommended_bet_side"] == "None"
    assert result["safest_bet_side"] == "EXPLANATION_ONLY"


def test_college_football_calibrator_is_not_loaded():
    agent = PredictionAgentLC()
    assert "college_football" not in agent.predictor.calibrators


def test_soccer_alias_keys_match_app_and_sample_names():
    assert team_key("Manchester City FC", "football") == team_key("Man City", "football")
    assert team_key("Wolverhampton Wanderers FC", "football") == team_key("Wolves", "football")
    assert outcome_label(1, 1, "football") == 1
    assert outcome_label(1, 1, "basketball") is None
    assert outcome_label(70, 70, "college_football") is None
