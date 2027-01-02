import pandas as pd

from betting_edge.agents.behavior import BehaviorAgent
from betting_edge.agents.ethics import EthicsAgent
from betting_edge.agents.prediction import PredictionAgent
from betting_edge.agents.query import QueryAgent
from betting_edge.agents.recommendation import RecommendationAgent
from betting_edge.agents.schemas import DeepAnalysisResult, QueryLookupResult
from betting_edge.agents.verification import VerificationAgent
from betting_edge.pipeline import BettingEdgePipeline, load_pipeline


class FakePredBackend:
    def invoke(self, match_details):
        del match_details
        return {
            "status": "ok",
            "predicted_winner_model": "Liverpool FC",
            "home_win_probability": 0.58,
            "away_win_probability": 0.22,
            "draw_probability": 0.20,
            "raw_probabilities": [0.58, 0.22, 0.20],
        }


class FakeBehaviorModel:
    def predict_action(self, state_vec):
        del state_vec
        return 1


def _pipeline(ethics_classifier=None, recommendation_text=None):
    matches = pd.DataFrame(
        [
            {
                "match_id": 101,
                "match_date": "2026-12-01T15:00:00Z",
                "status": "SCHEDULED",
                "league_name": "Premier League",
                "season": 2026,
                "home_team_id": 1,
                "home_team_name": "Liverpool FC",
                "away_team_id": 2,
                "away_team_name": "Arsenal FC",
                "home_score": None,
                "away_score": None,
            }
        ]
    )

    def fake_parse(system, user_query):
        del system, user_query
        return {
            "sport_type": "football",
            "team_name": "Liverpool FC",
            "away_team_name": None,
            "competition_code": "Premier League",
            "season": 2026,
        }

    def fake_lookup(**kwargs):
        del kwargs
        return matches

    rec_text = recommendation_text or "Liverpool are slight favourites. Only bet what you can afford to lose."
    return BettingEdgePipeline(
        query_agent=QueryAgent(parse_fn=fake_parse),
        prediction_agent=PredictionAgent(backend=FakePredBackend()),
        verification_factory=lambda sport: VerificationAgent(
            sport_type=sport,
            odds_fetcher=lambda match_id: {
                "home_team_odds": 1.70,
                "away_team_odds": 4.50,
                "draw_odds": 3.80,
            },
        ),
        behavior_agent=BehaviorAgent(model=FakeBehaviorModel()),
        recommendation_agent=RecommendationAgent(complete_fn=lambda **kwargs: rec_text),
        ethics_agent=EthicsAgent(classifier=ethics_classifier or (lambda text: (0.1, 0.9))),
        match_lookup=fake_lookup,
        context_lookup=lambda match_id: {
            "home_team_stats": {"ball_possession": 55},
            "latest_odds": {"home_team_odds": 1.70, "away_team_odds": 4.50, "draw_odds": 3.80},
        },
    )


def test_pipeline_query_lookup_returns_typed_matches():
    pipeline = _pipeline()
    result = pipeline.lookup("Liverpool Premier League 2026")
    assert isinstance(result, QueryLookupResult)
    assert result.status == "ok"
    assert result.filtered_matches[0]["teams"]["home"]["name"] == "Liverpool FC"
    payload = pipeline.run("Liverpool Premier League 2026")
    assert payload["status"] == "ok"
    assert payload["filtered_matches"]


def test_pipeline_deep_analysis_end_to_end_with_fakes():
    pipeline = _pipeline()
    lookup = pipeline.lookup("Liverpool")
    analysis = pipeline.analyze(
        lookup.filtered_matches[0],
        user_context={"risk_tolerance": "Medium", "user_id": "tester"},
    )
    assert isinstance(analysis, DeepAnalysisResult)
    assert analysis.status == "ok"
    assert analysis.prediction["home_win_probability"] == 0.58
    assert analysis.verification["market_odds"]["home_team_odds"] == 1.70
    assert analysis.action["action"] == "VALUE_BET"
    assert analysis.action["match_context"]["odds_spread"] > 0
    assert analysis.ethics["status"] == "pass"
    assert analysis.recommendation["recommendation_strategy"] != "BLOCKED"
    assert analysis.detailed_stats

    # Reusing the same pipeline keeps behavior interaction state.
    second = pipeline.analyze(lookup.filtered_matches[0], user_context={"user_id": "tester"})
    assert second.action["interaction_context"]["decision_count"] == 2.0


def test_pipeline_blocks_recommendation_when_ethics_fails():
    pipeline = _pipeline(ethics_classifier=lambda text: (0.95, 0.05))
    lookup = pipeline.lookup("Liverpool")
    analysis = pipeline.run_deep_analysis(lookup.filtered_matches[0])
    assert analysis["ethics"]["status"] == "fail"
    assert analysis["recommendation"]["recommendation_strategy"] == "BLOCKED"
    assert analysis["recommendation"]["recommended_bet_side"] == "None"


def test_pipeline_fails_closed_when_ethics_unchecked():
    pipeline = _pipeline(ethics_classifier=lambda text: (_ for _ in ()).throw(RuntimeError("boom")))
    lookup = pipeline.lookup("Liverpool")
    analysis = pipeline.analyze(lookup.filtered_matches[0])
    assert analysis.ethics["status"] == "unchecked"
    assert analysis.recommendation["recommendation_strategy"] == "BLOCKED"


def test_pipeline_module_has_no_streamlit_import():
    import betting_edge.pipeline as pipeline_module

    source = open(pipeline_module.__file__, encoding="utf-8").read()
    assert "streamlit" not in source
    assert "import streamlit" not in source


def test_load_pipeline_factory_builds_pipeline():
    pipeline = load_pipeline(
        query_agent=QueryAgent(parse_fn=lambda system, user: {"sport_type": "football"}),
        prediction_agent=PredictionAgent(backend=FakePredBackend()),
        behavior_agent=BehaviorAgent(model=FakeBehaviorModel()),
        recommendation_agent=RecommendationAgent(complete_fn=lambda **kwargs: "ok"),
        ethics_agent=EthicsAgent(classifier=lambda text: (0.1, 0.9)),
        match_lookup=lambda **kwargs: pd.DataFrame(),
    )
    assert isinstance(pipeline, BettingEdgePipeline)
