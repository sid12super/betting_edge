from betting_edge.agents.prediction import INSUFFICIENT_HISTORY, PredictionAgent
from betting_edge.agents.schemas import PredictionResult


class FakeBackend:
    def invoke(self, match_details):
        home = match_details["teams"]["home"]["name"]
        return {
            "status": "ok",
            "predicted_winner_model": home,
            "home_win_probability": 0.51,
            "away_win_probability": 0.29,
            "draw_probability": 0.20,
            "raw_probabilities": [0.51, 0.29, 0.20],
        }


class FakePredictor:
    ready = True

    def __init__(self, games_home=4.0, games_away=3.0, status=None):
        self.games_home = games_home
        self.games_away = games_away
        self.status = status
        self.calls = []

    def predict_proba(self, match_details):
        self.calls.append(match_details)
        payload = {
            "home_win_probability": 0.51,
            "away_win_probability": 0.29,
            "draw_probability": 0.20,
        }
        if self.status:
            payload["status"] = self.status
        return payload

    def features_for_match(self, match_details):
        del match_details
        from training.constants import FEATURE_COLUMNS

        row = [0.0] * len(FEATURE_COLUMNS)
        row[FEATURE_COLUMNS.index("games_home")] = self.games_home
        row[FEATURE_COLUMNS.index("games_away")] = self.games_away
        return [row]


MATCH = {
    "sport_type": "football",
    "fixture": {"id": 1, "date": "2026-12-01"},
    "teams": {"home": {"name": "Liverpool FC"}, "away": {"name": "Arsenal FC"}},
}


def test_prediction_agent_wraps_backend_without_rewriting_math():
    agent = PredictionAgent(backend=FakeBackend())
    result = agent.predict(MATCH)
    assert isinstance(result, PredictionResult)
    assert result.status == "ok"
    assert result.predicted_winner_model == "Liverpool FC"
    assert result.home_win_probability == 0.51
    payload = agent.invoke(MATCH)
    assert payload["status"] == "ok"
    assert payload["draw_probability"] == 0.20


def test_prediction_agent_wraps_sport_predictor_and_carries_status():
    predictor = FakePredictor()
    agent = PredictionAgent(predictor=predictor, db_path="betting_edge.db")
    result = agent.predict(MATCH)
    assert result.status == "ok"
    assert result.home_win_probability == 0.51
    assert predictor.calls


def test_prediction_agent_flags_insufficient_history_for_cold_start():
    predictor = FakePredictor(games_home=0.0, games_away=0.0)
    result = PredictionAgent(predictor=predictor).predict(MATCH)
    assert result.status == INSUFFICIENT_HISTORY
    assert result.home_win_probability == 0.51


def test_prediction_agent_fails_closed_when_history_features_error():
    class BrokenPredictor(FakePredictor):
        def features_for_match(self, match_details):
            del match_details
            raise RuntimeError("feature store unavailable")

    result = PredictionAgent(predictor=BrokenPredictor()).predict(MATCH)
    assert result.status == INSUFFICIENT_HISTORY
    assert result.message


def test_prediction_agent_passes_through_backend_insufficient_history():
    class StatusBackend:
        def invoke(self, match_details):
            del match_details
            return {
                "status": "insufficient_history",
                "predicted_winner_model": "Liverpool FC",
                "home_win_probability": 0.40,
                "away_win_probability": 0.35,
                "draw_probability": 0.25,
                "raw_probabilities": [0.40, 0.35, 0.25],
                "message": "Not enough finished matches for a reliable rating.",
            }

    result = PredictionAgent(backend=StatusBackend()).predict(MATCH)
    assert result.status == "insufficient_history"
    assert "reliable" in (result.message or "")
