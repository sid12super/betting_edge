"""Typed wrapper around the per-sport SportPredictor.

Model math stays in training.predict.SportPredictor. This agent loads that
predictor with DB_PATH so walk-forward features can see finished matches, and
it copies through a status field so cold-start / insufficient-history results
can be flagged without changing the model internals.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from betting_edge.agents.schemas import PredictionResult
from betting_edge.config import DB_PATH, sport_has_draw

INSUFFICIENT_HISTORY = "insufficient_history"
INSUFFICIENT_HISTORY_MESSAGE = (
    "Not enough finished matches before kickoff to rate both teams. "
    "Treat this as low confidence and do not use it as a value bet."
)


def _winner_name(match_details: Dict[str, Any], home: float, away: float, draw: float) -> str:
    if home >= away and home >= draw:
        return match_details.get("teams", {}).get("home", {}).get("name") or "Home"
    if away >= home and away >= draw:
        return match_details.get("teams", {}).get("away", {}).get("name") or "Away"
    return "Draw"


def _history_status(predictor: Any, match_details: Dict[str, Any]) -> Optional[str]:
    """Flag cold-start rows when either side has no finished-match history."""
    has_history = getattr(predictor, "has_sufficient_history", None)
    if callable(has_history):
        try:
            return None if has_history(match_details) else INSUFFICIENT_HISTORY
        except Exception:
            return INSUFFICIENT_HISTORY

    features_fn = getattr(predictor, "features_for_match", None)
    if not callable(features_fn):
        return None
    try:
        from training.constants import FEATURE_COLUMNS

        features = features_fn(match_details)
        row = features[0]
        games_home = float(row[FEATURE_COLUMNS.index("games_home")])
        games_away = float(row[FEATURE_COLUMNS.index("games_away")])
    except Exception:
        return INSUFFICIENT_HISTORY
    if games_home < 1 or games_away < 1:
        return INSUFFICIENT_HISTORY
    return None


class PredictionAgent:
    """Load SportPredictor once and return typed win/draw/away probabilities."""

    def __init__(
        self,
        model_path: str = "xgb_model.json",
        mappings_path: str = "team_mappings.pkl",
        db_path: str = DB_PATH,
        model_dir: str = "models",
        backend: Optional[Any] = None,
        predictor: Optional[Any] = None,
    ):
        # model_path / mappings_path stay for call-site compatibility with the
        # previous PredictionAgentLC constructor.
        self.model_path = model_path
        self.mappings_path = mappings_path
        self.db_path = db_path
        self._backend = backend
        self._predictor = predictor
        if self._backend is None and self._predictor is None:
            from training.predict import SportPredictor

            self._predictor = SportPredictor(model_dir=model_dir, db_path=db_path)

    def predict(self, match_details: Dict[str, Any]) -> PredictionResult:
        if self._backend is not None:
            return self._from_backend(match_details)
        return self._from_predictor(match_details)

    def _from_backend(self, match_details: Dict[str, Any]) -> PredictionResult:
        raw = self._backend.invoke(match_details) or {}
        status = raw.get("status") or "ok"
        if status == "error":
            return PredictionResult(
                status="error",
                message=raw.get("message") or "Prediction model or encoders not loaded.",
            )
        history_status = None
        predictor = getattr(self._backend, "predictor", None)
        if predictor is not None:
            history_status = _history_status(predictor, match_details)
        if status == "ok" and history_status:
            status = history_status
        message = raw.get("message")
        if status == INSUFFICIENT_HISTORY and not message:
            message = INSUFFICIENT_HISTORY_MESSAGE
        return PredictionResult(
            status=status,
            predicted_winner_model=raw.get("predicted_winner_model"),
            home_win_probability=float(raw.get("home_win_probability") or 0.0),
            away_win_probability=float(raw.get("away_win_probability") or 0.0),
            draw_probability=float(raw.get("draw_probability") or 0.0),
            raw_probabilities=list(raw.get("raw_probabilities") or []),
            message=message,
        )

    def _from_predictor(self, match_details: Dict[str, Any]) -> PredictionResult:
        predictor = self._predictor
        if predictor is None or not getattr(predictor, "ready", True):
            return PredictionResult(
                status="error",
                message="Prediction model or encoders not loaded.",
            )
        try:
            probabilities = predictor.predict_proba(match_details)
        except Exception as exc:
            return PredictionResult(status="error", message=f"Prediction failed: {exc}")

        home_win_prob = float(probabilities["home_win_probability"])
        away_win_prob = float(probabilities["away_win_probability"])
        draw_prob = float(probabilities["draw_probability"])
        sport_type = match_details.get("sport_type") or "football"
        if not sport_has_draw(sport_type):
            draw_prob = 0.0
            total = home_win_prob + away_win_prob
            if total > 0:
                home_win_prob /= total
                away_win_prob /= total

        status = probabilities.get("status") or "ok"
        history_status = _history_status(predictor, match_details)
        if status == "ok" and history_status:
            status = history_status
        if probabilities.get("status") == INSUFFICIENT_HISTORY:
            status = INSUFFICIENT_HISTORY

        raw = [home_win_prob, away_win_prob, draw_prob]
        message = probabilities.get("message")
        if status == INSUFFICIENT_HISTORY and not message:
            message = INSUFFICIENT_HISTORY_MESSAGE
        return PredictionResult(
            status=status,
            predicted_winner_model=_winner_name(match_details, home_win_prob, away_win_prob, draw_prob),
            home_win_probability=home_win_prob,
            away_win_probability=away_win_prob,
            draw_probability=draw_prob,
            raw_probabilities=raw,
            message=message,
        )

    def invoke(self, match_details: Dict[str, Any]) -> Dict[str, Any]:
        payload = self.predict(match_details).dict()
        if payload.get("message") is None:
            payload.pop("message", None)
        return payload


def load_prediction_agent(
    model_path: str = "xgb_model.json",
    mappings_path: str = "team_mappings.pkl",
    db_path: str = DB_PATH,
) -> PredictionAgent:
    """Factory for UI caches such as st.cache_resource."""
    return PredictionAgent(model_path=model_path, mappings_path=mappings_path, db_path=db_path)
