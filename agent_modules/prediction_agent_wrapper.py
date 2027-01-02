# /agent_modules/prediction_agent_wrapper.py

import numpy as np

from betting_edge.config import DB_PATH, sport_has_draw
from training.constants import normalize_sport
from training.predict import SportPredictor


class PredictionAgentLC:  # Renamed for consistency, but acts as the wrapper for XGBoost
    def __init__(self, model_path="xgb_model.json", mappings_path="team_mappings.pkl", db_path=None):
        # model_path / mappings_path are kept for call-site compatibility.
        # Inference now loads per-sport models from models/.
        self.model_path = model_path
        self.mappings_path = mappings_path
        self.predictor = SportPredictor(db_path=db_path or DB_PATH)
        self.target_names = ["home_win", "draw", "away_win"]

    def invoke(self, match_details: dict) -> dict:
        """
        Predicts the outcome probabilities for a given match.

        Args:
            match_details (dict): Dictionary containing match information,
                                  e.g., from the pipeline's filtered_matches.

        Returns:
            dict: A dictionary with predicted winner and probabilities for home win, away win, and draw.
        """
        if not self.predictor.ready:
            return {"status": "error", "message": "Prediction model or encoders not loaded."}

        try:
            probabilities = self.predictor.predict_proba(match_details)
            has_history = self.predictor.has_sufficient_history(match_details)
        except Exception as exc:
            return {"status": "error", "message": f"Prediction failed: {exc}"}

        home_win_prob = float(probabilities["home_win_probability"])
        away_win_prob = float(probabilities["away_win_probability"])
        draw_prob = float(probabilities["draw_probability"])
        sport_type = normalize_sport(match_details.get("sport_type") or "football")
        if not sport_has_draw(sport_type):
            draw_prob = 0.0
            total = home_win_prob + away_win_prob
            if total > 0:
                home_win_prob /= total
                away_win_prob /= total

        raw = [home_win_prob, away_win_prob, draw_prob]
        predicted_outcome_index = int(np.argmax([home_win_prob, away_win_prob, draw_prob]))
        if predicted_outcome_index == 0:
            predicted_winner_name = match_details["teams"]["home"]["name"]
        elif predicted_outcome_index == 1:
            predicted_winner_name = match_details["teams"]["away"]["name"]
        else:
            predicted_winner_name = "Draw"

        payload = {
            "status": "ok" if has_history else "insufficient_history",
            "predicted_winner_model": predicted_winner_name,
            "home_win_probability": home_win_prob,
            "away_win_probability": away_win_prob,
            "draw_probability": draw_prob,
            "raw_probabilities": raw,
        }
        if not has_history:
            payload["message"] = (
                "Not enough finished matches before kickoff to rate both teams. "
                "Treat this as low confidence and do not use it as a value bet."
            )
        return payload
