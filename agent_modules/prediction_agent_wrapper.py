"""Deprecated compatibility shim. Import PredictionAgent from betting_edge.agents.prediction."""

from betting_edge.agents.prediction import PredictionAgent, load_prediction_agent  # noqa: F401
from betting_edge.config import DB_PATH


class PredictionAgentLC(PredictionAgent):
    """Compatibility wrapper that keeps the old constructor and `.predictor`."""

    def __init__(
        self,
        model_path="xgb_model.json",
        mappings_path="team_mappings.pkl",
        db_path=None,
    ):
        super().__init__(
            model_path=model_path,
            mappings_path=mappings_path,
            db_path=db_path or DB_PATH,
        )

    @property
    def predictor(self):
        return self._predictor
