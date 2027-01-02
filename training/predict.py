"""Load per-sport models and produce the public prediction payload."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from xgboost import XGBClassifier

from training.constants import (
    FEATURE_COLUMNS,
    normalize_sport,
    sport_has_draw,
)
from training.evaluate import n_classes_for_sport, predict_proba_aligned
from training.features import FeatureStore, replay_until
from betting_edge.config import DB_PATH
from training.schema import load_matches


class SportPredictor:
    """Loads per-sport XGBoost models and optional calibrators."""

    def __init__(
        self,
        model_dir: str = "models",
        db_path: Optional[str] = None,
        meta_path: Optional[str] = None,
        calibrator_path: Optional[str] = None,
    ):
        self.model_dir = Path(model_dir)
        self.db_path = db_path if db_path is not None else DB_PATH
        self.meta_path = Path(meta_path) if meta_path else self.model_dir / "predictor_meta.json"
        self.calibrator_path = (
            Path(calibrator_path) if calibrator_path else self.model_dir / "calibrators.pkl"
        )
        self.models: Dict[str, XGBClassifier] = {}
        self.calibrators: Dict[str, Any] = {}
        self.meta: Dict[str, Any] = {}
        self._history_cache: Dict[str, Any] = {}
        self._history_fingerprint = None
        self._load()

    def _load(self) -> None:
        if self.meta_path.is_file():
            self.meta = json.loads(self.meta_path.read_text())
        if self.calibrator_path.is_file():
            with open(self.calibrator_path, "rb") as handle:
                loaded = pickle.load(handle) or {}
            # Honor walk-forward: only keep a sport calibrator when meta says it helped.
            kept = {}
            sports_meta = (self.meta or {}).get("sports") or {}
            for sport, calibrator in loaded.items():
                sport_meta = sports_meta.get(sport) or {}
                calibration = sport_meta.get("calibration") or {}
                if calibration.get("used") is False:
                    continue
                kept[sport] = calibrator
            self.calibrators = kept
        for sport in ("football", "college_football", "basketball"):
            path = self.model_dir / f"{sport}_xgb.json"
            if not path.is_file():
                continue
            model = XGBClassifier()
            model.load_model(str(path))
            self.models[sport] = model

    @property
    def ready(self) -> bool:
        return bool(self.models)

    def _db_fingerprint(self):
        if not self.db_path:
            return None
        path = Path(self.db_path)
        if not path.is_file():
            return None
        stat = path.stat()
        return (stat.st_mtime_ns, stat.st_size)

    def _history(self, sport_type: str):
        fingerprint = self._db_fingerprint()
        if fingerprint != self._history_fingerprint:
            self._history_cache = {}
            self._history_fingerprint = fingerprint
        if sport_type in self._history_cache:
            return self._history_cache[sport_type]
        if not self.db_path:
            self._history_cache[sport_type] = None
            return None
        matches = load_matches(self.db_path, sport_type=sport_type, finished_only=True)
        self._history_cache[sport_type] = matches
        return matches

    def _feature_dict(self, match_details: dict) -> Dict[str, float]:
        sport = normalize_sport(match_details.get("sport_type"))
        home = match_details.get("teams", {}).get("home", {}).get("name", "")
        away = match_details.get("teams", {}).get("away", {}).get("name", "")
        match_date = match_details.get("fixture", {}).get("date")
        match_id = match_details.get("fixture", {}).get("id")
        history = self._history(sport)
        if history is None or history.empty:
            store = FeatureStore(sport)
        else:
            store = replay_until(
                history,
                sport,
                before_date=match_date,
                exclude_match_id=match_id,
            )
        return store.features_for_match(home, away, match_date)

    def features_for_match(self, match_details: dict) -> np.ndarray:
        features = self._feature_dict(match_details)
        return np.array([[features[col] for col in FEATURE_COLUMNS]], dtype=float)

    def has_sufficient_history(self, match_details: dict) -> bool:
        features = self._feature_dict(match_details)
        return features.get("games_home", 0) >= 1 and features.get("games_away", 0) >= 1

    def predict_proba(self, match_details: dict) -> Dict[str, float]:
        sport = normalize_sport(match_details.get("sport_type") or "football")
        if sport not in self.models:
            # Fall back to the soccer model only if that is all we have.
            sport = "football" if "football" in self.models else next(iter(self.models))
        model = self.models[sport]
        n_classes = n_classes_for_sport(sport)
        X = self.features_for_match(match_details)
        probs = predict_proba_aligned(model, X, n_classes)[0]
        calibrator = self.calibrators.get(sport)
        if calibrator is not None:
            probs = calibrator.transform(probs.reshape(1, -1))[0]

        if sport_has_draw(sport) and n_classes == 3:
            home, draw, away = float(probs[0]), float(probs[1]), float(probs[2])
        else:
            home, away = float(probs[0]), float(probs[1])
            draw = 0.0
            total = home + away
            if total > 0:
                home /= total
                away /= total
        return {
            "home_win_probability": home,
            "draw_probability": draw,
            "away_win_probability": away,
        }


def default_predictor(db_path: Optional[str] = None) -> SportPredictor:
    if db_path is None:
        try:
            from betting_edge.config import DB_PATH

            db_path = DB_PATH
        except Exception:
            db_path = "betting_edge.db"
    return SportPredictor(db_path=db_path)
