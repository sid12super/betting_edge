"""Leak-free pre-match features computed only from games before kickoff."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from training.constants import (
    ELO_HOME_ADV,
    ELO_K,
    ELO_START,
    FEATURE_COLUMNS,
    FORM_WINDOW,
    REST_DAYS_CAP,
    REST_DAYS_DEFAULT,
    normalize_sport,
    sport_has_draw,
)
from training.team_keys import team_key


def parse_match_datetime(value) -> Optional[pd.Timestamp]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


def outcome_label(home_score, away_score, sport_type: str) -> Optional[int]:
    if home_score is None or away_score is None:
        return None
    home_score = int(home_score)
    away_score = int(away_score)
    if sport_has_draw(sport_type):
        if home_score > away_score:
            return 0
        if home_score == away_score:
            return 1
        return 2
    if home_score == away_score:
        return None
    return 0 if home_score > away_score else 1


def _points_for_result(home_score: int, away_score: int, sport_type: str) -> Tuple[float, float]:
    if home_score > away_score:
        return (3.0, 0.0) if sport_has_draw(sport_type) else (1.0, 0.0)
    if home_score < away_score:
        return (0.0, 3.0) if sport_has_draw(sport_type) else (0.0, 1.0)
    return (1.0, 1.0) if sport_has_draw(sport_type) else (0.5, 0.5)


@dataclass
class TeamState:
    elo: float = ELO_START
    last_date: Optional[pd.Timestamp] = None
    games_played: int = 0
    recent_pts: Deque[float] = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    recent_gf: Deque[float] = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    recent_ga: Deque[float] = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    recent_wins: Deque[float] = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))


class FeatureStore:
    """Sequential feature builder. Call features_for_match before update_with_result."""

    def __init__(self, sport_type: str):
        self.sport_type = normalize_sport(sport_type)
        self.teams: Dict[str, TeamState] = defaultdict(TeamState)

    def _state(self, name: str) -> TeamState:
        return self.teams[team_key(name, self.sport_type)]

    def _rest_days(self, state: TeamState, match_date: pd.Timestamp) -> float:
        if state.last_date is None:
            return REST_DAYS_DEFAULT
        delta = (match_date - state.last_date).total_seconds() / 86400.0
        if delta < 0:
            return REST_DAYS_DEFAULT
        return float(min(delta, REST_DAYS_CAP))

    def _mean(self, values: Iterable[float], default: float = 0.0) -> float:
        values = list(values)
        if not values:
            return default
        return float(sum(values) / len(values))

    def features_for_match(
        self,
        home_team: str,
        away_team: str,
        match_date,
    ) -> Dict[str, float]:
        """Return pre-match features. Does not consume the current match result."""
        ts = parse_match_datetime(match_date) or pd.Timestamp(datetime.utcnow(), tz="UTC")
        home = self._state(home_team)
        away = self._state(away_team)
        rest_home = self._rest_days(home, ts)
        rest_away = self._rest_days(away, ts)
        features = {
            "elo_home": float(home.elo),
            "elo_away": float(away.elo),
            "elo_diff": float(home.elo - away.elo),
            "form_pts_home": self._mean(home.recent_pts),
            "form_pts_away": self._mean(away.recent_pts),
            "gf_home": self._mean(home.recent_gf),
            "ga_home": self._mean(home.recent_ga),
            "gf_away": self._mean(away.recent_gf),
            "ga_away": self._mean(away.recent_ga),
            "win_rate_home": self._mean(home.recent_wins),
            "win_rate_away": self._mean(away.recent_wins),
            "rest_home": rest_home,
            "rest_away": rest_away,
            "rest_diff": rest_home - rest_away,
            "games_home": float(home.games_played),
            "games_away": float(away.games_played),
            "home_adv": 1.0,
        }
        return features

    def update_with_result(
        self,
        home_team: str,
        away_team: str,
        home_score,
        away_score,
        match_date,
    ) -> None:
        if home_score is None or away_score is None:
            return
        ts = parse_match_datetime(match_date)
        if ts is None:
            return
        home_score = int(home_score)
        away_score = int(away_score)
        home = self._state(home_team)
        away = self._state(away_team)

        home_adv = ELO_HOME_ADV[self.sport_type]
        expected_home = 1.0 / (1.0 + 10 ** ((away.elo - (home.elo + home_adv)) / 400.0))
        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5
        k = ELO_K[self.sport_type]
        home.elo = home.elo + k * (actual_home - expected_home)
        away.elo = away.elo + k * ((1.0 - actual_home) - (1.0 - expected_home))

        home_pts, away_pts = _points_for_result(home_score, away_score, self.sport_type)
        home.recent_pts.append(home_pts)
        away.recent_pts.append(away_pts)
        home.recent_gf.append(float(home_score))
        home.recent_ga.append(float(away_score))
        away.recent_gf.append(float(away_score))
        away.recent_ga.append(float(home_score))
        home.recent_wins.append(1.0 if home_score > away_score else 0.0)
        away.recent_wins.append(1.0 if away_score > home_score else 0.0)
        home.games_played += 1
        away.games_played += 1
        home.last_date = ts
        away.last_date = ts

    def vector(self, features: Dict[str, float]) -> np.ndarray:
        return np.array([[features[col] for col in FEATURE_COLUMNS]], dtype=float)


def build_feature_frame(matches: pd.DataFrame, sport_type: str) -> pd.DataFrame:
    """Build a leak-free feature table. Each row uses only earlier matches."""
    sport = normalize_sport(sport_type)
    store = FeatureStore(sport)
    rows: List[Dict] = []
    ordered = matches.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    for rec in ordered.to_dict("records"):
        features = store.features_for_match(
            rec["home_team_name"],
            rec["away_team_name"],
            rec["match_date"],
        )
        label = outcome_label(rec.get("home_score"), rec.get("away_score"), sport)
        row = {
            "match_id": rec.get("match_id"),
            "match_date": rec.get("match_date"),
            "home_team_name": rec.get("home_team_name"),
            "away_team_name": rec.get("away_team_name"),
            "home_score": rec.get("home_score"),
            "away_score": rec.get("away_score"),
            "label": label,
            "sport_type": sport,
        }
        row.update(features)
        rows.append(row)
        store.update_with_result(
            rec["home_team_name"],
            rec["away_team_name"],
            rec.get("home_score"),
            rec.get("away_score"),
            rec["match_date"],
        )
    return pd.DataFrame(rows)


def replay_until(
    matches: pd.DataFrame,
    sport_type: str,
    before_date,
    exclude_match_id=None,
) -> FeatureStore:
    """Replay finished matches strictly before `before_date`."""
    sport = normalize_sport(sport_type)
    store = FeatureStore(sport)
    cutoff = parse_match_datetime(before_date)
    ordered = matches.sort_values(["match_date", "match_id"])
    for rec in ordered.to_dict("records"):
        if exclude_match_id is not None and rec.get("match_id") == exclude_match_id:
            continue
        ts = parse_match_datetime(rec.get("match_date"))
        if cutoff is not None and ts is not None and ts >= cutoff:
            continue
        store.update_with_result(
            rec["home_team_name"],
            rec["away_team_name"],
            rec.get("home_score"),
            rec.get("away_score"),
            rec["match_date"],
        )
    return store
