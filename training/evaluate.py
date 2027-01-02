"""Time-based walk-forward evaluation against legacy and market baselines."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from training.calibration import choose_calibrator
from training.constants import (
    FEATURE_COLUMNS,
    SOCCER_CLASS_NAMES,
    TWO_WAY_CLASS_NAMES,
    XGBOOST_PARAMS,
    normalize_sport,
    sport_has_draw,
)
from training.features import build_feature_frame
from training.metrics import base_rate_probabilities, summarize_predictions
from training.odds_math import fair_probabilities


def n_classes_for_sport(sport_type: str) -> int:
    return 3 if sport_has_draw(sport_type) else 2


def class_names_for_sport(sport_type: str) -> List[str]:
    return list(SOCCER_CLASS_NAMES if sport_has_draw(sport_type) else TWO_WAY_CLASS_NAMES)


def make_model(sport_type: str) -> XGBClassifier:
    n_classes = n_classes_for_sport(sport_type)
    params = dict(XGBOOST_PARAMS)
    if n_classes == 2:
        params.update({"objective": "binary:logistic", "eval_metric": "logloss"})
    else:
        params.update({"objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss"})
    return XGBClassifier(**params)


def predict_proba_aligned(model: XGBClassifier, X: np.ndarray, n_classes: int) -> np.ndarray:
    raw = model.predict_proba(X)
    raw = np.asarray(raw, dtype=float)
    if n_classes == 2:
        if raw.ndim == 1:
            raw = np.column_stack([1.0 - raw, raw])
        elif raw.shape[1] == 1:
            raw = np.column_stack([1.0 - raw[:, 0], raw[:, 0]])
    return raw


def _month_key(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.strftime("%Y-%m")


def walk_forward_splits(feature_df: pd.DataFrame, burn_in: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    df = feature_df.dropna(subset=["label"]).reset_index(drop=True)
    months = _month_key(df["match_date"])
    unique_months = list(dict.fromkeys(months.tolist()))
    splits = []
    for month in unique_months:
        test_idx = np.where(months == month)[0]
        train_idx = np.where(months < month)[0]
        if len(train_idx) < burn_in or len(test_idx) == 0:
            continue
        splits.append((train_idx, test_idx))
    return splits


def _legacy_predict_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Reproduce the old team-id 3-class model on a walk-forward fold."""
    home_enc = LabelEncoder()
    away_enc = LabelEncoder()
    home_enc.fit(train_df["home_team_name"].astype(str))
    away_enc.fit(train_df["away_team_name"].astype(str))

    def encode(encoder: LabelEncoder, values: pd.Series) -> np.ndarray:
        known = set(encoder.classes_)
        out = []
        for value in values.astype(str):
            if value in known:
                out.append(int(encoder.transform([value])[0]))
            else:
                out.append(-1)
        return np.asarray(out, dtype=float)

    X_train = np.column_stack(
        [
            encode(home_enc, train_df["home_team_name"]),
            encode(away_enc, train_df["away_team_name"]),
        ]
    )
    X_test = np.column_stack(
        [
            encode(home_enc, test_df["home_team_name"]),
            encode(away_enc, test_df["away_team_name"]),
        ]
    )

    def legacy_label(row) -> int:
        if row["home_score"] > row["away_score"]:
            return 0
        if row["home_score"] < row["away_score"]:
            return 1
        return 2

    y_train = train_df.apply(legacy_label, axis=1).to_numpy()
    model = XGBClassifier(
        n_estimators=80,
        learning_rate=0.06,
        max_depth=5,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_jobs=2,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return np.asarray(model.predict_proba(X_test), dtype=float)


def _legacy_to_sport_probs(legacy_probs: np.ndarray, sport_type: str) -> np.ndarray:
    """Map old [home, away, draw] probabilities onto the sport's outcome space."""
    home = legacy_probs[:, 0]
    away = legacy_probs[:, 1]
    draw = legacy_probs[:, 2]
    if sport_has_draw(sport_type):
        stacked = np.column_stack([home, draw, away])
    else:
        stacked = np.column_stack([home, away])
    stacked = np.clip(stacked, 1e-6, 1.0)
    stacked = stacked / stacked.sum(axis=1, keepdims=True)
    return stacked


def _bookmaker_probs_for_matches(
    match_ids: pd.Series,
    odds_df: Optional[pd.DataFrame],
    sport_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    n_classes = n_classes_for_sport(sport_type)
    probs = np.full((len(match_ids), n_classes), np.nan)
    mask = np.zeros(len(match_ids), dtype=bool)
    if odds_df is None or odds_df.empty:
        return probs, mask

    preferred = ["MarketAvg", "Pinnacle", "Bet365", "MarketMax"]
    odds = odds_df.copy()
    odds["bookmaker"] = odds["bookmaker"].astype(str)
    grouped = {match_id: group for match_id, group in odds.groupby("match_id")}
    for i, match_id in enumerate(match_ids.tolist()):
        rows = grouped.get(match_id)
        if rows is None or rows.empty:
            continue
        chosen = None
        for book in preferred:
            subset = rows[rows["bookmaker"] == book]
            if not subset.empty:
                chosen = subset.iloc[0]
                break
        if chosen is None:
            chosen = rows.iloc[0]
        fair = fair_probabilities(
            chosen.get("home_team_odds"),
            chosen.get("away_team_odds"),
            chosen.get("draw_odds"),
            include_draw=sport_has_draw(sport_type),
        )
        if fair["home"] is None or fair["away"] is None:
            continue
        if sport_has_draw(sport_type):
            if fair["draw"] is None:
                continue
            probs[i] = [fair["home"], fair["draw"], fair["away"]]
        else:
            probs[i] = [fair["home"], fair["away"]]
        mask[i] = True
    return probs, mask


def evaluate_sport(
    matches: pd.DataFrame,
    sport_type: str,
    odds_df: Optional[pd.DataFrame] = None,
    burn_in: Optional[int] = None,
) -> Dict:
    sport = normalize_sport(sport_type)
    n_classes = n_classes_for_sport(sport)
    feature_df = build_feature_frame(matches, sport)
    feature_df = feature_df.dropna(subset=["label"]).reset_index(drop=True)
    if burn_in is None:
        burn_in = 200 if sport == "football" else 150

    splits = walk_forward_splits(feature_df, burn_in=burn_in)
    y_all: List[int] = []
    model_all: List[np.ndarray] = []
    legacy_all: List[np.ndarray] = []
    base_all: List[np.ndarray] = []
    book_all: List[np.ndarray] = []
    book_y: List[int] = []
    match_ids: List = []

    for train_idx, test_idx in splits:
        train_df = feature_df.iloc[train_idx]
        test_df = feature_df.iloc[test_idx]
        X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_train = train_df["label"].astype(int).to_numpy()
        X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_test = test_df["label"].astype(int).to_numpy()

        model = make_model(sport)
        model.fit(X_train, y_train)
        model_probs = predict_proba_aligned(model, X_test, n_classes)

        legacy_probs = _legacy_to_sport_probs(_legacy_predict_fold(train_df, test_df), sport)
        base_probs = base_rate_probabilities(y_train, n_classes, len(test_df))
        book_probs, book_mask = _bookmaker_probs_for_matches(test_df["match_id"], odds_df, sport)

        y_all.extend(y_test.tolist())
        model_all.append(model_probs)
        legacy_all.append(legacy_probs)
        base_all.append(base_probs)
        match_ids.extend(test_df["match_id"].tolist())
        if book_mask.any():
            book_all.append(book_probs[book_mask])
            book_y.extend(y_test[book_mask].tolist())

    if not y_all:
        return {
            "sport_type": sport,
            "n_matches": int(len(feature_df)),
            "n_eval": 0,
            "error": "Not enough history for walk-forward evaluation.",
        }

    y = np.asarray(y_all, dtype=int)
    model_probs = np.vstack(model_all)
    legacy_probs = np.vstack(legacy_all)
    base_probs = np.vstack(base_all)

    result = {
        "sport_type": sport,
        "n_matches": int(len(feature_df)),
        "n_eval": int(len(y)),
        "n_classes": n_classes,
        "class_names": class_names_for_sport(sport),
        "model": summarize_predictions(y, model_probs, n_classes),
        "legacy_team_ids": summarize_predictions(y, legacy_probs, n_classes),
        "base_rate": summarize_predictions(y, base_probs, n_classes),
        "bookmaker": None,
        "calibration": None,
    }

    if book_all:
        book_probs = np.vstack(book_all)
        book_labels = np.asarray(book_y, dtype=int)
        result["bookmaker"] = summarize_predictions(book_labels, book_probs, n_classes)
        result["bookmaker"]["coverage"] = int(len(book_labels))

    # Honest calibration check: fit on the first half of walk-forward predictions,
    # score on the second half.
    split = len(y) // 2
    if split >= 40 and len(y) - split >= 40:
        raw_second = summarize_predictions(y[split:], model_probs[split:], n_classes)
        calibrator = choose_calibrator(
            model_probs[:split],
            y[:split],
            summarize_predictions(y[:split], model_probs[:split], n_classes)["log_loss"],
        )
        calib_report = {
            "raw_second_half": raw_second,
            "method": None,
            "calibrated_second_half": None,
            "used_in_production": False,
        }
        if calibrator is not None:
            calibrated = calibrator.transform(model_probs[split:])
            calib_report["method"] = calibrator.method
            calib_report["calibrated_second_half"] = summarize_predictions(
                y[split:], calibrated, n_classes
            )
            calib_report["used_in_production"] = (
                calib_report["calibrated_second_half"]["log_loss"] + 1e-4 < raw_second["log_loss"]
            )
        result["calibration"] = calib_report

    result["predictions"] = {
        "labels": y,
        "model_probs": model_probs,
    }
    return result
