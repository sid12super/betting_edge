"""Pure UI helpers that can be unit-tested without a Streamlit runtime."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from betting_edge.config import (
    ODDS_TAB_SPORT_KEYS,
    VALUE_EDGE_LARGE_MIN,
    VALUE_EDGE_SMALL_MAX,
)
from security import safe_error_message

STAKE_FRACTION_MAP = {
    "SAFE_PICK": 0.5,
    "VALUE_BET": 0.35,
    "HIGH_RISK": 0.15,
    "EXPLANATION_ONLY": 0.0,
}

SCAN_EDGE_THRESHOLDS = {
    "5%+": 0.05,
    "10%+": 0.10,
    "15%+": 0.15,
}

PAST_MATCH_STATUSES = {"finished", "ft", "full-time", "match finished", "completed"}

SESSION_LOG_DIR = Path("session_logs")


def map_sport_to_odds_api(sport_type: str) -> str:
    return ODDS_TAB_SPORT_KEYS.get(sport_type, "soccer")


def ethics_status_label(status: str) -> str:
    return "Active" if status == "active" else "Disabled"


def ethics_allows_stake(ethics_output: Optional[Dict[str, Any]]) -> bool:
    """Fail closed: a stake is shown only when the ethics check explicitly passed."""
    return (ethics_output or {}).get("status") == "pass"


def suggested_stake(
    bet_budget: float,
    action_tag: str,
    ethics_output: Optional[Dict[str, Any]],
) -> float:
    fraction = STAKE_FRACTION_MAP.get(action_tag, 0.0) if ethics_allows_stake(ethics_output) else 0.0
    return round(float(bet_budget or 0) * fraction, 2)


def probability_class(probability: object) -> str:
    if isinstance(probability, float):
        return "pos" if probability >= 0.5 else ("warn" if probability >= 0.3 else "mute")
    return "mute"


def format_scan_bet_side(recommended_side: Optional[str]) -> str:
    rec = recommended_side or "None"
    if rec.lower() == "draw":
        return "Draw"
    if "_win" in rec:
        return rec.replace("_win", "")
    return rec


def format_marked_bet_side(recommended_side: Optional[str]) -> str:
    if recommended_side and recommended_side.lower() == "draw":
        return "🔄 Draw"
    if recommended_side and "_win" in recommended_side:
        return f"✓ {recommended_side.replace('_win', '')}"
    return recommended_side


def scan_edge_style(raw_edge: float) -> Tuple[str, str]:
    if raw_edge >= VALUE_EDGE_LARGE_MIN:
        return (
            "linear-gradient(135deg,#00C853 0%,#1B5E20 100%)",
            '<span class="ctag ctag-safe">HIGH EDGE</span>',
        )
    if raw_edge >= VALUE_EDGE_SMALL_MAX:
        return (
            "linear-gradient(135deg,#FFB300 0%,#E65100 100%)",
            '<span class="ctag ctag-value">MED EDGE</span>',
        )
    return (
        "linear-gradient(135deg,#455A64 0%,#263238 100%)",
        '<span class="ctag ctag-neutral">LOW EDGE</span>',
    )


INSUFFICIENT_HISTORY_SCAN_MESSAGE = (
    "Not enough finished matches before kickoff to rate both teams. No bet is suggested."
)


def scan_card_view(
    prediction: Dict[str, Any],
    verification: Dict[str, Any],
    raw_edge: float,
) -> Dict[str, Any]:
    """Display fields for one Scan Mode card, including the cold-start state."""
    if (prediction or {}).get("status") == "insufficient_history":
        return {
            "insufficient_history": True,
            "winner": "Not enough history",
            "confidence": "Low",
            "bet_side": "None",
            "edge_display": "N/A",
            "edge_cls": "mute",
            "gradient": "linear-gradient(135deg,#455A64 0%,#263238 100%)",
            "edge_tag": '<span class="ctag ctag-neutral">NOT ENOUGH HISTORY</span>',
            "home_prob": None,
            "draw_prob": None,
            "away_prob": None,
            "message": (prediction or {}).get("message") or INSUFFICIENT_HISTORY_SCAN_MESSAGE,
        }

    rec_display = format_scan_bet_side((verification or {}).get("recommended_bet_side") or "None")
    gradient, edge_tag = scan_edge_style(raw_edge)
    edge_display = f"{raw_edge:.2%}" if raw_edge != 0.0 else "N/A"
    edge_cls = "pos" if raw_edge > 0 else ("neg" if raw_edge < 0 else "mute")
    return {
        "insufficient_history": False,
        "winner": (prediction or {}).get("predicted_winner_model", "N/A"),
        "confidence": (verification or {}).get("confidence", "--"),
        "bet_side": rec_display,
        "edge_display": edge_display,
        "edge_cls": edge_cls,
        "gradient": gradient,
        "edge_tag": edge_tag,
        "home_prob": (prediction or {}).get("home_win_probability", 0.0),
        "draw_prob": (prediction or {}).get("draw_probability", 0.0),
        "away_prob": (prediction or {}).get("away_win_probability", 0.0),
        "message": "",
    }


def filter_scan_results(
    results: Sequence[Dict[str, Any]],
    positive_only: bool,
    min_edge_label: str,
) -> List[Dict[str, Any]]:
    filtered = list(results)
    if positive_only:
        filtered = [row for row in filtered if row["raw_edge"] > 0]
    threshold = SCAN_EDGE_THRESHOLDS.get(min_edge_label)
    if threshold is not None:
        filtered = [row for row in filtered if row["raw_edge"] >= threshold]
    return filtered


def scan_row_to_match(row: Any) -> Dict[str, Any]:
    return {
        "fixture": {
            "id": int(row["match_id"]) if pd.notna(row["match_id"]) else 0,
            "date": str(row["match_date"]),
            "status": str(row["status"]),
        },
        "league": {
            "name": str(row["league_name"]),
            "season": int(row["season"]) if pd.notna(row["season"]) else 2025,
        },
        "teams": {
            "home": {
                "id": int(row["home_team_id"]) if pd.notna(row["home_team_id"]) else 0,
                "name": str(row["home_team_name"]),
            },
            "away": {
                "id": int(row["away_team_id"]) if pd.notna(row["away_team_id"]) else 0,
                "name": str(row["away_team_name"]),
            },
        },
        "goals": {"home": None, "away": None},
        "score": {"fulltime": {"home": None, "away": None}},
        "sport_type": "football",
    }


def is_past_match(match: Optional[Dict[str, Any]]) -> bool:
    status = ((match or {}).get("fixture", {}).get("status") or "").lower()
    return status in PAST_MATCH_STATUSES


def match_option_label(match: Dict[str, Any]) -> str:
    return (
        f"{match['teams']['home']['name']} vs {match['teams']['away']['name']} "
        f"on {match['fixture']['date'][:10]} (ID: {match['fixture']['id']})"
    )


def session_log_path(session_id: str, log_dir: Path = SESSION_LOG_DIR) -> Path:
    return log_dir / f"session_{session_id}.json"


def load_session_entries(log_dir: Path = SESSION_LOG_DIR) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not log_dir.exists():
        return entries
    for log_file in sorted(log_dir.glob("session_*.json")):
        try:
            with open(log_file) as handle:
                raw = json.load(handle)
            if isinstance(raw, list):
                entries.extend(raw)
            elif isinstance(raw, dict):
                entries.append(raw)
        except Exception:
            pass
    return entries


def append_session_log(
    session_id: str,
    user_context: Dict[str, Any],
    deep_analysis_results: Dict[str, Any],
    log_dir: Path = SESSION_LOG_DIR,
) -> None:
    log_dir.mkdir(exist_ok=True)
    log_path = session_log_path(session_id, log_dir)
    existing_entries: List[Any] = []
    if log_path.exists():
        try:
            with open(log_path, "r") as handle:
                existing_entries = json.load(handle)
            if not isinstance(existing_entries, list):
                existing_entries = [existing_entries]
        except Exception:
            existing_entries = []

    existing_entries.append(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "user_context": user_context,
            "behavior_user_profile": deep_analysis_results.get("behavior_user_profile"),
            "behavior_bucket": deep_analysis_results.get("behavior_bucket"),
            "analysis": deep_analysis_results,
        }
    )
    with open(log_path, "w") as handle:
        json.dump(existing_entries, handle, indent=2, default=str)


def summarize_session_entries(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(entries)
    edges = []
    for entry in entries:
        try:
            edges.append(float(entry.get("analysis", {}).get("verification", {}).get("raw_value_edge")))
        except (TypeError, ValueError):
            pass
    avg_edge = sum(edges) / len(edges) if edges else None

    ethics_list = [entry.get("analysis", {}).get("ethics", {}).get("status") for entry in entries]
    pass_rate = sum(1 for status in ethics_list if status == "pass") / len(ethics_list) if ethics_list else 0

    teams: List[str] = []
    for entry in entries:
        match = (entry.get("analysis") or {}).get("match") or {}
        home = (match.get("teams") or {}).get("home", {}).get("name")
        away = (match.get("teams") or {}).get("away", {}).get("name")
        if home and home not in ("None", ""):
            teams.append(home)
        if away and away not in ("None", ""):
            teams.append(away)
    top_team = Counter(teams).most_common(1)[0][0] if teams else "N/A"

    buckets: List[str] = []
    for entry in entries:
        bucket = entry.get("behavior_bucket") or (entry.get("analysis") or {}).get("action", {}).get("bucket_label")
        if bucket:
            buckets.append(str(bucket))
    top_bucket = Counter(buckets).most_common(1)[0][0] if buckets else "N/A"
    top_bucket_short = top_bucket.split("(")[0].strip() if top_bucket != "N/A" else "N/A"

    league_counts = Counter(
        ((entry.get("analysis") or {}).get("match") or {}).get("league", {}).get("name") or "Unknown"
        for entry in entries
    )

    return {
        "total": total,
        "avg_edge": avg_edge,
        "pass_rate": pass_rate,
        "top_team": top_team,
        "top_bucket_short": top_bucket_short,
        "buckets": buckets,
        "league_counts": league_counts,
    }


def team_form_counts(recent: Iterable[Dict[str, Any]], team_id: int) -> Dict[str, Any]:
    recent_list = list(recent)
    wins = sum(
        1
        for match in recent_list
        if (match["home_team_id"] == team_id and match["home_score"] > match["away_score"])
        or (match["away_team_id"] == team_id and match["away_score"] > match["home_score"])
    )
    draws = sum(
        1
        for match in recent_list
        if (match["home_team_id"] == team_id or match["away_team_id"] == team_id)
        and match["home_score"] == match["away_score"]
    )
    losses = len(recent_list) - wins - draws
    win_rate = wins / len(recent_list) if recent_list else 0.0
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": win_rate,
        "played": len(recent_list),
    }


def build_odds_dataframe(odds_data, error_handler=None) -> pd.DataFrame:
    if not odds_data:
        return pd.DataFrame()

    rows = []
    for event in odds_data:
        try:
            home = event.get("home_team", "")
            away = event.get("away_team", "")
            league = event.get("sport_title", event.get("sport_key", ""))
            commence = event.get("commence_time", "")
            try:
                parsed = datetime.fromisoformat(commence.replace("Z", "+00:00"))
                date_str = parsed.strftime("%Y-%m-%d %H:%M")
            except Exception:
                date_str = commence

            bookmakers = event.get("bookmakers", [])
            if not bookmakers:
                continue

            home_odds = draw_odds = away_odds = None
            bookmaker_name = "N/A"

            for bookmaker in bookmakers:
                bookmaker_name = bookmaker.get("title") or bookmaker.get("key", "Unknown Bookmaker")
                for market in bookmaker.get("markets", []):
                    if market.get("key") == "h2h":
                        for outcome in market.get("outcomes", []):
                            name = outcome.get("name", "")
                            price = outcome.get("price", None)
                            if name == home:
                                home_odds = price
                            elif name == away:
                                away_odds = price
                            elif name.lower() == "draw":
                                draw_odds = price
                        if home_odds is not None and away_odds is not None:
                            break
                if home_odds is not None and away_odds is not None:
                    break

            rows.append(
                {
                    "Date/Time": date_str,
                    "League": league,
                    "Home Team": home,
                    "Away Team": away,
                    "Bookmaker": bookmaker_name,
                    "Home Odds": home_odds,
                    "Draw Odds": draw_odds,
                    "Away Odds": away_odds,
                }
            )
        except Exception as exc:
            message = safe_error_message(exc, "Could not process one odds event.")
            if error_handler is not None:
                error_handler(message)
            continue

    return pd.DataFrame(rows)
