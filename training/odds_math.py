"""De-vig, best-price, and odds-freshness helpers used by verification."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from training.constants import DEVIG_METHOD, odds_staleness_hours


def parse_decimal_odds(odds: Any) -> Optional[float]:
    """Convert a value to decimal odds. Invalid or non-positive prices return None."""
    if odds is None:
        return None
    try:
        value = float(odds)
    except (TypeError, ValueError):
        return None
    if value <= 1.0:
        return None
    return value


def implied_probability(odds: Any) -> Optional[float]:
    """Raw implied probability 1/odds with no margin removal."""
    price = parse_decimal_odds(odds)
    if price is None:
        return None
    return 1.0 / price


def _normalize(probs: Sequence[float]) -> List[float]:
    total = float(sum(probs))
    if total <= 0:
        n = len(probs)
        return [1.0 / n] * n if n else []
    return [p / total for p in probs]


def proportional_devig(odds_list: Sequence[Any]) -> Optional[List[float]]:
    """Remove the bookmaker margin by normalizing raw implied probabilities."""
    implied = []
    for odds in odds_list:
        prob = implied_probability(odds)
        if prob is None:
            return None
        implied.append(prob)
    if not implied:
        return None
    return _normalize(implied)


def shin_devig(odds_list: Sequence[Any], iterations: int = 60) -> Optional[List[float]]:
    """Shin (1993) de-vig. Falls back to proportional if the solve is unstable."""
    implied = []
    for odds in odds_list:
        prob = implied_probability(odds)
        if prob is None:
            return None
        implied.append(prob)
    n = len(implied)
    if n < 2:
        return None
    booksum = float(sum(implied))
    if booksum <= 1.0:
        return _normalize(implied)

    def shin_probs(z: float) -> List[float]:
        if z >= 1.0:
            z = 0.999999
        out = []
        for pi in implied:
            inner = z * z + 4.0 * (1.0 - z) * (pi * pi) / booksum
            out.append((inner ** 0.5 - z) / (2.0 * (1.0 - z)))
        return out

    lo, hi = 0.0, 0.4
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        total = sum(shin_probs(mid))
        if total > 1.0:
            lo = mid
        else:
            hi = mid
    probs = shin_probs(0.5 * (lo + hi))
    if any(p <= 0 or p >= 1 for p in probs):
        return proportional_devig(odds_list)
    return _normalize(probs)


def devig_odds(
    odds_list: Sequence[Any],
    method: Optional[str] = None,
) -> Optional[List[float]]:
    chosen = (method or DEVIG_METHOD or "proportional").strip().lower()
    if chosen == "shin":
        return shin_devig(odds_list)
    return proportional_devig(odds_list)


def fair_probabilities(
    home_odds: Any,
    away_odds: Any,
    draw_odds: Any = None,
    include_draw: bool = False,
    method: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """Return de-vigged home/away/(draw) probabilities.

    Missing draw odds are omitted rather than treated as 1/None.
    """
    result = {"home": None, "away": None, "draw": None}
    home = parse_decimal_odds(home_odds)
    away = parse_decimal_odds(away_odds)
    draw = parse_decimal_odds(draw_odds) if include_draw else None

    if home is None or away is None:
        return result

    if include_draw and draw is not None:
        fair = devig_odds([home, draw, away], method=method)
        if fair is None:
            return result
        result["home"], result["draw"], result["away"] = fair
        return result

    fair = devig_odds([home, away], method=method)
    if fair is None:
        return result
    result["home"], result["away"] = fair
    return result


def parse_timestamp(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                parsed = None
        if parsed is None:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def odds_are_fresh(
    last_updated: Any,
    now: Optional[datetime] = None,
    max_age_hours: Optional[float] = None,
) -> bool:
    """True when stored odds are newer than the staleness threshold."""
    parsed = parse_timestamp(last_updated)
    if parsed is None:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age_hours = (current - parsed).total_seconds() / 3600.0
    limit = odds_staleness_hours() if max_age_hours is None else float(max_age_hours)
    return 0 <= age_hours <= limit or age_hours < 0


def best_available_prices(
    rows: Iterable[Mapping[str, Any]],
    include_draw: bool = False,
) -> Dict[str, Optional[float]]:
    """Pick the highest decimal price for each outcome across bookmakers."""
    best = {"home_team_odds": None, "away_team_odds": None, "draw_odds": None}
    for row in rows:
        home = parse_decimal_odds(row.get("home_team_odds"))
        away = parse_decimal_odds(row.get("away_team_odds"))
        draw = parse_decimal_odds(row.get("draw_odds"))
        if home is not None and (best["home_team_odds"] is None or home > best["home_team_odds"]):
            best["home_team_odds"] = home
        if away is not None and (best["away_team_odds"] is None or away > best["away_team_odds"]):
            best["away_team_odds"] = away
        if include_draw and draw is not None and (best["draw_odds"] is None or draw > best["draw_odds"]):
            best["draw_odds"] = draw
    return best


def average_fair_probabilities(
    rows: Iterable[Mapping[str, Any]],
    include_draw: bool = False,
    method: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """Average per-book de-vigged probabilities. Incomplete books are skipped."""
    collected = {"home": [], "away": [], "draw": []}
    for row in rows:
        fair = fair_probabilities(
            row.get("home_team_odds"),
            row.get("away_team_odds"),
            row.get("draw_odds"),
            include_draw=include_draw,
            method=method,
        )
        if fair["home"] is None or fair["away"] is None:
            continue
        if include_draw and fair["draw"] is None:
            continue
        collected["home"].append(fair["home"])
        collected["away"].append(fair["away"])
        if include_draw:
            collected["draw"].append(fair["draw"])
    result = {"home": None, "away": None, "draw": None}
    if not collected["home"]:
        return result
    result["home"] = float(sum(collected["home"]) / len(collected["home"]))
    result["away"] = float(sum(collected["away"]) / len(collected["away"]))
    if include_draw and collected["draw"]:
        result["draw"] = float(sum(collected["draw"]) / len(collected["draw"]))
        total = result["home"] + result["away"] + result["draw"]
        if total > 0:
            result["home"] /= total
            result["away"] /= total
            result["draw"] /= total
    else:
        total = result["home"] + result["away"]
        if total > 0:
            result["home"] /= total
            result["away"] /= total
    return result


def extract_h2h_prices(
    event: Mapping[str, Any],
    home_name: str,
    away_name: str,
    home_normalized: str,
    away_normalized: str,
    normalize_fn,
) -> List[Dict[str, Optional[float]]]:
    """Extract complete h2h prices from every bookmaker on an Odds API event."""
    books: List[Dict[str, Optional[float]]] = []
    for bookmaker in event.get("bookmakers", []) or []:
        temp = {"home_team_odds": None, "draw_odds": None, "away_team_odds": None, "bookmaker": bookmaker.get("title")}
        for market in bookmaker.get("markets", []) or []:
            if market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes", []) or []:
                name = str(outcome.get("name", ""))
                price = parse_decimal_odds(outcome.get("price"))
                if price is None:
                    continue
                outcome_normalized = normalize_fn(name)
                lowered = name.lower()
                if (
                    outcome_normalized == home_normalized
                    or home_normalized in outcome_normalized
                    or outcome_normalized in home_normalized
                    or lowered == home_name.lower()
                ):
                    temp["home_team_odds"] = price
                elif (
                    outcome_normalized == away_normalized
                    or away_normalized in outcome_normalized
                    or outcome_normalized in away_normalized
                    or lowered == away_name.lower()
                ):
                    temp["away_team_odds"] = price
                elif lowered == "draw":
                    temp["draw_odds"] = price
        if temp["home_team_odds"] is not None and temp["away_team_odds"] is not None:
            books.append(temp)
    return books


def match_odds_event(
    events: Sequence[Mapping[str, Any]],
    home_team: str,
    away_team: str,
    normalize_fn,
) -> Optional[Mapping[str, Any]]:
    home_normalized = normalize_fn(home_team)
    away_normalized = normalize_fn(away_team)
    for event in events or []:
        event_home = normalize_fn(event.get("home_team", ""))
        event_away = normalize_fn(event.get("away_team", ""))
        home_match = (
            home_normalized == event_home
            or home_normalized in event_home
            or event_home in home_normalized
        )
        away_match = (
            away_normalized == event_away
            or away_normalized in event_away
            or event_away in away_normalized
        )
        if home_match and away_match:
            return event
    return None
