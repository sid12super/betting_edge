"""Claude recommendation agent."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from betting_edge.agents.llm import complete_text
from betting_edge.agents.schemas import RecommendationResult
from betting_edge.config import (
    format_value_edge_percent,
    sport_has_draw,
    value_edge_size_label,
    VALUE_EDGE_SMALL_MAX,
)

CompleteFn = Callable[..., str]

RESPONSIBLE_CLOSE = "Only bet what you can afford to lose."

PROMPT_TEMPLATE = """You are a sports betting analyst. Provide a brief, tailored recommendation (120 words max).

MATCH: {home_team_name} vs {away_team_name} ({match_date}, {sport_type})
Status: {match_status} | {score_line_if_available}
Historic match (past result): {is_historical}

PROBABILITIES & EDGE:
Model: {predicted_winner_model} ({home_win_probability:.1%} H | {draw_probability:.1%} D | {away_win_probability:.1%} A)
Value edge: {value_edge_percent} ({value_edge_size} edge) | Confidence: {confidence_level}
Safest bet: {safest_bet_side} ({safest_probability:.1%}) | Strategy: {recommendation_strategy}
YOUR BET: {recommended_bet_side}

USER PROFILE: {user_risk_tolerance} risk. Follow the {recommendation_strategy} strategy chosen for this profile.
BEHAVIOR BUCKET: {behavior_action} (risk factor {behavior_risk_factor:.1f}/1.0)
{profile_disagreement_note}

STAKE RULE: {stake_rule_instruction}

INSTRUCTIONS:
1. If is_historical={is_historical} (True), NO BET—explain models only.
2. If behavior_action=EXPLANATION_ONLY or strategy=EXPLANATION_ONLY, describe numbers only and say no stake.
3. State the value edge exactly as {value_edge_percent} and call its size "{value_edge_size}". Do not invent a different size label.
4. Recommend {recommended_bet_side} using {recommendation_strategy} strategy. Do not say the profile prefers a different strategy.
5. {profile_disagreement_instruction}
6. Follow the STAKE RULE exactly. Do not upgrade a lean, minimum stake, or no-stake call into a full recommendation.
7. End: "{responsible_close}"

OUTPUT: Single paragraph with (1) match setup, (2) bet recommendation + strategy, (3) risk consideration, (4) responsible reminder."""


def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "dict"):
        return value.dict()
    return dict(value)


def normalize_risk_tolerance(value: Optional[str]) -> Optional[str]:
    text = str(value or "").strip().lower()
    if text in {"low", "medium", "high"}:
        return text.title()
    return None


def profile_from_behavior(
    behavior_output: Any,
    user_risk_tolerance: Optional[str] = None,
) -> Optional[str]:
    explicit = normalize_risk_tolerance(user_risk_tolerance)
    if explicit:
        return explicit
    payload = _as_dict(behavior_output) if not isinstance(behavior_output, str) else {}
    explicit = normalize_risk_tolerance(payload.get("user_risk_tolerance") or payload.get("risk_tolerance"))
    if explicit:
        return explicit
    profile = payload.get("user_profile") or {}
    try:
        score = float(profile.get("risk_score"))
    except (TypeError, ValueError):
        return None
    if score <= 0.3:
        return "Low"
    if score >= 0.7:
        return "High"
    return "Medium"


def bucket_strategy(behavior_action: str, risk_factor: float) -> str:
    if behavior_action in {"SAFE_PICK", "EXPLANATION_ONLY", "neutral_analysis"}:
        return "SAFE" if behavior_action != "EXPLANATION_ONLY" else "EXPLANATION_ONLY"
    if behavior_action == "HIGH_RISK" or risk_factor > 0.67:
        return "VALUE"
    if behavior_action == "VALUE_BET" and risk_factor > 0.5:
        return "VALUE"
    return "SAFE"


def strategy_for_profile(profile: Optional[str], behavior_action: str, risk_factor: float) -> str:
    """Pick SAFE/VALUE from the user's risk profile when it is known."""
    if behavior_action == "EXPLANATION_ONLY":
        return "EXPLANATION_ONLY"
    if profile == "Low":
        return "SAFE"
    if profile == "High":
        return "VALUE"
    return bucket_strategy(behavior_action, risk_factor)


def profile_disagreement_note(
    profile: Optional[str],
    behavior_action: str,
    chosen_strategy: str,
    risk_factor: float = 0.5,
) -> str:
    bucket = bucket_strategy(behavior_action, risk_factor)
    if not profile or chosen_strategy == "EXPLANATION_ONLY":
        return ""
    if bucket == chosen_strategy or bucket == "EXPLANATION_ONLY":
        return ""
    return (
        f"The behavior model suggested a {bucket} approach, but the {profile} risk "
        f"profile uses the {chosen_strategy} strategy."
    )


def stake_rule_for_confidence(
    confidence: str,
    raw_edge: float,
    recommended_bet_side: str,
    strategy: str,
) -> Dict[str, str]:
    """Deterministic lean / no-stake / minimum-stake rule for Low confidence."""
    if strategy == "EXPLANATION_ONLY" or recommended_bet_side in {"", "None", None}:
        return {
            "code": "no-stake",
            "instruction": "Say there is no stake and do not recommend a bet.",
            "sentence": "No stake — this is explanation only.",
        }
    if str(confidence or "").strip().lower() != "low":
        return {
            "code": "standard",
            "instruction": "Keep stake language consistent with the chosen strategy.",
            "sentence": "",
        }
    if float(raw_edge or 0.0) < VALUE_EDGE_SMALL_MAX:
        return {
            "code": "no-stake",
            "instruction": "Confidence is Low and the edge is small. Say no-stake / pass. Do not recommend a full bet.",
            "sentence": "Confidence is Low and the edge is small, so this is a no-stake pass.",
        }
    return {
        "code": "lean-minimum",
        "instruction": (
            "Confidence is Low. Call this a lean and a minimum stake only. "
            "Do not present it as a full or high-conviction bet."
        ),
        "sentence": "Confidence is Low, so treat this as a lean with a minimum stake only.",
    }


def build_recommendation_prompt(prompt_inputs: Dict[str, Any]) -> str:
    payload = dict(prompt_inputs)
    payload.setdefault("responsible_close", RESPONSIBLE_CLOSE)
    payload.setdefault("profile_disagreement_note", "")
    payload.setdefault(
        "profile_disagreement_instruction",
        "If a profile/bucket disagreement note is present, include that explanation once in plain terms.",
    )
    payload.setdefault("stake_rule_instruction", "Keep stake language consistent with the chosen strategy.")
    payload.setdefault("user_risk_tolerance", "Medium")
    payload.setdefault("value_edge_percent", format_value_edge_percent(payload.get("raw_value_edge", 0.0)))
    payload.setdefault("value_edge_size", value_edge_size_label(payload.get("raw_value_edge", 0.0)))
    return PROMPT_TEMPLATE.format(**payload)


def finalize_recommendation_text(text: str, decision: Dict[str, Any]) -> str:
    """Force edge, strategy, profile, and Low-confidence stake language to stay consistent."""
    body = (text or "").strip()
    required_bits = [
        decision.get("value_edge_percent") or "",
        f"{decision.get('value_edge_size')} edge" if decision.get("value_edge_size") else "",
        str(decision.get("recommendation_strategy") or ""),
    ]
    stake_sentence = (decision.get("stake_rule") or {}).get("sentence") or ""
    disagreement = decision.get("profile_disagreement_note") or ""
    missing = [bit for bit in required_bits if bit and bit.lower() not in body.lower()]
    if stake_sentence and stake_sentence.lower() not in body.lower():
        # Accept shorter required tokens for the Low-confidence rule.
        code = (decision.get("stake_rule") or {}).get("code")
        lowered = body.lower()
        if code == "no-stake" and ("no stake" in lowered or "no-stake" in lowered or "pass" in lowered):
            pass
        elif code == "lean-minimum" and "lean" in lowered and ("minimum" in lowered or "min stake" in lowered):
            pass
        elif code == "standard":
            pass
        else:
            missing.append(stake_sentence)
    if disagreement and disagreement.lower() not in body.lower():
        missing.append(disagreement)

    closer_needed = RESPONSIBLE_CLOSE.lower() not in body.lower()
    additions = [bit for bit in missing if bit]
    if closer_needed:
        additions.append(RESPONSIBLE_CLOSE)
    if not additions:
        return body
    suffix = " ".join(additions)
    if not body:
        return suffix
    if body.endswith(RESPONSIBLE_CLOSE) and closer_needed is False:
        return f"{body[:-len(RESPONSIBLE_CLOSE)].rstrip()} {suffix} {RESPONSIBLE_CLOSE}".strip()
    return f"{body} {suffix}".strip()


class RecommendationAgent:
    """Write a short recommendation from prediction, verification, and behavior."""

    def __init__(self, complete_fn: Optional[CompleteFn] = None):
        self._complete_fn = complete_fn or complete_text
        self.prompt_template = PROMPT_TEMPLATE

    def recommend(
        self,
        match: Dict[str, Any],
        prediction_output: Any,
        verification_output: Any,
        behavior_output: Any,
        user_risk_tolerance: Optional[str] = None,
    ) -> RecommendationResult:
        match_details = match or {}
        prediction_output = _as_dict(prediction_output)
        verification_output = _as_dict(verification_output)
        behavior_output_raw = behavior_output

        fixture_status_info = match_details.get("fixture", {})
        match_status = fixture_status_info.get("status", "N/A")

        home_score_info = match_details.get("goals", {})
        home_score = home_score_info.get("home")
        away_score = home_score_info.get("away")

        if (
            match_status
            and str(match_status).lower() in ["finished", "ft", "full-time", "match finished", "completed"]
            and home_score is not None
            and away_score is not None
        ):
            home_team_name_score = match_details.get("teams", {}).get("home", {}).get("name", "Home Team")
            away_team_name_score = match_details.get("teams", {}).get("away", {}).get("name", "Away Team")
            score_line = f"Final Score: {home_team_name_score} {home_score} - {away_score} {away_team_name_score}"
        elif match_status and str(match_status).lower() not in ["not started", "tba", "scheduled"]:
            score_line = f"Match Status: {str(match_status).replace('_', ' ').title()}"
        else:
            score_line = "Match not yet started."

        status_lower = (str(match_status) if match_status else "").lower()
        is_historical = status_lower in [
            "finished",
            "ft",
            "full-time",
            "match finished",
            "completed",
            "postponed",
        ]

        behavior_action = "neutral_analysis"
        behavior_risk_factor = 0.5
        if isinstance(behavior_output_raw, dict):
            behavior_action = (
                behavior_output_raw.get("action")
                or behavior_output_raw.get("bucket")
                or "neutral_analysis"
            )
            behavior_risk_factor = behavior_output_raw.get("risk_factor", 0.5)
        elif hasattr(behavior_output_raw, "action"):
            behavior_action = behavior_output_raw.action or "neutral_analysis"
            behavior_risk_factor = getattr(behavior_output_raw, "risk_factor", 0.5)
        elif isinstance(behavior_output_raw, str):
            behavior_action = behavior_output_raw

        raw_edge_val = verification_output.get("raw_value_edge", 0.0)
        raw_edge_numeric = (
            0.0 if (isinstance(raw_edge_val, str) and raw_edge_val == "--") else float(raw_edge_val or 0.0)
        )

        home_prob = prediction_output.get("home_win_probability", 0.0)
        draw_prob = prediction_output.get("draw_probability", 0.0)
        away_prob = prediction_output.get("away_win_probability", 0.0)

        home_team_name = match_details.get("teams", {}).get("home", {}).get("name", "Home")
        away_team_name = match_details.get("teams", {}).get("away", {}).get("name", "Away")
        sport_type = match_details.get("sport_type", "football")

        outcomes_with_prob = [
            (f"{home_team_name}_win", home_prob),
            (f"{away_team_name}_win", away_prob),
        ]
        if sport_has_draw(sport_type) and draw_prob > 0:
            outcomes_with_prob.append(("Draw", draw_prob))

        safest_bet_side = max(outcomes_with_prob, key=lambda x: x[1])[0]
        safest_prob = max(outcomes_with_prob, key=lambda x: x[1])[1]

        value_bet_side = verification_output.get("recommended_bet_side", "None")
        risk_factor = behavior_risk_factor
        prediction_status = prediction_output.get("status")
        profile = profile_from_behavior(behavior_output_raw, user_risk_tolerance)

        if prediction_status in {"insufficient_history", "error"} or is_historical:
            recommended_bet_side_final = "None"
            recommendation_strategy = "EXPLANATION_ONLY"
            safest_bet_side = "EXPLANATION_ONLY"
            safest_prob = 0.0
        else:
            recommendation_strategy = strategy_for_profile(profile, str(behavior_action), float(risk_factor or 0.5))
            if recommendation_strategy == "VALUE":
                recommended_bet_side_final = value_bet_side
            elif recommendation_strategy == "EXPLANATION_ONLY":
                recommended_bet_side_final = "None"
            else:
                recommended_bet_side_final = safest_bet_side

        disagreement = profile_disagreement_note(
            profile,
            str(behavior_action),
            recommendation_strategy,
            float(risk_factor or 0.5),
        )
        stake_rule = stake_rule_for_confidence(
            str(verification_output.get("confidence", "Low")),
            raw_edge_numeric,
            recommended_bet_side_final,
            recommendation_strategy,
        )
        if stake_rule["code"] == "no-stake" and recommendation_strategy != "EXPLANATION_ONLY":
            # Keep the labeled strategy, but the text must not present a stake.
            pass

        match_date = str(match_details.get("fixture", {}).get("date", "N/A") or "N/A")
        value_edge_percent = format_value_edge_percent(raw_edge_numeric)
        value_edge_size = value_edge_size_label(raw_edge_numeric)
        prompt_inputs = {
            "home_team_name": home_team_name,
            "away_team_name": away_team_name,
            "match_date": match_date[:10],
            "sport_type": sport_type,
            "match_status": match_status,
            "score_line_if_available": score_line,
            "is_historical": is_historical,
            "predicted_winner_model": prediction_output.get("predicted_winner_model", "N/A"),
            "home_win_probability": home_prob,
            "draw_probability": draw_prob,
            "away_win_probability": away_prob,
            "raw_value_edge": raw_edge_numeric,
            "value_edge_percent": value_edge_percent,
            "value_edge_size": value_edge_size,
            "value_edge_rating": verification_output.get("value_edge", "None"),
            "recommended_bet_side": recommended_bet_side_final,
            "safest_bet_side": safest_bet_side,
            "safest_probability": safest_prob,
            "recommendation_strategy": recommendation_strategy,
            "confidence_level": verification_output.get("confidence", "Low"),
            "behavior_action": behavior_action,
            "behavior_risk_factor": behavior_risk_factor,
            "user_risk_tolerance": profile or "Medium",
            "profile_disagreement_note": disagreement,
            "profile_disagreement_instruction": (
                "Include the profile/bucket disagreement note once in plain terms."
                if disagreement
                else "Do not invent a profile leaning that differs from the chosen strategy."
            ),
            "stake_rule_instruction": stake_rule["instruction"],
            "responsible_close": RESPONSIBLE_CLOSE,
        }

        raw_text = self._complete_fn(
            system="You write concise, responsible sports-betting analysis.",
            user=build_recommendation_prompt(prompt_inputs),
            max_tokens=1024,
            effort="low",
        )
        recommendation_text = finalize_recommendation_text(
            raw_text,
            {
                "value_edge_percent": value_edge_percent,
                "value_edge_size": value_edge_size,
                "recommendation_strategy": recommendation_strategy,
                "stake_rule": stake_rule,
                "profile_disagreement_note": disagreement,
            },
        )
        return RecommendationResult(
            recommendation_text=recommendation_text,
            recommended_bet_side=recommended_bet_side_final,
            recommendation_strategy=recommendation_strategy,
            safest_bet_side=safest_bet_side,
            safest_probability=safest_prob,
        )

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        result = self.recommend(
            match=inputs.get("match", {}),
            prediction_output=inputs.get("prediction_output", {}),
            verification_output=inputs.get("verification_output", {}),
            behavior_output=inputs.get("behavior_output", {}),
            user_risk_tolerance=inputs.get("user_risk_tolerance")
            or (inputs.get("user_context") or {}).get("risk_tolerance"),
        )
        return result.dict()


def load_recommendation_agent(complete_fn: Optional[CompleteFn] = None) -> RecommendationAgent:
    """Factory for UI caches such as st.cache_resource."""
    return RecommendationAgent(complete_fn=complete_fn)
