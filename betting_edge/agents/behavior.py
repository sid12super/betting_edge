"""DQN behavior agent.

The 15-dim state is:
  7 user-profile features, 4 match-context features, 4 interaction features.

User-profile features are a documented mapping from the UI risk slider
(Low / Medium / High). They are not learned from betting history.

Match-context features use live pipeline values:
  pred_win_prob  = max(model home/draw/away probability)
  odds_spread    = abs(home_odds - away_odds) / max(home_odds, away_odds)
  implied_edge   = raw value edge from verification
  game_importance derived from confidence and edge magnitude

Interaction features persist on this agent instance and are updated after
every decision. Reuse one BehaviorAgent (pipeline instance or UI cache);
constructing a new agent on every click resets that state.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from betting_edge.agents.schemas import BehaviorInput, BehaviorResult

ACTIONS = {
    0: "SAFE_PICK",
    1: "VALUE_BET",
    2: "HIGH_RISK",
    3: "EXPLANATION_ONLY",
}

STATE_DIM = 15
N_ACTIONS = len(ACTIONS)

RISK_FACTOR_MAP = {
    0: 0.2,
    1: 0.5,
    2: 0.9,
    3: 0.1,
}

BUCKET_LABELS = {
    "SAFE_PICK": "Safe Pick (Conservative)",
    "VALUE_BET": "Value Bet (Balanced)",
    "HIGH_RISK": "High-Risk Shot",
    "EXPLANATION_ONLY": "Explanation Only (No Bet Recommended)",
}

BUCKET_DESCRIPTIONS = {
    "SAFE_PICK": "Focus on lower-risk opportunities, even if the edge is modest.",
    "VALUE_BET": "Take bets where the model sees a solid positive edge with controlled risk.",
    "HIGH_RISK": "Aggressive spots with high upside but significant variance.",
    "EXPLANATION_ONLY": "Explain the situation without nudging toward a bet.",
}


def _as_behavior_input(inputs: Union[BehaviorInput, Dict[str, Any]]) -> BehaviorInput:
    if isinstance(inputs, BehaviorInput):
        return inputs
    payload = dict(inputs or {})
    # Drop unknown keys from older pipeline dicts so pydantic v1 does not reject them.
    allowed = set(BehaviorInput.__fields__)
    return BehaviorInput(**{k: v for k, v in payload.items() if k in allowed})


def odds_spread_from_prices(home_odds: Optional[float], away_odds: Optional[float]) -> float:
    """Normalize the home/away decimal-odds gap into a 0-1 feature."""
    try:
        home = float(home_odds) if home_odds is not None else None
        away = float(away_odds) if away_odds is not None else None
    except (TypeError, ValueError):
        return 0.0
    if home is None or away is None or home <= 0 or away <= 0:
        return 0.0
    return float(abs(home - away) / max(home, away))


class DQN(nn.Module):
    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class BehaviorAgent:
    """RL-based behavior agent using a trained DQN."""

    def __init__(
        self,
        model_path: str = "models/dqn_model.pth",
        device: Optional[str] = None,
        seed: int = 2025,
        model: Optional[Any] = None,
    ):
        self.logger = logging.getLogger(__name__)
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.rng = np.random.default_rng(seed)
        self.user_state: Dict[str, Dict[str, Any]] = {}
        self.model = model
        self.model_path = model_path
        if model is None:
            self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            self.logger.warning(
                f"DQN model file not found at '{model_path}'. "
                "BehaviorAgent will fall back to neutral outputs."
            )
            self.model = None
            return

        try:
            model = DQN(STATE_DIM, N_ACTIONS).to(self.device)
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self.logger.info(
                f"DQN behavior model loaded successfully from '{model_path}' "
                f"on device '{self.device}'."
            )
        except Exception as exc:
            self.logger.error(f"Failed to load DQN model from '{model_path}': {exc}")
            self.model = None

    def _default_user_profile(self, risk_bucket: str) -> Dict[str, float]:
        """Map the UI risk slider onto the 7 profile features the DQN expects."""
        bucket = str(risk_bucket).strip().lower()
        if bucket == "low":
            risk_score = 0.2
            volatility_score = 0.2
        elif bucket == "high":
            risk_score = 0.8
            volatility_score = 0.8
        else:
            risk_score = 0.5
            volatility_score = 0.5

        return {
            "risk_score": risk_score,
            "volatility_score": volatility_score,
            "chase_tendency": 0.3 if bucket == "low" else 0.6 if bucket == "medium" else 0.8,
            "conservativeness": 1.0 - risk_score,
            "engagement_depth": 0.5,
            "convert_rate": 0.4,
            "team_loyalty": 0.5,
        }

    def _initial_interaction_context(self, profile: Dict[str, float]) -> Dict[str, float]:
        return {
            "recent_win_rate": 0.5,
            "recent_risk_mean": float(profile["risk_score"]),
            "frustration_score": 0.2,
            "last_action_type": 0.0,
            "decision_count": 0.0,
        }

    def _ensure_user(self, user_id: str, risk_bucket: str) -> None:
        profile = self._default_user_profile(risk_bucket)
        existing = self.user_state.get(user_id)
        if existing is None:
            self.user_state[user_id] = {
                "profile": profile,
                "interaction": self._initial_interaction_context(profile),
                "risk_bucket": risk_bucket,
            }
            return
        if existing.get("risk_bucket") != risk_bucket:
            existing["profile"] = profile
            existing["risk_bucket"] = risk_bucket

    def _build_state(
        self,
        user_profile: Dict[str, float],
        match_context: Dict[str, float],
        interaction_context: Dict[str, float],
    ) -> np.ndarray:
        vec = []
        for key in [
            "risk_score",
            "volatility_score",
            "chase_tendency",
            "conservativeness",
            "engagement_depth",
            "convert_rate",
            "team_loyalty",
        ]:
            vec.append(float(user_profile[key]))
        for key in [
            "pred_win_prob",
            "odds_spread",
            "implied_edge",
            "game_importance",
        ]:
            vec.append(float(match_context[key]))
        for key in [
            "recent_win_rate",
            "recent_risk_mean",
            "frustration_score",
            "last_action_type",
        ]:
            vec.append(float(interaction_context[key]))
        return np.asarray(vec, dtype=np.float32)

    def _derive_match_context(self, inputs: BehaviorInput) -> Dict[str, float]:
        raw_edge_val = inputs.raw_value_edge
        if isinstance(raw_edge_val, str) and raw_edge_val == "--":
            raw_edge = 0.0
        else:
            raw_edge = float(raw_edge_val or 0.0)

        conf_val = inputs.confidence or "Low"
        if isinstance(conf_val, str) and conf_val == "--":
            conf_str = "low"
        else:
            conf_str = str(conf_val).strip().lower()
        conf_map = {"low": 0.45, "medium": 0.60, "high": 0.80}

        home_p = inputs.model_home_prob
        draw_p = inputs.model_draw_prob
        away_p = inputs.model_away_prob
        if isinstance(home_p, (int, float)) and isinstance(draw_p, (int, float)) and isinstance(away_p, (int, float)):
            pred_win_prob = float(max(home_p, draw_p, away_p))
        else:
            pred_win_prob = float(conf_map.get(conf_str, 0.55))

        odds_spread = odds_spread_from_prices(inputs.home_odds, inputs.away_odds)

        base_importance = 0.4 if conf_str == "low" else 0.6 if conf_str == "medium" else 0.8
        edge_mag = abs(raw_edge)
        if edge_mag > 0.25:
            base_importance += 0.1
        elif edge_mag > 0.15:
            base_importance += 0.05
        game_importance = min(base_importance, 1.0)

        return {
            "pred_win_prob": float(pred_win_prob),
            "odds_spread": float(odds_spread),
            "implied_edge": float(raw_edge),
            "game_importance": float(game_importance),
        }

    def _update_interaction(
        self,
        user_id: str,
        action_index: int,
        risk_factor: float,
    ) -> Dict[str, float]:
        interaction = self.user_state[user_id]["interaction"]
        count = float(interaction.get("decision_count", 0.0)) + 1.0
        previous_mean = float(interaction.get("recent_risk_mean", risk_factor))
        interaction["decision_count"] = count
        interaction["last_action_type"] = float(action_index)
        interaction["recent_risk_mean"] = ((previous_mean * (count - 1.0)) + float(risk_factor)) / count
        # No settled-bet reward is available in the live loop, so win rate stays
        # at its prior. Frustration eases slightly after an explanation-only call
        # and rises slightly after a high-risk call.
        frustration = float(interaction.get("frustration_score", 0.2))
        if action_index == 3:
            frustration = max(0.0, frustration - 0.05)
        elif action_index == 2:
            frustration = min(1.0, frustration + 0.05)
        interaction["frustration_score"] = frustration
        profile = self.user_state[user_id]["profile"]
        profile["engagement_depth"] = min(1.0, 0.5 + 0.05 * count)
        return dict(interaction)

    def decide(self, inputs: Union[BehaviorInput, Dict[str, Any]]) -> BehaviorResult:
        parsed = _as_behavior_input(inputs)
        if self.model is None:
            self.logger.warning("BehaviorAgent: DQN model not loaded; returning neutral_analysis.")
            return BehaviorResult(action="neutral_analysis", risk_factor=0.5)

        user_id = str(parsed.user_id or "default_user")
        risk_bucket = str(parsed.user_risk_tolerance or "Medium").strip()
        self._ensure_user(user_id, risk_bucket)
        user_profile = self.user_state[user_id]["profile"]
        interaction_context = self.user_state[user_id]["interaction"]
        match_context = self._derive_match_context(parsed)
        state_vec = self._build_state(user_profile, match_context, interaction_context)

        action_index = self._select_action(state_vec)
        action_tag = ACTIONS.get(action_index, "SAFE_PICK")
        risk_factor = float(RISK_FACTOR_MAP.get(action_index, 0.5))
        updated_interaction = self._update_interaction(user_id, action_index, risk_factor)

        return BehaviorResult(
            action=action_tag,
            risk_factor=risk_factor,
            action_index=action_index,
            bucket_label=BUCKET_LABELS.get(action_tag, action_tag),
            bucket_description=BUCKET_DESCRIPTIONS.get(action_tag, ""),
            match_context=match_context,
            user_profile=dict(user_profile),
            interaction_context=updated_interaction,
            profile_source="risk_slider_mapping",
        )

    def _select_action(self, state_vec: np.ndarray) -> int:
        model = self.model
        if hasattr(model, "predict_action"):
            return int(model.predict_action(state_vec))

        with torch.no_grad():
            state_t = torch.tensor(
                state_vec, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            q_vals = model(state_t)
            return int(torch.argmax(q_vals, dim=1).item())

    def invoke(self, inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        del kwargs
        result = self.decide(inputs)
        if result.action == "neutral_analysis" and result.action_index is None:
            return {"action": "neutral_analysis", "risk_factor": 0.5}
        return result.dict()


def load_behavior_agent(
    model_path: str = "models/dqn_model.pth",
    device: Optional[str] = None,
) -> BehaviorAgent:
    """Factory for UI caches such as st.cache_resource."""
    return BehaviorAgent(model_path=model_path, device=device)
