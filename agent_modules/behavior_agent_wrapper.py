"""Deprecated compatibility shim. Import BehaviorAgent from betting_edge.agents.behavior."""

from betting_edge.agents.behavior import (  # noqa: F401
    ACTIONS,
    DQN,
    N_ACTIONS,
    STATE_DIM,
    BehaviorAgent,
    load_behavior_agent,
)

BehaviorAgentLC = BehaviorAgent
