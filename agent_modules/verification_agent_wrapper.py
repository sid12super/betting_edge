"""Deprecated compatibility shim. Import VerificationAgent from betting_edge.agents.verification."""

from betting_edge.agents.verification import (  # noqa: F401
    VerificationAgent,
    calculate_value_edges,
    load_verification_agent,
    resolve_market_odds,
)

VerificationAgentLC = VerificationAgent
