"""Deprecated compatibility shim. Import EthicsAgent from betting_edge.agents.ethics."""

from betting_edge.agents.ethics import (  # noqa: F401
    DEFAULT_MODEL_PATH,
    EthicsAgent,
    ethics_check_status,
    ethics_model_files_ready,
    is_lfs_pointer,
    load_ethics_agent,
    resolve_ethics_model_dir,
)

EthicsAgentLC = EthicsAgent
