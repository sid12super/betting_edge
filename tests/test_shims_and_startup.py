import importlib
import os


def test_deprecated_shims_export_old_names():
    from agent_modules.behavior_agent_wrapper import BehaviorAgentLC
    from agent_modules.prediction_agent_wrapper import PredictionAgentLC
    from agent_modules.ethics_agent_wrapper import EthicsAgentLC, ethics_check_status
    from agent_modules.recommendation_agent_wrapper import RecommendationAgentLC
    from agent_modules.verification_agent_wrapper import (
        VerificationAgentLC,
        calculate_value_edges,
        resolve_market_odds,
    )
    from betting_edge.agents.behavior import BehaviorAgent
    from betting_edge.agents.prediction import PredictionAgent
    from betting_edge.agents.ethics import EthicsAgent
    from betting_edge.agents.recommendation import RecommendationAgent
    from betting_edge.agents.verification import VerificationAgent
    from pipelines.pipeline import BettingEdgePipeline
    from query_agent import SportsDataQuery, parse_user_query
    import llm_client

    assert BehaviorAgentLC is BehaviorAgent
    assert issubclass(PredictionAgentLC, PredictionAgent)
    assert EthicsAgentLC is EthicsAgent
    assert RecommendationAgentLC is RecommendationAgent
    assert VerificationAgentLC is VerificationAgent
    assert callable(ethics_check_status)
    assert callable(calculate_value_edges)
    assert callable(resolve_market_odds)
    assert callable(parse_user_query)
    assert SportsDataQuery.__name__ == "SportsDataQuery"
    assert hasattr(llm_client, "complete_text")
    assert BettingEdgePipeline.__name__ == "BettingEdgePipeline"


def test_agent_modules_import_without_api_keys(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "API_KEY_FOOTBALL",
        "API_KEY_CFB",
        "API_KEY_BASKETBALL",
        "ODDS_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    for module_name in (
        "betting_edge.agents.query",
        "betting_edge.agents.prediction",
        "betting_edge.agents.verification",
        "betting_edge.agents.behavior",
        "betting_edge.agents.recommendation",
        "betting_edge.agents.ethics",
        "betting_edge.pipeline",
        "query_agent",
        "llm_client",
        "pipelines.pipeline",
        "data_agent",
    ):
        importlib.import_module(module_name)


def test_cloud_entrypoint_and_pipeline_compile_without_keys(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "API_KEY_FOOTBALL",
        "API_KEY_CFB",
        "API_KEY_BASKETBALL",
        "ODDS_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    import py_compile

    py_compile.compile("streamlit_app.py", doraise=True)
    py_compile.compile("app.py", doraise=True)
    from betting_edge.pipeline import load_pipeline
    from pipelines.pipeline import BettingEdgePipeline

    pipeline = load_pipeline()
    assert isinstance(pipeline, BettingEdgePipeline)
    # Construction must stay lazy: no Claude client and no required secrets.
    assert pipeline.query_agent is not None


def test_langchain_is_unused():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    offenders = []
    for folder, _, files in os.walk(repo_root):
        if any(part in folder for part in (".git", "betenv", "__pycache__", "models")):
            continue
        for filename in files:
            if not filename.endswith(".py"):
                continue
            if filename == "test_shims_and_startup.py":
                continue
            path = os.path.join(folder, filename)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            if "langchain" in text:
                offenders.append(os.path.relpath(path, repo_root))
    assert offenders == []
