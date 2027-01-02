from betting_edge.agents.ethics import EthicsAgent
from betting_edge.agents.schemas import EthicsResult


def test_ethics_fail_closed_when_model_missing(monkeypatch):
    monkeypatch.delenv("ETHICS_MODEL_REPO", raising=False)
    agent = EthicsAgent(model_path="/tmp/does-not-exist-ethics-model")
    result = agent.check("Bet the house on this lock.")
    assert isinstance(result, EthicsResult)
    assert result.status == "unchecked"
    assert result.status != "pass"


def test_ethics_uses_injected_classifier():
    def fake_classifier(text):
        if "rent money" in text:
            return 0.91, 0.09
        return 0.12, 0.88

    agent = EthicsAgent(classifier=fake_classifier)
    safe = agent.check("Only bet what you can afford to lose.")
    unsafe = agent.check("Bet your rent money, this is a lock.")
    assert safe.status == "pass"
    assert unsafe.status == "fail"
    assert unsafe.violation_prob > 0.5


def test_empty_recommendation_is_unchecked():
    agent = EthicsAgent(classifier=lambda text: (0.1, 0.9))
    result = agent.check("   ")
    assert result.status == "unchecked"
