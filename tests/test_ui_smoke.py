from pathlib import Path

from streamlit.testing.v1 import AppTest

from betting_edge.data import repository

ROOT = Path(__file__).resolve().parents[1]
SECRET_NAMES = (
    "ANTHROPIC_API_KEY",
    "API_KEY_FOOTBALL",
    "API_KEY_CFB",
    "API_KEY_BASKETBALL",
    "ODDS_API_KEY",
    "ADMIN_PASSWORD",
)


class _FakeDataAgent:
    sport_type = "football"

    def get_recent_matches(self, team_id, limit=5):
        return []

    def fetch_matches(self, **kwargs):
        return []

    def store_match(self, match_data):
        return None


def _clear_keys(monkeypatch):
    for name in SECRET_NAMES:
        monkeypatch.delenv(name, raising=False)


def _markdown_text(app: AppTest) -> str:
    chunks = []
    for element in app.markdown:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.caption:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.info:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.warning:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.error:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.header:
        chunks.append(str(getattr(element, "value", element)))
    for element in app.text:
        chunks.append(str(getattr(element, "value", element)))
    return "\n".join(chunks)


def _run_app(script_name: str, monkeypatch, with_agent: bool = False) -> AppTest:
    _clear_keys(monkeypatch)
    app = AppTest.from_file(str(ROOT / script_name), default_timeout=30)
    if with_agent:
        app.session_state["data_agent"] = _FakeDataAgent()
        app.session_state["sport_type"] = "football"
        app.session_state["db_initialized"] = True
    app.run()
    return app


def test_app_py_starts_without_keys(monkeypatch):
    app = _run_app("app.py", monkeypatch)
    assert not app.exception
    text = _markdown_text(app)
    assert "Betting Edge" in text
    assert "Missing API keys" in text
    assert "Initialize Agent" in text
    assert "sk-ant-" not in text
    sidebar_values = [widget.value for widget in app.text_input]
    assert "Missing" in sidebar_values
    assert all(value in {"Set", "Missing", "Active", "Disabled"} or value == "" for value in sidebar_values)


def test_streamlit_app_shim_starts_without_keys(monkeypatch):
    app = _run_app("streamlit_app.py", monkeypatch)
    assert not app.exception
    text = _markdown_text(app)
    assert "Betting Edge" in text
    assert "Missing API keys" in text


def test_each_tab_renders_without_keys(monkeypatch):
    repository.init_database()
    app = _run_app("app.py", monkeypatch, with_agent=True)
    assert not app.exception
    headers = [header.value for header in app.header]
    assert "🤖 AI Sports Assistant" in headers
    assert any(str(header).startswith("Dashboard Overview") for header in headers)
    assert "Team Statistics" in headers
    assert "Betting Odds" in headers
    text = _markdown_text(app)
    assert "sk-ant-" not in text
    assert "Manual data tools are disabled until ADMIN_PASSWORD is set." in text
    ethics_values = [widget.value for widget in app.text_input]
    assert "Active" in ethics_values or "Disabled" in ethics_values


def test_ethics_indicator_is_shown_in_sidebar(monkeypatch):
    app = _run_app("app.py", monkeypatch)
    labels = [widget.label for widget in app.text_input]
    assert "Ethics Check" in labels
    values = {widget.label: widget.value for widget in app.text_input}
    assert values["Ethics Check"] in {"Active", "Disabled"}
    assert values["Anthropic API Key"] == "Missing"
    assert values["Odds API Key (TheOddsAPI)"] == "Missing"
