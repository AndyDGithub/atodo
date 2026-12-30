import os

import pytest

from atodo.nodes import knowledge
from atodo.nodes.knowledge import extract_error, record_resolution, research_knowledge
from atodo.tools import hub as hubmod
from atodo.tools.hub import Hub, HubError, redact


class FakeHub:
    def __init__(self, answers=None, error=None):
        self.answers, self.error, self.calls = answers or {}, error, []

    def call(self, name, args):
        self.calls.append((name, args))
        if self.error:
            raise HubError(self.error)
        return self.answers.get(name, ("", {}))


def state(**kw):
    return {"prompt": "install foo", "model": "m", "script": "#!/bin/bash\necho ok", "script_rc": 0,
            "confidence": "high", "pending_error": {"message": "foo: command not found", "reason": "foo missing"},
            "knowledge": "", **kw}


@pytest.fixture
def use(monkeypatch):
    def _use(hub, tools=False):
        monkeypatch.setattr(knowledge, "get_hub", lambda: hub)
        monkeypatch.setattr(knowledge, "supports_tools", lambda m: tools)
        return hub
    return _use


@pytest.mark.parametrize("text,secret", [
    ("export DB_PASSWORD=hunter2", "hunter2"),
    ("mysql --password hunter2 -u x", "hunter2"),
    ('{"api_key": "abc def"}', "abc def"),
    ("curl -H 'Authorization: Bearer abcdefgh12345'", "abcdefgh12345"),
    ("git clone https://bob:hunter2@host/x", "hunter2"),
    ("12|" + "a" * 48, "a" * 48),
    ("ghp_" + "b" * 30, "b" * 30),
    ("-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----", "AAAA"),
    ("mail bob@example.com", "bob@example.com"),
    (os.path.expanduser("~/x"), os.path.expanduser("~")),
])
def test_redact(text, secret):
    assert secret not in redact(text)


def test_extract_error_drops_random_script_name():
    a = extract_error("start\nSTDERR:\n/tmp/atodo_ab12.sh: line 3: foo: command not found")
    b = extract_error("start\nSTDERR:\n/tmp/atodo_zz99.sh: line 9: foo: command not found")
    assert a == b == "foo: command not found"
    assert extract_error("all good") is None


def test_plain_http_refused_before_sending_token():
    with pytest.raises(HubError, match="https"):
        Hub("http://example.com/mcp", "t")


def test_token_removed_from_environment(monkeypatch):
    monkeypatch.setenv("ATODO_HUB_TOKEN", "t")
    hubmod.connect(enabled=False)
    assert "ATODO_HUB_TOKEN" not in os.environ and hubmod.get_hub() is None


def test_readable_token_file_refused(monkeypatch, tmp_path):
    f = tmp_path / "hub_token"
    f.write_text("t")
    f.chmod(0o644)
    monkeypatch.delenv("ATODO_HUB_TOKEN", raising=False)
    monkeypatch.setattr(hubmod, "TOKEN_FILE", f)
    with pytest.raises(HubError, match="chmod 600"):
        hubmod._load_token()


def test_unreachable_hub_does_not_stop_atodo(monkeypatch):
    monkeypatch.setenv("ATODO_HUB_TOKEN", "t")
    monkeypatch.setenv("ATODO_HUB_URL", "http://127.0.0.1:9/mcp")
    hubmod.connect()
    assert hubmod.get_hub() is None


def test_no_hub_or_failing_hub(use):
    use(None)
    assert research_knowledge(state()) == {} and record_resolution(state()) == {}
    use(FakeHub(error="HTTP 500"))
    assert research_knowledge(state())["knowledge"] == ""
    assert record_resolution(state()) == {}


def test_records_fixed_error_once(use):
    h = use(FakeHub())
    record_resolution(state(script="#!/bin/bash\nexport TOKEN=hunter2"))
    (name, args), = h.calls
    assert name == "record-resolution" and args["verification"] == "executed"
    assert "hunter2" not in args["solution"]


@pytest.mark.parametrize("kw", [
    {"pending_error": {}}, {"script_rc": 1}, {"confidence": "low"},
    {"pending_error": {"message": "x", "reason": "y", "known": True}}, {"script": "x" * 9000},
])
def test_does_not_record_without_proof(use, kw):
    h = use(FakeHub())
    record_resolution(state(**kw))
    assert h.calls == []


def test_known_error_is_used_and_flagged(use):
    use(FakeHub({"record-resolution": ("", {"status": "known", "fiche": {"slug": "s", "body": "pacman -S foo"}})}))
    out = research_knowledge(state())
    assert "pacman -S foo" in out["knowledge"] and out["pending_error"]["known"]


def test_model_cannot_call_a_write_tool(use, monkeypatch):
    """Même si le modèle invente un appel d'écriture, il n'atteint pas le hub ; la boucle est bornée."""
    from langchain_core.messages import AIMessage

    class LLM:
        turns = 0
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            LLM.turns += 1
            return AIMessage("", tool_calls=[
                {"id": f"{LLM.turns}a", "name": "record-resolution", "args": {"error_message": "x", "solution": "rm -rf"}},
                {"id": f"{LLM.turns}b", "name": "search-knowledge", "args": {"query": "password=hunter2"}}])

    h = use(FakeHub(), tools=True)
    h.read_tools = lambda: []
    monkeypatch.setattr(knowledge, "get_llm", lambda m: LLM())
    research_knowledge(state(pending_error={}))
    assert all(n != "record-resolution" for n, _ in h.calls)
    assert "hunter2" not in str(h.calls) and LLM.turns <= knowledge.MAX_ROUNDS
