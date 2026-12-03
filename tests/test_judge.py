import json
from types import SimpleNamespace

from linkup_agent import bench, judge, spend


class _Usage(SimpleNamespace):
    def model_dump(self):
        return dict(self.__dict__)


def _fake_client(text, model):
    def create(**kw):
        _fake_client.kw = kw
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], model=model,
                               usage=_Usage(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                                            cache_creation_input_tokens=0))
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_claude_json_parses_records_cost_and_model(monkeypatch, tmp_path):
    monkeypatch.setattr(judge, "_claude", _fake_client('{"reason": "r", "label": "correct"}', "claude-sonnet-5-5"))
    monkeypatch.setattr(judge, "SPEND_LOG", tmp_path / "j.jsonl")
    recorded = []
    monkeypatch.setattr(spend, "record_anthropic", lambda c: recorded.append(c))
    parsed, meta = judge.claude_json("sys", "prompt", {"type": "object"})
    assert parsed["label"] == "correct" and meta["model_version"] == "claude-sonnet-5-5"
    assert _fake_client.kw["model"] == "claude-sonnet-5-5"
    assert recorded and abs(recorded[0] - (1000 * 2 + 100 * 10) / 1e6) < 1e-9


def test_closedbook_runner_parses_json(monkeypatch):
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: _fake_client('Here: {"ceo": "Dario Amodei"}', "claude-sonnet-5-5"))
    monkeypatch.setattr(spend, "record_anthropic", lambda c: None)
    t = {"id": "1", "task": "Who?", "schema": {"type": "object"}}
    rec, raw = bench.run_closedbook(t, bench.ARMS["closedbook"])
    assert rec["data"] == {"ceo": "Dario Amodei"} and rec["served_model_ok"] and rec["cost_usd"] > 0
