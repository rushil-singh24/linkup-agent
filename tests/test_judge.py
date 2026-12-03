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


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._b = code, body
        self.text = json.dumps(body)

    def json(self):
        return self._b


DAILY = {"error": {"code": 429, "message": "Generate content requests per day limit exceeded on Free Tier.",
                   "details": [{"retryDelay": "3600s"}]}}
OK = {"candidates": [{"content": {"parts": [{"text": '{"reason": "r", "label": "correct"}'}]}}], "modelVersion": "b-served"}


def _pool(monkeypatch, tmp_path, responses):
    monkeypatch.setattr(judge, "GEMINI_POOL", ["model-a", "model-b"])
    monkeypatch.setattr(judge, "QUOTA_FILE", tmp_path / "quota.json")
    monkeypatch.setattr(judge, "SPEND_LOG", tmp_path / "j.jsonl")
    monkeypatch.setattr(judge, "GEMINI_MIN_INTERVAL_S", 0)
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    calls = []

    def post(url, **kw):
        m = url.split("/models/")[1].split(":")[0]
        calls.append(m)
        return _Resp(*responses[m])
    monkeypatch.setattr(judge.httpx, "post", post)
    return calls


def test_gemini_pool_rotates_on_daily_quota_and_caches(monkeypatch, tmp_path):
    calls = _pool(monkeypatch, tmp_path, {"model-a": (429, DAILY), "model-b": (200, OK)})
    p, meta = judge.gemini_json("s", "p", {"type": "object"})
    assert p["label"] == "correct" and meta["model_version"] == "b-served" and calls == ["model-a", "model-b"]
    assert "model-a" in judge._exhausted()
    calls.clear()
    p2, meta2 = judge.gemini_json("s", "p", {"type": "object"})  # cached from model-b: no requests
    assert p2 == p and meta2["cached"] and calls == []
    calls.clear()
    judge.gemini_json("s", "other prompt", {"type": "object"})  # model-a still exhausted: skipped
    assert calls == ["model-b"]


def test_gemini_pool_all_exhausted_fails_fast(monkeypatch, tmp_path):
    _pool(monkeypatch, tmp_path, {"model-a": (429, DAILY), "model-b": (429, DAILY)})
    import pytest
    with pytest.raises(judge.GeminiQuotaExhausted):
        judge.gemini_json("s", "p", {"type": "object"})
