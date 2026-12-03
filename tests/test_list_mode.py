import httpx

from linkup_agent import agent
from linkup_agent.agent import LIST_BUDGET, list_field, run_agent, validate_list_items
from linkup_agent.linkup_tools import LinkupTools, is_aggregator
from tests.test_safety import ScriptedClient

LIST_SCHEMA = {"type": "object", "properties": {"companies": {"type": "array", "maxItems": 2, "items": {"type": "object"}}},
               "required": ["companies"]}


def test_list_field_detection():
    assert list_field(LIST_SCHEMA) == ("companies", 2)
    assert list_field({"type": "object", "properties": {"ceo": {"type": ["string", "null"]}}}) is None
    assert list_field(None) is None


def test_is_aggregator():
    assert is_aggregator("https://midu.si/all?page=3&tag=Europe")
    assert is_aggregator("https://www.sesamers.com/funding/stage/series-b/")
    assert is_aggregator("https://europe-startup-guide.com/directory/sector/ai/page/40")
    assert not is_aggregator("https://reonic.com/en-gb/news/reonic-raises-40-million-series-b/")
    assert not is_aggregator("https://arxiv.org/abs/2601.00001")


def _tools_with(urls):
    def handler(req):
        return httpx.Response(200, json={"results": [{"name": u, "url": u, "content": "c"} for u in urls]})
    lt = LinkupTools(max_searches=5, max_fetches=1, max_deep=0, allowed_depths=["fast"], result_chars=100,
                     fetch_chars=100, client=httpx.Client(transport=httpx.MockTransport(handler)))
    lt.search("q", "fast")
    return lt  # evidence S1.. in url order


def test_validate_list_items():
    lt = _tools_with(["https://midu.si/all?page=3", "https://acme.ai/news/series-a", "https://www.sesamers.com/funding/stage/x"])
    data = {"companies": [{"name": "Acme"}, {"name": "Beta"}, {"name": "Gamma"}]}
    sub = {"data": data, "citations": [{"field": "companies.0.name", "id": "S2"}, {"field": "companies.0", "id": "S1"},
                                        {"field": "companies.1.amount", "id": "S3"}, {"field": "companies", "id": "S1"}]}
    errs = validate_list_items(sub, "companies", lt)
    assert any("[2] have no item-level" in e for e in errs)  # Gamma: only the parent-level citation
    assert any("[1] are cited only to aggregator" in e for e in errs)  # Beta: only a listing page
    ok = {"data": {"companies": [{"name": "Acme"}]}, "citations": [{"field": "companies[0].name", "id": "S2"}]}
    assert validate_list_items(ok, "companies", lt) == []
    assert validate_list_items({"unanswerable": True, "data": None, "citations": []}, "companies", lt) == []


def _tf(urls):
    def tf(**kw):
        def handler(req):
            return httpx.Response(200, json={"results": [{"name": u, "url": u, "content": "c"} for u in urls]})
        return LinkupTools(**kw, client=httpx.Client(transport=httpx.MockTransport(handler)))
    return tf


def _submit(i, cites):
    return [{"type": "tool_use", "id": f"sub{i}", "name": "submit_answer", "input": {
        "answer": "a", "confidence": "medium", "unanswerable": False,
        "data": {"companies": [{"name": "Acme"}, {"name": "Beta"}]}, "citations": cites}}]


def test_list_mode_rejects_aggregator_only_then_accepts_and_uses_list_budget():
    search = [{"type": "tool_use", "id": "q1", "name": "linkup_search", "input": {"query": "x", "depth": "fast"}}]
    bad = _submit(1, [{"field": "companies.0.name", "id": "S1"}, {"field": "companies.1.name", "id": "S1"}])
    good = _submit(2, [{"field": "companies.0.name", "id": "S2"}, {"field": "companies.1.name", "id": "S3"}])
    c = ScriptedClient([search, bad, good])
    r = run_agent("Find 2 companies", "low", LIST_SCHEMA, client=c, tools_factory=_tf(
        ["https://midu.si/all?page=1", "https://acme.ai/news", "https://beta.io/blog/raise"]),
        reader=False, list_mode=True, cost_cap=10.0)
    t = r["trace"]
    assert t["stop"] == "submitted" and t["repairs"] == 1 and t["features"]["list_mode"]
    rejected = [e for e in t["tool_events"] if e.get("tool") == "submit_answer" and e["errors"]]
    assert rejected and "aggregator" in rejected[0]["errors"][0]
    # list-mode prompt + list budget reached the model
    first = c.requests[0][0]["content"]
    assert "Research task" in first
    notes = [b["text"] for m in c.requests[1] if m.get("role") == "user" and isinstance(m["content"], list)
             for b in m["content"] if isinstance(b, dict) and b.get("type") == "text"]
    assert any("List progress" in n for n in notes)


def test_list_mode_off_by_default_keeps_old_behavior():
    good = _submit(1, [{"field": "companies", "id": "S1"}])
    search = [{"type": "tool_use", "id": "q1", "name": "linkup_search", "input": {"query": "x", "depth": "fast"}}]
    c = ScriptedClient([search, good])
    r = run_agent("Find 2 companies", "low", LIST_SCHEMA, client=c, tools_factory=_tf(["https://midu.si/all?page=1"]),
                  reader=False, cost_cap=10.0)
    assert r["trace"]["stop"] == "submitted" and not r["trace"]["features"]["list_mode"]


def test_list_budget_is_larger_than_default():
    assert LIST_BUDGET["medium"]["max_searches"] > agent.EFFORTS["medium"].max_searches
