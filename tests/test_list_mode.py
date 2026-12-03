import httpx

from linkup_agent import agent
from linkup_agent.agent import LIST_BUDGET, list_field, run_agent, validate_list_items
from linkup_agent.linkup_tools import LinkupTools, is_aggregator
from tests.test_safety import ScriptedClient, _harness_notes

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
    assert any("List progress" in n for n in _harness_notes(c.requests[1]))


def test_list_mode_off_by_default_keeps_old_behavior():
    good = _submit(1, [{"field": "companies", "id": "S1"}])
    search = [{"type": "tool_use", "id": "q1", "name": "linkup_search", "input": {"query": "x", "depth": "fast"}}]
    c = ScriptedClient([search, good])
    r = run_agent("Find 2 companies", "low", LIST_SCHEMA, client=c, tools_factory=_tf(["https://midu.si/all?page=1"]),
                  reader=False, cost_cap=10.0)
    assert r["trace"]["stop"] == "submitted" and not r["trace"]["features"]["list_mode"]


def test_list_budget_is_larger_than_default():
    assert LIST_BUDGET["medium"]["max_searches"] > agent.EFFORTS["medium"].max_searches


class _VerdictClient:
    """Fake Anthropic client for the verifier: returns a fixed JSON verdict."""
    def __init__(self, verdict):
        import json as _j
        from types import SimpleNamespace as NS
        self.calls = []
        outer = self

        def create(**kw):
            outer.calls.append(kw)
            return NS(model_dump=lambda mode=None: {"model": "claude-haiku-5-5", "content": [{"type": "text", "text": _j.dumps(verdict)}],
                                                    "usage": {"input_tokens": 1000, "output_tokens": 100}})
        self.messages = NS(create=create)


def test_verifier_keeps_verbatim_quotes_and_downgrades_invented_ones():
    from linkup_agent.verifier import make_verifier
    lt = _tools_with(["https://acme.ai/news", "https://midu.si/all?page=2"])
    lt.n_search = 0  # fresh budget for the verifier
    def handler(req):
        return httpx.Response(200, json={"results": [
            {"name": "Acme raises", "url": "https://acme.ai/news", "content": "Acme raised a $20M Series A in March 2026."},
            {"name": "Feed", "url": "https://midu.si/all?page=2", "content": "Acme $25M"}]})
    lt.http = httpx.Client(transport=httpx.MockTransport(handler))
    verdict = {"claims": [{"field": "amount", "status": "supported", "source": 1, "quote": "Acme raised a $20M Series A"},
                          {"field": "date", "status": "supported", "source": 1, "quote": "announced on April 1"}],
               "meets_requirements": "yes", "reason": "European AI startup"}
    v = make_verifier(_VerdictClient(verdict), "Find AI startups", "companies", lt, "fast")
    out, err, rec = v([{"name": "Acme", "claims": {"amount": "$20M", "date": "2026-03"}}])
    assert not err and "amount: SUPPORTED [E" in out and "date: NOT FOUND" in out  # invented quote dropped
    eid = rec["verified"][0]["claims"][0]["id"]
    assert lt.get(eid).url == "https://acme.ai/news" and lt.get(eid).fields == ["companies"]
    assert lt.reader_calls and lt.reader_calls[-1]["kind"] == "verifier"  # Haiku cost is counted
    assert any(c.get("purpose") == "verify" for c in lt.calls)  # Linkup search is budgeted + billed


def test_agent_exposes_verify_tool_and_cites_its_evidence(monkeypatch):
    from linkup_agent import verifier as vmod
    def fake_make(client, task, lf, lt, depth):
        def verify(cands):
            ids = [lt.add_evidence("E", "snippet", f"https://{c['name'].lower()}.io/news", "verified quote", [lf]).id for c in cands]
            return "Verification results: " + " ".join(f"{c['name']} SUPPORTED [{i}]" for c, i in zip(cands, ids)), False, {}
        return verify
    monkeypatch.setattr(agent, "make_verifier", fake_make)
    verify_call = [{"type": "tool_use", "id": "v1", "name": "verify_candidates",
                    "input": {"candidates": [{"name": "Acme", "claims": {}}, {"name": "Beta", "claims": {}}]}}]
    good = _submit(1, [{"field": "companies.0.name", "id": "E1"}, {"field": "companies.1.name", "id": "E2"}])
    # the stubbed verifier does no searching, so meet the medium depth floor (3 searches, 1 fetch) first
    warm = [{"type": "tool_use", "id": f"w{i}", "name": "linkup_search", "input": {"query": f"q{i}", "depth": "fast"}}
            for i in range(3)] + [{"type": "tool_use", "id": "wf", "name": "linkup_fetch", "input": {"url": "https://a.com"}}]
    c = ScriptedClient([warm, verify_call, good])
    r = run_agent("Find 2 companies", "medium", LIST_SCHEMA, client=c, tools_factory=_tf([]), reader=False,
                  list_mode=True, cost_cap=10.0)
    assert r["trace"]["stop"] == "submitted" and r["trace"]["repairs"] == 0
    assert r["trace"]["features"]["list_mode"] == "verify"
    assert [x["url"] for x in r["citations"]] == ["https://acme.io/news", "https://beta.io/news"]
