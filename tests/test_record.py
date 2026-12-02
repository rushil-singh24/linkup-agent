from linkup_agent.exa_client import ExaResult
from linkup_agent.record import from_exa, from_linkup, shared_checks

S = {"type": "object", "properties": {"ceo": {"type": "string"}, "hq": {"type": "string"}}, "required": ["ceo", "hq"]}


def ev(i, kind, data, t):
    return {"id": str(i), "event": kind, "data": data, "createdAt": f"2026-12-02T10:00:{t:02d}.000Z"}


def exa_result():
    events = [
        ev(1, "agent_run.output_item.added", {"item": {"name": "search", "call_id": "c1"}}, 0),
        ev(2, "agent_run.search_trace", {"text": "Searching acme ceo", "callId": "c1"}, 1),
        ev(3, "agent_run.source.added", {"source": {"url": "https://acme.com/team", "callId": "c1"}}, 3),
        ev(4, "agent_run.source.added", {"source": {"url": "https://news.com/a", "callId": "c1"}}, 3),
    ]
    raw = {"usage": {"searches": 2, "agentComputeUnits": 0.1}, "costDollars": {"total": 0.025, "agentCompute": 0.01, "search": 0.015}}
    return ExaResult(run_id="r", status="completed", effort="low", output_text="Jane Doe; Boston",
                     structured={"ceo": "Jane Doe", "hq": "Boston"},
                     grounding=[{"field": "structured.ceo", "citations": [{"url": "https://acme.com/team/"}], "confidence": "high"},
                                {"field": "structured.hq", "citations": [{"url": "https://elsewhere.com"}], "confidence": "low"}],
                     cost_usd=0.025, latency_s=8.0, stop_reason="schema_satisfied", raw=raw, events=events)


def test_exa_normalization():
    r = from_exa(exa_result(), "q", "t1", S)
    assert r["tool_calls"] == [{"tool": "search", "query": "Searching acme ceo", "depth": None,
                                "urls": ["https://acme.com/team", "https://news.com/a"], "latency_s": 3.0,
                                "cached": False, "error": None}]
    assert r["n_searches"] == 2 and r["n_search_calls_traced"] == 1  # billed vs traced, kept separate
    assert r["tokens"] is None and r["n_fetches"] is None and r["compute_units"] == 0.1
    assert [c["field"] for c in r["citations"]] == ["ceo", "hq"]
    c = r["checks"]
    assert c["field_citation_rate"] == 1.0 and c["cited_urls_retrieved_rate"] == 0.5  # elsewhere.com never retrieved


def test_same_fields_for_both_agents():
    lk = {"query": "q", "effort": "low", "model": "m", "answer": "a", "data": {"ceo": "x", "hq": "y"},
          "citations": [{"field": "ceo", "url": "https://a.com", "quote": "x"}], "confidence": "high", "unanswerable": False,
          "trace": {"stop": "submitted", "latency_s": 1.0, "cost_usd": {"llm": 0.001, "linkup": 0.005, "total": 0.006},
                    "n_searches": 1, "n_fetches": 0, "tokens": {"input": 1}, "warnings": [],
                    "tool_calls": [{"tool": "linkup_search", "args": {"q": "x", "depth": "fast"}, "urls": ["https://a.com"],
                                    "latency_s": 1.0, "cached": False, "cost_usd": 0.005}]}}
    L, E = from_linkup(lk, "t", S), from_exa(exa_result(), "q", "t", S)
    assert set(L) == set(E)
    assert L["checks"]["fields_cited"] == 1 and L["checks"]["field_citation_rate"] == 0.5


def test_checks_without_schema():
    c = shared_checks(None, [], set(), None, True)
    assert c["schema_valid"] is None and c["abstained"] is True and c["cited_urls_retrieved_rate"] is None
