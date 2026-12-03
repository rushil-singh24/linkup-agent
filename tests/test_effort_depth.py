"""Effort levels set a research-depth floor, not only a ceiling."""

import json

import httpx
import pytest

from linkup_agent import cache
from linkup_agent.agent import COST_CAP, EFFORTS, LIST_BUDGET, SOFT_FRACTION, run_agent
from linkup_agent.linkup_tools import FETCH_COST, SEARCH_COST, LinkupTools
from tests.test_safety import ScriptedClient


def _factory(max_searches=None, max_fetches=None):
    """Linkup mock: a search whose query contains 'bad' (or a fetch of a /bad url) fails with HTTP 500."""
    def handler(req):
        body = json.loads(req.content)
        if "bad" in (body.get("q") or body.get("url") or ""):
            return httpx.Response(500, json={"error": "boom"})
        if req.url.path.endswith("/fetch"):
            return httpx.Response(200, json={"markdown": "page text"})
        return httpx.Response(200, json={"results": [{"name": "n", "url": "https://a.com", "content": "c"}]})

    def make(**kw):
        if max_searches is not None:
            kw["max_searches"] = max_searches
        if max_fetches is not None:
            kw["max_fetches"] = max_fetches
        return LinkupTools(**kw, client=httpx.Client(transport=httpx.MockTransport(handler)))
    return make


def _s(i, q=None):
    return {"type": "tool_use", "id": f"s{i}", "name": "linkup_search", "input": {"query": q or f"q{i}", "depth": "fast"}}


def _f(i, url=None):
    return {"type": "tool_use", "id": f"f{i}", "name": "linkup_fetch", "input": {"url": url or f"https://a.com/{i}"}}


def _submit():
    return {"type": "tool_use", "id": "sub", "name": "submit_answer",
            "input": {"answer": "a", "data": None, "confidence": "low", "unanswerable": True, "citations": []}}


def _run(effort, script, factory=None, **kw):
    cache.set_cache(enabled=False)  # no LLM replay between two runs in one test (conftest restores the cache)
    c = ScriptedClient(script)
    r = run_agent("q", effort, client=c, tools_factory=factory or _factory(), reader=False, **kw)
    return r, c


def _rejections(c):
    return [b["content"] for msgs in c.requests for m in msgs if m.get("role") == "user" and isinstance(m["content"], list)
            for b in m["content"] if isinstance(b, dict) and b.get("is_error") and "Research depth" in str(b.get("content"))]


# ---- config invariants ----------------------------------------------------------------------------------------

def test_minimums_are_the_agreed_values():
    got = {k: (v.min_searches, v.min_fetches) for k, v in EFFORTS.items()}
    assert got == {"low": (1, 0), "medium": (3, 1), "high": (6, 3)}


def test_each_level_is_deeper_than_the_one_below():
    low, med, high = (EFFORTS[k] for k in ("low", "medium", "high"))
    assert med.min_searches > low.min_searches and med.min_fetches > low.min_fetches
    assert high.min_searches > med.min_searches and high.min_fetches > med.min_fetches
    assert med.min_searches >= 2 * low.min_searches  # medium is clearly different from low, not +1


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_minimums_fit_under_the_caps(effort):
    cfg = EFFORTS[effort]
    assert cfg.min_searches <= cfg.max_searches and cfg.min_fetches <= cfg.max_fetches
    assert cfg.min_searches < cfg.max_searches  # leaves room to retry a failed search
    lb = LIST_BUDGET[effort]
    assert cfg.min_searches <= lb["max_searches"] and cfg.min_fetches <= lb["max_fetches"]


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_minimums_fit_under_the_per_run_cost_cap(effort):
    cfg = EFFORTS[effort]
    cheapest_search = min(SEARCH_COST[d] for d in cfg.depths)
    floor_cost = cfg.min_searches * cheapest_search + cfg.min_fetches * FETCH_COST[False]
    assert floor_cost < SOFT_FRACTION * COST_CAP[effort]  # the floor alone never trips the soft nudge


# ---- enforcement ----------------------------------------------------------------------------------------------

def test_submit_below_the_floor_is_rejected_then_accepted_once_met():
    r, c = _run("medium", [[_s(1)]])  # 1 search, then the stub submits
    assert r["trace"]["repairs"] >= 1 and _rejections(c)
    assert "at least 3 successful searches and 1 fetches" in _rejections(c)[0]
    # the agent answers the rejection by doing the work, then submits
    r, c = _run("medium", [[_s(1)], [_s(2), _s(3), _f(1)]])
    assert r["trace"]["stop"] == "submitted"
    d = r["trace"]["depth"]
    assert d["met"] and d["waived"] is None and (d["ok_searches"], d["ok_fetches"]) == (3, 1)


def test_exactly_the_floor_passes_without_repair():
    r, c = _run("medium", [[_s(1), _s(2), _s(3), _f(1)]])
    assert r["trace"]["repairs"] == 0 and not _rejections(c) and r["trace"]["depth"]["met"]


def test_low_needs_one_search_and_no_fetch():
    r, c = _run("low", [])  # submits straight away
    assert _rejections(c) and "at least 1 successful searches and 0 fetches" in _rejections(c)[0]
    r, c = _run("low", [[_s(1)]])
    assert r["trace"]["repairs"] == 0 and r["trace"]["depth"]["met"]


def test_repairs_run_out_keeps_the_answer_and_records_the_shortfall():
    r, c = _run("high", [])  # never researches; the stub keeps submitting
    assert r["trace"]["stop"] == "submitted"  # not 'submitted_with_errors': only the floor is short
    assert r["trace"]["repairs"] == 2
    d = r["trace"]["depth"]
    assert not d["met"] and d["waived"] is None and d["short_by"] == {"searches": 6, "fetches": 3}
    assert any("depth floor not met" in w for w in r["trace"]["warnings"])


def test_failed_calls_reduce_the_count_and_do_not_waive_the_floor():
    # 3 searches (one fails) + 1 fetch (fails) => ok 2 searches, 0 fetches: still short by 1 search and 1 fetch
    r, c = _run("medium", [[_s(1), _s(2, "bad query"), _s(3), _f(1, "https://a.com/bad"), _submit()], [_s(4), _f(2)]])
    rej = _rejections(c)
    assert rej and "you have 2 and 0" in rej[0] and "1 more successful searches and 1 more successful fetches" in rej[0]
    d = r["trace"]["depth"]
    assert d["met"] and (d["ok_searches"], d["ok_fetches"]) == (3, 1)
    assert (d["failed_searches"], d["failed_fetches"]) == (1, 1) and d["waived"] is None
    assert r["trace"]["n_searches"] == 4 and r["trace"]["n_fetches"] == 2  # reserved calls include the failures


# ---- waivers --------------------------------------------------------------------------------------------------

def test_waived_when_the_cost_safety_stop_fires():
    r, c = _run("medium", [[_s(1)]], cost_cap=1e-9)
    assert r["trace"]["safety"]["soft_fired"] == "cost"
    d = r["trace"]["depth"]
    assert not d["met"] and d["waived"] == "safety_cost"
    assert r["trace"]["repairs"] == 0 and not _rejections(c)


def test_waived_at_the_turn_limit():
    unknown = [{"type": "tool_use", "id": "u", "name": "browse", "input": {}}]
    r, c = _run("medium", [unknown] * 6)  # turns 0-5 do no research; the submit lands on the last turn (6 of 7)
    d = r["trace"]["depth"]
    assert not d["met"] and d["waived"] == "turn_limit" and r["trace"]["repairs"] == 0 and not _rejections(c)


def test_waived_when_the_search_budget_is_gone():
    # budget of 2 searches makes the floor of 3 unreachable; the agent must not be told to do the impossible
    r, c = _run("medium", [[_s(1), _s(2), _f(1)]], factory=_factory(max_searches=2))
    d = r["trace"]["depth"]
    assert not d["met"] and d["waived"] == "budget_exhausted" and r["trace"]["repairs"] == 0


def test_the_floor_is_stated_in_the_system_prompt():
    seen = {}
    c = ScriptedClient([[_s(1), _s(2), _s(3), _f(1)]])
    inner = c.beta.messages.stream

    def spy(**kw):
        seen["system"] = kw["system"]
        return inner(**kw)
    c.beta.messages.stream = spy
    run_agent("q", "medium", client=c, tools_factory=_factory(), reader=False)
    assert "at least 3 successful searches and 1 fetches" in json.dumps(seen["system"])
