"""Offline tests: citation validation and Linkup budget caps (no network)."""

import httpx
import pytest

from linkup_agent.agent import leaf_paths, validate_submission
from linkup_agent.linkup_tools import LinkupTools


def fake_client():
    def handler(req: httpx.Request):
        if req.url.path.endswith("/search"):
            return httpx.Response(200, json={"results": [
                {"name": "Datadog leadership", "url": "https://datadoghq.com/about/leadership/",
                 "content": "Olivier Pomel is Co-founder and CEO. HQ in New York."}]})
        return httpx.Response(200, json={"markdown": "Datadog is headquartered in New York City."})
    return httpx.Client(transport=httpx.MockTransport(handler))


def tools(**kw):
    base = dict(max_searches=2, max_fetches=1, max_deep=0, allowed_depths=["fast"], result_chars=500,
                fetch_chars=1000, client=fake_client())
    base.update(kw)
    return LinkupTools(**base)


SCHEMA = {"type": "object", "properties": {"ceo": {"type": "string"}, "hq_city": {"type": "string"}},
          "required": ["ceo", "hq_city"]}


def test_leaf_paths():
    assert leaf_paths({"a": {"b": 1}, "c": [1, None], "d": ""}) == ["a.b", "c.0"]


def test_search_caps_and_cost():
    t = tools()
    assert t.search("q", "fast")[1] is False
    assert t.search("q", "deep")[1] is True  # depth not allowed at this effort, does not consume budget
    assert t.search("q", "fast")[1] is False
    out, err, _ = t.search("q", "fast")
    assert err and "exhausted" in out
    assert t.n_search == 2 and t.cost_usd == pytest.approx(0.01)


def test_fetch_cap():
    t = tools()
    assert t.fetch("https://x.com")[1] is False
    assert t.fetch("https://y.com")[1] is True


def test_valid_submission_passes():
    t = tools()
    t.search("datadog ceo", "fast")
    sub = {"answer": "x", "data": {"ceo": "Olivier Pomel", "hq_city": "New York"}, "unanswerable": False,
           "citations": [{"field": "ceo", "url": "https://datadoghq.com/about/leadership", "quote": "Olivier Pomel is Co-founder and CEO"},
                         {"field": "hq_city", "url": "https://datadoghq.com/about/leadership/", "quote": "HQ in New York"}]}
    errs, warns = validate_submission(sub, SCHEMA, t)
    assert errs == [] and warns == []


def test_unseen_url_missing_field_and_bad_schema_rejected():
    t = tools()
    t.search("datadog", "fast")
    sub = {"answer": "x", "data": {"ceo": "Olivier Pomel", "hq_city": "New York"}, "unanswerable": False,
           "citations": [{"field": "ceo", "url": "https://made-up.example/", "quote": "q"}]}
    errs, _ = validate_submission(sub, SCHEMA, t)
    assert any("not returned by any tool" in e for e in errs)
    assert any("hq_city" in e for e in errs)
    errs, _ = validate_submission({"answer": "x", "data": {"ceo": 5}, "citations": [], "unanswerable": False}, SCHEMA, t)
    assert any("schema" in e for e in errs)


def test_unverbatim_quote_is_warning_only():
    t = tools()
    t.search("datadog", "fast")
    sub = {"answer": "x", "data": None, "unanswerable": False,
           "citations": [{"field": "answer", "url": "https://datadoghq.com/about/leadership/", "quote": "paraphrase not on page"}]}
    errs, warns = validate_submission(sub, None, t)
    assert errs == [] and len(warns) == 1


def test_unanswerable_needs_no_data():
    errs, _ = validate_submission({"answer": "not public", "data": None, "citations": [], "unanswerable": True}, SCHEMA, tools())
    assert errs == []


def test_parent_citation_covers_leaves():
    t = tools()
    t.search("datadog", "fast")
    schema = {"type": "object", "properties": {"people": {"type": "array"}}}
    sub = {"answer": "x", "data": {"people": [{"name": "A", "title": "CEO"}]}, "unanswerable": False,
           "citations": [{"field": "people.0", "url": "https://datadoghq.com/about/leadership/", "quote": "Olivier Pomel"}]}
    assert validate_submission(sub, schema, t)[0] == []
