"""Reader verbatim filter, evidence-id citations, and coverage steering (no network)."""

import json

import httpx

from linkup_agent.agent import run_agent, validate_submission
from linkup_agent.linkup_tools import LinkupTools
from linkup_agent.reader import make_reader, plain
from tests.test_safety import ScriptedClient

PAGE = "# Team\n**Olivier Pomel** is the [CEO](https://x.com/ceo) of Datadog.\nOffices: New York City."



def _harness_notes(messages):
    """Harness-note texts: carried inside tool_result content (or a text block when there is no tool_result)."""
    out = []
    for m in messages:
        if not (isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list)):
            continue
        for b in m["content"]:
            if not isinstance(b, dict):
                continue
            texts = [b.get("text", "")] if b.get("type") == "text" else []
            if b.get("type") == "tool_result":
                inner = b.get("content")
                texts = [x.get("text", "") for x in inner if isinstance(x, dict)] if isinstance(inner, list) else [inner or ""]
            for t in texts:
                if "[harness note]" in t:
                    out.append(t[t.index("[harness note]"):])
    return out


def _strip_notes(messages):
    res = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list):
            blocks = []
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), str) \
                        and "[harness note]" in b["content"]:
                    b = dict(b, content=b["content"][:b["content"].index("[harness note]")].rstrip())
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text", "").startswith("[harness note]"):
                    continue
                blocks.append(b)
            m = dict(m, content=blocks)
        res.append(m)
    return res

class ReaderReply:
    def __init__(self, passages, usage=(2000, 100)):
        self.v = {"model": "claude-haiku-5-5", "stop_reason": "end_turn",
                  "content": [{"type": "text", "text": json.dumps({"passages": passages})}],
                  "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}

    def model_dump(self, mode="json"):
        return self.v


class ReaderClient(ScriptedClient):
    def __init__(self, script, passages):
        super().__init__(script)
        outer = self
        outer.reader_requests = []

        class _M:
            @staticmethod
            def create(**kw):
                outer.reader_requests.append(kw)
                return ReaderReply(passages)
        self.messages = _M()


def tools_factory(**kw):
    def handler(req):
        if req.url.path.endswith("/fetch"):
            return httpx.Response(200, json={"markdown": PAGE})
        return httpx.Response(200, json={"results": [{"name": "n", "url": "https://a.com", "content": "c"}]})
    return LinkupTools(**kw, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_plain_ignores_markdown():
    assert plain("Olivier Pomel is the CEO of Datadog") in plain(PAGE)


def test_reader_drops_non_verbatim():
    c = ReaderClient([], [{"quote": "Olivier Pomel is the CEO of Datadog.", "fields": ["ceo", "bogus"]},
                          {"quote": "Pomel leads Datadog as chief executive", "fields": ["ceo"]}])
    read = make_reader(c, "task", ["ceo", "hq"])
    snippets, meta = read("https://a.com", PAGE)
    assert [s["quote"] for s in snippets] == ["Olivier Pomel is the CEO of Datadog."]
    assert snippets[0]["fields"] == ["ceo"]  # unknown field names stripped
    assert meta["dropped_nonverbatim"] == 1 and meta["cost_usd"] > 0


def test_evidence_id_validation():
    lt = tools_factory(max_searches=2, max_fetches=1, max_deep=0, allowed_depths=["fast"], result_chars=500, fetch_chars=1000)
    lt.search("q", "fast"); lt.fetch("https://a.com")  # S1, P1 (no reader)
    ok = {"answer": "x", "data": None, "unanswerable": False, "citations": [{"field": "answer", "id": "S1"}]}
    assert validate_submission(ok, None, lt)[0] == []
    bad = {"answer": "x", "data": None, "unanswerable": False, "citations": [{"field": "answer", "id": "E9"},
                                                                             {"field": "answer", "id": "P1"}]}
    errs = validate_submission(bad, None, lt)[0]
    assert any("Unknown evidence id" in e for e in errs) and any("raw page" in e for e in errs)


SCHEMA = {"type": "object", "properties": {"ceo": {"type": ["string", "null"]}, "hq": {"type": ["string", "null"]}},
          "required": ["ceo", "hq"]}


def test_coverage_note_names_missing_fields_and_reader_cost_counted():
    script = [[{"type": "tool_use", "id": "f1", "name": "linkup_fetch", "input": {"url": "https://a.com"}}]]
    c = ReaderClient(script, [{"quote": "Olivier Pomel is the CEO of Datadog.", "fields": ["ceo"]}])
    r = run_agent("Who is the CEO and where is HQ?", "medium", SCHEMA, client=c, tools_factory=tools_factory)
    second = c.requests[1]
    notes = _harness_notes(second)
    assert len(notes) == 1 and "NO evidence yet: hq" in notes[0] and "ceo: E1" in notes[0]
    assert not any(isinstance(m, dict) and m.get("role") == "system" for m in second)  # never a trailing system msg
    last = second[-1]["content"]
    assert second[-1]["role"] == "user" and all(b["type"] == "tool_result" for b in last)  # no separate text block
    assert "[harness note]" in last[-1]["content"]  # note rides inside the last tool_result
    t = r["trace"]
    assert t["features"] == {"reader": True, "coverage": True, "list_mode": False}
    assert t["cost_usd"]["reader"] > 0 and t["coverage"][0]["missing"] == ["hq"]
    assert t["evidence"]["E1"]["fields"] == ["ceo"]


def test_flags_turn_reader_and_coverage_off():
    script = [[{"type": "tool_use", "id": "f1", "name": "linkup_fetch", "input": {"url": "https://a.com"}}]]
    c = ReaderClient(script, [])
    r = run_agent("q", "medium", SCHEMA, client=c, tools_factory=tools_factory, reader=False)
    assert r["trace"]["features"] == {"reader": False, "coverage": False, "list_mode": False}
    assert c.reader_requests == [] and "P1" in r["trace"]["evidence"]
