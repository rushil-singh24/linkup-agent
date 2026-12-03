"""Safety net: soft nudge then hard stop on cost; nothing fires on a normal cheap run."""

import httpx
from anthropic.types.beta import BetaMessage

from linkup_agent.agent import run_agent
from linkup_agent.linkup_tools import LinkupTools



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

def msg(i, content, in_tok, out_tok, stop="tool_use"):
    return BetaMessage.model_validate({
        "id": f"m{i}", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": content, "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok}})


def search_block(i):
    return [{"type": "tool_use", "id": f"t{i}", "name": "linkup_search", "input": {"query": f"q{i}", "depth": "fast"}}]


class FakeClient:
    """Each call: keep searching until told to submit (system nudge present), then submit."""

    def __init__(self, in_tok=0, out_tok=0):
        self.n, self.in_tok, self.out_tok, self.seen_nudge = 0, in_tok, out_tok, False
        outer = self

        class _Stream:
            def __init__(self, kwargs): self.kwargs = kwargs
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def get_final_message(self):
                outer.n += 1
                nudged = bool(_harness_notes(self.kwargs["messages"]))
                outer.seen_nudge |= nudged
                if nudged:
                    return msg(outer.n, [{"type": "tool_use", "id": f"s{outer.n}", "name": "submit_answer", "input": {
                        "answer": "ans", "data": None, "confidence": "low", "unanswerable": False,
                        "citations": [{"field": "answer", "url": "https://a.com", "quote": "c"}]}}],
                        outer.in_tok, outer.out_tok)
                return msg(outer.n, search_block(outer.n), outer.in_tok, outer.out_tok)

        class _Messages:
            def stream(self, **kwargs): return _Stream(kwargs)

        class _Beta:
            messages = _Messages()

        self.beta = _Beta()


def tools_factory(**kw):
    def handler(req):
        return httpx.Response(200, json={"results": [{"name": "n", "url": "https://a.com", "content": "c"}]})
    return LinkupTools(**kw, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_cost_cap_soft_nudge_then_submit():
    # haiku: 40k input tokens * $0.10/M = $0.004 per call + $0.005 per search -> crosses 80% of $0.025 on turn 3
    c = FakeClient(in_tok=40_000)
    r = run_agent("q", "low", client=c, tools_factory=tools_factory)
    s = r["trace"]["safety"]
    assert s["soft_fired"] == "cost" and s["hard_fired"] is None
    assert r["trace"]["stop"] == "submitted" and c.seen_nudge


class StubbornClient(FakeClient):
    """Ignores the nudge and keeps searching."""

    def __init__(self, **kw):
        super().__init__(**kw)
        inner = self.beta.messages.stream
        outer = self

        def stream(**kwargs):
            kwargs = dict(kwargs, messages=_strip_notes(kwargs["messages"]))
            outer.seen_nudge = True
            return inner(**kwargs)
        self.beta.messages.stream = stream


def test_hard_stop_only_after_a_chance_to_answer():
    # cap below one call's cost: soft nudge at turn 1, agent ignores it, hard stop at turn 2
    r = run_agent("q", "low", client=StubbornClient(in_tok=40_000), tools_factory=tools_factory, cost_cap=0.001)
    s = r["trace"]["safety"]
    assert s["soft_fired"] == "cost" and s["hard_fired"] == "cost"
    assert r["trace"]["stop"] == "safety_stop_cost" and r["trace"]["turns"] == 2
    assert s["overshoot_usd"] > 0  # bounded overshoot is recorded, not hidden


def test_big_jump_still_gets_an_answer():
    # one turn jumps from under 80% straight past the cap: agent is nudged and still submits
    r = run_agent("q", "low", client=FakeClient(in_tok=150_000), tools_factory=tools_factory)
    assert r["trace"]["safety"]["soft_fired"] == "cost" and r["trace"]["stop"] == "submitted"


def test_run_well_under_cap_never_triggers():
    # note: at low effort, 3 searches ($0.015) + a predicted 4th turn does cross 80% of $0.025,
    # so "well under" here means a cap far above the run's spend
    r = run_agent("q", "low", client=FakeClient(in_tok=100), tools_factory=tools_factory, cost_cap=1.0)
    s = r["trace"]["safety"]
    assert s["soft_fired"] is None and s["hard_fired"] is None


class ScriptedClient(FakeClient):
    """Returns a fixed sequence of assistant contents, then submits; records every request's messages."""

    def __init__(self, script):
        super().__init__()
        self.script, self.requests = list(script), []
        outer = self

        class _S:
            def __init__(self, kw): self.kw = kw
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def get_final_message(self):
                outer.requests.append(list(self.kw["messages"]))  # snapshot: the agent keeps appending
                outer.n += 1
                content = outer.script.pop(0) if outer.script else [{"type": "tool_use", "id": f"s{outer.n}", "name": "submit_answer",
                    "input": {"answer": "a", "data": None, "confidence": "low", "unanswerable": True, "citations": []}}]
                return msg(outer.n, content, 10, 10)
        self.beta.messages.stream = lambda **kw: _S(kw)


def _every_tool_use_answered(requests):
    for msgs in requests:
        for i, m in enumerate(msgs):
            if m.get("role") == "user":
                assert m["content"], f"empty user message at {i}"
            if m.get("role") == "assistant":
                ids = {getattr(b, "id", None) for b in m["content"] if getattr(b, "type", None) == "tool_use"}
                if ids and i + 1 < len(msgs):
                    nxt = msgs[i + 1]["content"]
                    got = {b["tool_use_id"] for b in nxt if isinstance(b, dict) and b.get("type") == "tool_result"}
                    assert ids <= got, f"tool_use ids without result: {ids - got}"


def test_alias_routes_bare_fetch():
    c = ScriptedClient([[{"type": "tool_use", "id": "x0", "name": "fetch", "input": {"url": "https://a.com"}}]])
    r = run_agent("q", "low", client=c, tools_factory=tools_factory)
    _every_tool_use_answered(c.requests)
    assert r["trace"]["n_fetches"] == 1
    assert any(e.get("aliased_to") == "linkup_fetch" for e in r["trace"]["tool_events"])


def test_unknown_tool_name_gets_error_result():
    c = ScriptedClient([[{"type": "tool_use", "id": "x1", "name": "browse", "input": {"url": "https://a.com"}}]])
    r = run_agent("q", "low", client=c, tools_factory=tools_factory)
    _every_tool_use_answered(c.requests)
    assert r["trace"]["stop"] == "submitted"


def test_duplicate_submits_all_get_results():
    bad = {"answer": "a", "data": None, "confidence": "low", "unanswerable": False, "citations": []}  # rejected: no citations
    c = ScriptedClient([[{"type": "tool_use", "id": "s_a", "name": "submit_answer", "input": bad},
                         {"type": "tool_use", "id": "s_b", "name": "submit_answer", "input": bad}]])
    run_agent("q", "low", client=c, tools_factory=tools_factory)
    _every_tool_use_answered(c.requests)


def test_llm_call_retries_empty_content(monkeypatch):
    from types import SimpleNamespace
    from linkup_agent import agent
    msgs = [{"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "content": [],
             "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}},
            {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
             "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
             "usage": {"input_tokens": 1, "output_tokens": 1}}]

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return SimpleNamespace(model_dump=lambda mode=None: msgs.pop(0))
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream())))
    m, meta = agent.llm_call(client, {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "x"}]})
    assert m.content[0].text == "ok" and not msgs


def test_with_note_goes_inside_last_tool_result():
    from linkup_agent.agent import _with_note
    m = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "r1"},
                                     {"type": "tool_result", "tool_use_id": "b", "content": [{"type": "text", "text": "r2"}]}]}
    out = _with_note(m, "[harness note] hi")
    assert [b["type"] for b in out["content"]] == ["tool_result", "tool_result"]
    assert out["content"][0]["content"] == "r1" and out["content"][1]["content"][-1]["text"] == "[harness note] hi"
    assert m["content"][1]["content"] == [{"type": "text", "text": "r2"}]  # original not mutated
    assert _with_note({"role": "user", "content": "q"}, "n")["content"][-1] == {"type": "text", "text": "n"}
