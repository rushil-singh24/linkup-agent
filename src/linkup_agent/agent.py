"""Linkup Agent: an open-source Exa-Agent-style research agent whose only web tools are
Linkup /search and /fetch.

    run_agent(query, effort="low"|"medium"|"high", output_schema=None, input_data=None) -> dict

Loop: Claude plans and calls linkup_search / linkup_fetch (in parallel when it wants),
the harness enforces per-effort caps, and the run ends when Claude calls submit_answer.
The harness validates that answer before accepting it: the data must match outputSchema,
every non-null field needs a citation, and every cited URL must be a page the agent actually
saw this run. A failed check goes back to Claude as a tool error (bounded repair attempts).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Any

import anthropic
import jsonschema
from dotenv import load_dotenv

from anthropic.types.beta import BetaMessage

from . import cache
from .linkup_tools import LinkupTools
from .spend import record_anthropic

load_dotenv()


@dataclass(frozen=True)
class EffortConfig:
    model: str
    effort: str  # Claude output_config.effort
    max_turns: int
    max_searches: int
    max_fetches: int
    max_deep: int
    depths: tuple[str, ...]
    result_chars: int
    fetch_chars: int
    verify: bool
    max_tokens: int


EFFORTS: dict[str, EffortConfig] = {
    "low": EffortConfig("claude-haiku-5-5", "low", max_turns=4, max_searches=3, max_fetches=1, max_deep=0,
                        depths=("fast",), result_chars=700, fetch_chars=6000, verify=False, max_tokens=8000),
    # medium tuned 2026-12-02 from measured cost: the unanswerable trap (task 29) spent $0.158 at 10 turns /
    # 8 searches vs the $0.10 Exa-price cap; normal tasks used <=5 turns and <=2 searches, so they are unaffected.
    "medium": EffortConfig("claude-sonnet-5-5", "medium", max_turns=7, max_searches=6, max_fetches=4, max_deep=0,
                           depths=("fast", "standard"), result_chars=1200, fetch_chars=15000, verify=False,
                           max_tokens=16000),
    "high": EffortConfig("claude-opus-5-5", "high", max_turns=20, max_searches=20, max_fetches=12, max_deep=3,
                         depths=("fast", "standard", "deep"), result_chars=1500, fetch_chars=30000, verify=True,
                         max_tokens=32000),
}

# $ per 1M tokens: input, output, cache read, cache write (5-min, 1.25x input)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
}
SERVER_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5"}
MAX_REPAIRS = 2
# Sonnet 5.5 repeatedly called "fetch" instead of "linkup_fetch" in early runs (tasks 2 and 14, medium);
# the intent is unambiguous, so route it and record the alias in the trace.
TOOL_ALIASES = {"fetch": "linkup_fetch", "search": "linkup_search", "web_fetch": "linkup_fetch",
                "web_search": "linkup_search"}

# Safety net, not a quality lever: per-run $ cap = Exa Agent's fixed price at the same effort.
# At SOFT_FRACTION of the cap (or the soft timeout) the agent is told to submit; at the cap (or the
# hard timeout) the loop stops. Limits are tuned so normal runs never reach it; the trace says if it fired.
COST_CAP = {"low": 0.025, "medium": 0.10, "high": 0.50}
SOFT_FRACTION = 0.8
SOFT_TIMEOUT_S = {"low": 60, "medium": 180, "high": 600}
HARD_TIMEOUT_FACTOR = 1.5

SYSTEM = """You are Linkup Agent, a web research agent. Today is {today}.

Your only sources are the tools linkup_search (web search) and linkup_fetch (read a full page).
Call linkup_search before answering unless you're certain the answer can't have changed since your training cutoff; for anything about current roles, latest releases, recent figures or rates, always search.

How to research:
- Write specific, keyword-rich search queries. Search in the language of the source most likely to hold the answer (e.g. French for a French company registry, German for a German address).
- Prefer primary and official sources (company sites, filings, regulators, registries, official statistics) over aggregators, and prefer the most recent dated source for anything that changes over time.
- Search snippets are partial. When a field depends on an exact figure, date or name, fetch the page that states it.
- Issue independent searches/fetches in parallel in one turn when you can.
{verify}
Finishing:
- End by calling submit_answer exactly once with your final answer. Never answer in plain text.
- Every claim needs a citation: a URL you actually received from a tool this run plus a short verbatim quote from that page that supports it.
- If the information is not publicly available or you could not find reliable evidence, set unanswerable=true and explain briefly. Do not guess; a confident wrong answer is worse than no answer.
- Your effort level is {effort}; you have {budget}. Spend it on what the answer needs, not more."""

VERIFY = """- Thoroughness is required at this effort level: before submitting, corroborate each field with a second independent source or with the primary source itself, and check that you have the most recent value. Note conflicts between sources and resolve them by recency and authority.
"""


def _tools(cfg: EffortConfig, output_schema: dict | None) -> list[dict]:
    search_props: dict[str, Any] = {
        "query": {"type": "string", "description": "Natural-language or keyword search query."},
        "depth": {"type": "string", "enum": list(cfg.depths),
                  "description": "fast: quickest. standard: default quality. deep: slower agentic search for hard "
                                 "or multi-hop queries (expensive, limited)."},
    }
    if cfg.model != "claude-haiku-5-5":
        search_props["include_domains"] = {"type": "array", "items": {"type": "string"},
                                           "description": "Optional: restrict results to these domains, e.g. ['sec.gov']."}
    data_desc = ("The structured result. MUST validate against this JSON Schema: " + json.dumps(output_schema)
                 if output_schema else "Leave null when no output schema was requested.")
    return [
        {
            "name": "linkup_search",
            "description": "Search the web with Linkup. Returns up to 10 results, each with title, URL and the relevant page text.",
            "input_schema": {"type": "object", "properties": search_props, "required": ["query", "depth"]},
        },
        {
            "name": "linkup_fetch",
            "description": "Fetch a web page with Linkup and return its content as markdown. Use for pages whose snippet "
                           "was not enough. Set render_js=true for JavaScript-heavy pages that come back empty.",
            "input_schema": {"type": "object", "properties": {
                "url": {"type": "string"}, "render_js": {"type": "boolean"}}, "required": ["url"]},
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer. Call once, at the end.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Concise natural-language answer."},
                    "data": {"type": ["object", "null"], "description": data_desc},
                    "citations": {
                        "type": "array",
                        "description": "One or more per field. field = the key path in data (e.g. 'ceo' or 'people.0.email'), "
                                       "or 'answer' when there is no schema.",
                        "items": {"type": "object", "properties": {
                            "field": {"type": "string"}, "url": {"type": "string"},
                            "quote": {"type": "string", "description": "Short verbatim text from the page."}},
                            "required": ["field", "url", "quote"]},
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "unanswerable": {"type": "boolean"},
                },
                "required": ["answer", "citations", "confidence", "unanswerable"],
            },
        },
    ]


def leaf_paths(obj: Any, prefix: str = "") -> list[str]:
    """Paths of non-null scalar leaves: {'a': {'b': 1}, 'c': [x, y]} -> ['a.b', 'c.0', 'c.1']."""
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in leaf_paths(v, f"{prefix}.{k}" if prefix else str(k))]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in leaf_paths(v, f"{prefix}.{i}" if prefix else str(i))]
    return [] if obj is None or obj == "" else [prefix]


def _covered(path: str, cited: set[str]) -> bool:
    # a citation on a parent path ("people.0") covers its leaves ("people.0.name")
    parts = path.split(".")
    return any(".".join(parts[:i]) in cited for i in range(1, len(parts) + 1))


def validate_submission(sub: dict, output_schema: dict | None, tools: LinkupTools) -> tuple[list[str], list[str]]:
    """Returns (errors that block acceptance, warnings recorded in the trace)."""
    errors, warnings = [], []
    data, cites = sub.get("data"), sub.get("citations") or []
    unanswerable = bool(sub.get("unanswerable"))
    if output_schema and not unanswerable:
        if data is None:
            errors.append("data is required because an output schema was requested.")
        else:
            try:
                jsonschema.validate(data, output_schema)
            except jsonschema.ValidationError as e:
                errors.append(f"data does not match the output schema: {e.message} at {list(e.absolute_path)}")
    if not unanswerable:
        if not cites:
            errors.append("At least one citation is required.")
        cited = {c.get("field", "") for c in cites}
        if output_schema and isinstance(data, (dict, list)):
            missing = [p for p in leaf_paths(data) if not _covered(p, cited)]
            if missing:
                errors.append(f"These fields have no citation: {missing}")
    for c in cites:
        url = c.get("url", "")
        if not tools.was_seen(url):
            errors.append(f"Citation URL was not returned by any tool this run: {url}. Cite only URLs you retrieved.")
        elif not tools.quote_supported(url, c.get("quote", "")):
            warnings.append(f"quote not found verbatim in retrieved text: field={c.get('field')} url={url}")
    return errors, warnings


def _usage_cost(model: str, u: Any) -> tuple[dict, float]:
    inp, out = getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    p = PRICES.get(model, PRICES["claude-opus-5-5"])
    cost = (inp * p[0] + out * p[1] + cr * p[2] + cw * p[3]) / 1e6
    return {"input": inp, "output": out, "cache_read": cr, "cache_write": cw}, cost


def llm_call(client: anthropic.Anthropic, kwargs: dict) -> tuple[BetaMessage, dict]:
    """One Claude call through the response cache. Live and cached paths both rebuild the message
    from its JSON dump, so the next request (and its cache key) is identical either way."""
    def call():
        with client.beta.messages.stream(**kwargs) as s:
            return s.get_final_message().model_dump(mode="json")
    value, meta = cache.cached_call("anthropic_messages", kwargs, call)
    return BetaMessage.model_validate(value), meta


def _run_single(query: str, effort: str, output_schema: dict | None, client: anthropic.Anthropic,
                tools_factory=None, cost_cap: float | None = None) -> dict:
    cfg = EFFORTS[effort]
    cap = COST_CAP[effort] if cost_cap is None else cost_cap
    soft_t, hard_t = SOFT_TIMEOUT_S[effort], SOFT_TIMEOUT_S[effort] * HARD_TIMEOUT_FACTOR
    safety: dict[str, Any] = {"cap_usd": cap, "soft_fired": None, "hard_fired": None}
    lt = (tools_factory or LinkupTools)(max_searches=cfg.max_searches, max_fetches=cfg.max_fetches,
                                        max_deep=cfg.max_deep, allowed_depths=list(cfg.depths),
                                        result_chars=cfg.result_chars, fetch_chars=cfg.fetch_chars)
    budget = f"{cfg.max_searches} searches ({cfg.max_deep} deep), {cfg.max_fetches} fetches and {cfg.max_turns} turns"
    system = SYSTEM.format(today=date.today().isoformat(), verify=VERIFY if cfg.verify else "",
                           effort=effort, budget=budget)
    user = f"Research task:\n{query}"
    if output_schema:
        user += f"\n\nReturn `data` matching this JSON Schema:\n{json.dumps(output_schema, indent=2)}"
    messages: list[dict] = [{"role": "user", "content": user}]
    tool_defs = _tools(cfg, output_schema)

    t0 = time.monotonic()
    llm_calls, events, warnings = [], [], []
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    llm_cost, llm_real_cost, repairs, final, stop = 0.0, 0.0, 0, None, "max_turns"
    turn_latency: list[float] = []  # per turn: Claude latency + slowest parallel tool call (original timings)
    nudged = False

    def spent() -> float:
        return llm_cost + lt.cost_usd

    spent_before_last, nudged_at = 0.0, None

    for turn in range(cfg.max_turns + MAX_REPAIRS + 1):
        if turn >= cfg.max_turns and repairs == 0:
            break  # out of turns and no submission is being repaired
        elapsed = sum(turn_latency)
        # predictive: would one more turn like the last one cross the soft line?
        next_turn = (spent() - spent_before_last) if turn else 0.0
        over_cost, over_time = spent() >= cap, elapsed >= hard_t
        if (over_cost or over_time) and nudged_at is not None and turn > nudged_at:
            # hard stop, but only after the agent has had one turn to answer
            safety["hard_fired"] = "cost" if over_cost else "time"
            stop = f"safety_stop_{safety['hard_fired']}"
            break
        if safety["soft_fired"] is None and (spent() + next_turn >= SOFT_FRACTION * cap or over_cost
                                             or elapsed >= soft_t or over_time):
            safety["soft_fired"] = "cost" if spent() + next_turn >= SOFT_FRACTION * cap or over_cost else "time"
            nudged_at = turn
            if messages[-1]["role"] == "user":
                messages.append({"role": "system", "content": "Budget nearly used: stop researching and call "
                                                              "submit_answer now with the best answer your evidence supports."})
        elif turn == cfg.max_turns - 1:
            messages.append({"role": "system", "content": "This is your last turn: call submit_answer now with the "
                                                          "best answer your evidence supports."})
        kwargs: dict[str, Any] = dict(model=cfg.model, max_tokens=cfg.max_tokens, system=system, tools=tool_defs,
                                      messages=messages, thinking={"type": "adaptive"},
                                      output_config={"effort": cfg.effort}, cache_control={"type": "ephemeral"})
        if cfg.model in SERVER_FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        spent_before_last = spent()
        resp, meta = llm_call(client, kwargs)
        served = resp.model
        tk, c = _usage_cost(served, resp.usage)
        for k in tokens:
            tokens[k] += tk[k]
        llm_cost += c
        llm_real_cost += 0.0 if meta["cached"] else c
        llm_calls.append({"turn": turn, "model": served, "latency_s": meta["latency_s"], "cached": meta["cached"],
                          "stop_reason": resp.stop_reason, "tokens": tk, "cost_usd": round(c, 6)})
        turn_latency.append(meta["latency_s"])
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            stop = "refusal"
            break
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            if nudged or resp.stop_reason not in ("end_turn", "max_tokens"):
                stop = f"no_submit:{resp.stop_reason}"
                text = "".join(b.text for b in resp.content if b.type == "text")
                final = {"answer": text, "data": None, "citations": [], "confidence": "low", "unanswerable": False}
                warnings.append("agent ended without submit_answer; used plain text")
                break
            nudged = True
            messages.append({"role": "user", "content": "Call submit_answer with your final answer."})
            continue

        def run_tool(b):
            name = TOOL_ALIASES.get(b.name, b.name)
            if name != b.name:
                events.append({"turn": turn, "tool": b.name, "aliased_to": name})
            if name == "linkup_search":
                out, err, rec = lt.search(b.input.get("query", ""), b.input.get("depth", cfg.depths[-1]),
                                          b.input.get("include_domains"))
            elif name == "linkup_fetch":
                out, err, rec = lt.fetch(b.input.get("url", ""), b.input.get("render_js", False))
            elif name == "submit_answer":
                return None  # handled below
            else:  # every tool_use must get a tool_result, even a hallucinated tool name
                events.append({"turn": turn, "tool": b.name, "input": b.input, "is_error": True, "unknown_tool": True})
                return {"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                        "content": f"Unknown tool '{b.name}'. Available tools: linkup_search, linkup_fetch, submit_answer."}, 0.0
            lat = rec.get("latency_s", 0.0)
            events.append({"turn": turn, "tool": b.name, "input": b.input, "is_error": err,
                           "latency_s": lat, "cached": rec.get("cached")})
            return {"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err}, lat

        with ThreadPoolExecutor(max_workers=6) as ex:
            results = [r for r in ex.map(run_tool, uses) if r is not None]
        tool_results = [r for r, _ in results]
        turn_latency[-1] += max((lat for _, lat in results), default=0.0)

        submits = [b for b in uses if b.name == "submit_answer"]
        for extra in submits[:-1]:
            tool_results.append({"type": "tool_result", "tool_use_id": extra.id, "is_error": True,
                                 "content": "Ignored: only the last submit_answer in a turn is evaluated."})
        if submits:
            sub = submits[-1].input
            errs, warns = validate_submission(sub, output_schema, lt)
            events.append({"turn": turn, "tool": "submit_answer", "errors": errs, "warnings": warns})
            if not errs or repairs >= MAX_REPAIRS:
                final, stop = sub, "submitted" if not errs else "submitted_with_errors"
                warnings += warns + [f"unresolved: {e}" for e in errs]
                break
            repairs += 1
            tool_results.append({"type": "tool_result", "tool_use_id": submits[-1].id, "is_error": True,
                                 "content": "Answer rejected:\n- " + "\n- ".join(errs) + "\nFix these and call submit_answer again."})
        messages.append({"role": "user", "content": tool_results})

    if final is None:
        final = {"answer": "", "data": None, "citations": [], "confidence": "low", "unanswerable": False}
        warnings.append(f"no answer produced ({stop})")

    linkup_cost = lt.cost_usd
    record_anthropic(llm_real_cost, note=f"{effort}:{query[:60]}")
    return {
        "query": query, "effort": effort, "model": cfg.model,
        "answer": final.get("answer"), "data": final.get("data"), "citations": final.get("citations", []),
        "confidence": final.get("confidence"), "unanswerable": final.get("unanswerable", False),
        "trace": {
            "stop": stop, "turns": len(llm_calls), "repairs": repairs,
            "latency_s": round(sum(turn_latency), 3),  # original timings, cache replays excluded
            "wall_s": round(time.monotonic() - t0, 3),  # this execution (fast on cache hits)
            "tool_calls": lt.calls, "tool_events": events, "llm_calls": llm_calls,
            "n_searches": lt.n_search, "n_deep": lt.n_deep, "n_fetches": lt.n_fetch,
            "tokens": tokens,
            "cost_usd": {"llm": round(llm_cost, 6), "linkup": linkup_cost, "total": round(llm_cost + linkup_cost, 6)},
            "real_spend_usd": {"llm": round(llm_real_cost, 6), "linkup": lt.real_cost_usd},
            "warnings": warnings,
            "safety": dict(safety, overshoot_usd=round(max(0.0, llm_cost + linkup_cost - cap), 6)),
        },
    }


def run_agent(query: str, effort: str = "medium", output_schema: dict | None = None,
              input_data: list[dict] | None = None, max_parallel_rows: int = 4,
              client: anthropic.Anthropic | None = None, tools_factory=None, cost_cap: float | None = None) -> dict:
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {list(EFFORTS)}")
    client = client or anthropic.Anthropic()
    if not input_data:
        return _run_single(query, effort, output_schema, client, tools_factory, cost_cap)

    # input.data: research each row independently (in parallel), then merge.
    def one(row):
        q = f"{query}\n\nRow to research/enrich (use these values to identify the entity):\n{json.dumps(row)}"
        return _run_single(q, effort, output_schema, client, tools_factory, cost_cap)  # cap applies per row

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_parallel_rows) as ex:
        rows = list(ex.map(one, input_data))
    # original-timing latency: rows dispatched in order onto max_parallel_rows workers (makespan)
    workers = [0.0] * max_parallel_rows
    for r in rows:
        i = workers.index(min(workers))
        workers[i] += r["trace"]["latency_s"]
    tok = {k: sum(r["trace"]["tokens"][k] for r in rows) for k in rows[0]["trace"]["tokens"]}
    cost = {k: round(sum(r["trace"]["cost_usd"][k] for r in rows), 6) for k in ("llm", "linkup", "total")}
    return {
        "query": query, "effort": effort, "model": EFFORTS[effort].model,
        "answer": f"Enriched {len(rows)} rows.",
        "data": {"rows": [{"input": row, "output": r["data"], "answer": r["answer"], "unanswerable": r["unanswerable"]}
                          for row, r in zip(input_data, rows)]},
        "citations": [dict(c, field=f"rows.{i}.output.{c.get('field')}") for i, r in enumerate(rows) for c in r["citations"]],
        "confidence": None, "unanswerable": all(r["unanswerable"] for r in rows),
        "trace": {"stop": "rows_done", "latency_s": round(max(workers), 3), "wall_s": round(time.monotonic() - t0, 3),
                  "tokens": tok, "cost_usd": cost,
                  "real_spend_usd": {k: round(sum(r["trace"]["real_spend_usd"][k] for r in rows), 6) for k in ("llm", "linkup")},
                  "n_searches": sum(r["trace"]["n_searches"] for r in rows),
                  "n_fetches": sum(r["trace"]["n_fetches"] for r in rows),
                  "rows": [r["trace"] for r in rows]},
    }
