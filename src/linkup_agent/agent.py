"""Linkup Agent: an open-source Exa-Agent-style research agent whose only web tools are
Linkup /search and /fetch.

    run_agent(query, effort="low"|"medium"|"high", output_schema=None, input_data=None) -> dict

Loop: Claude plans and calls linkup_search / linkup_fetch (in parallel when it wants),
the harness enforces per-effort caps, and the run ends when Claude calls submit_answer.

Evidence ids: every search result (S#), reader passage (E#) and raw page (P#) has an id; the
agent cites ids and the harness resolves them to URL + quote. At medium/high a Haiku reader
turns each fetched page into verbatim, field-tagged passages, so the main model never reads
raw pages, and after each round the harness tells the agent which fields still lack evidence.

The harness validates the answer before accepting it: data must match outputSchema, every
non-null field needs a citation, and every cited id must exist (or cited URL be retrieved).
A failed check goes back to Claude as a tool error (bounded repair attempts).
"""

from __future__ import annotations

import json
import re
import os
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
from .linkup_tools import is_aggregator, LinkupTools
from .reader import make_reader
from .verifier import TOOL as VERIFY_TOOL, make_verifier
from .pricing import PRICES, usage_cost as _usage_cost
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
    reader: bool = False    # Haiku reads fetched pages, main model sees passages only
    coverage: bool = False  # after each round, tell the agent which fields lack evidence
    max_raw: int = 0        # raw-page escape hatch when the reader is on
    min_searches: int = 0   # depth floor: submit_answer is rejected until this many searches succeeded
    min_fetches: int = 0    # ... and this many fetches (see depth_status for the waivers)


EFFORTS: dict[str, EffortConfig] = {
    "low": EffortConfig("claude-haiku-5-5", "low", max_turns=4, max_searches=3, max_fetches=1, max_deep=0,
                        depths=("fast",), result_chars=700, fetch_chars=6000, verify=False, max_tokens=8000,
                        min_searches=1, min_fetches=0),
    # medium tuned 2026-12-02 from measured cost: the unanswerable trap (task 29) spent $0.158 at 10 turns /
    # 8 searches vs the $0.10 Exa-price cap; normal tasks used <=5 turns and <=2 searches, so they are unaffected.
    "medium": EffortConfig("claude-sonnet-5-5", "medium", max_turns=7, max_searches=6, max_fetches=4, max_deep=0,
                           depths=("fast", "standard"), result_chars=1200, fetch_chars=15000, verify=False,
                           max_tokens=16000, reader=True, coverage=True, min_searches=3, min_fetches=1),
    "high": EffortConfig("claude-opus-5-5", "high", max_turns=20, max_searches=20, max_fetches=12, max_deep=3,
                         depths=("fast", "standard", "deep"), result_chars=1500, fetch_chars=30000, verify=True,
                         max_tokens=32000, reader=True, coverage=True, max_raw=2, min_searches=6, min_fetches=3),
}

# Depth floors (min_searches / min_fetches above). Before them, effort only set maximums and measured depth was
# flat: low and medium both averaged ~1.3 searches and ~0.1 fetches (README, "Effort levels"). The floor is a depth
# guarantee, not a quality claim: it did not move accuracy in the benchmark.


def depth_status(cfg: EffortConfig, lt, turn: int, safety: dict) -> dict:
    """Has the run done the minimum research for its effort level?

    Only calls that succeeded count (a failed call reduces the count, it does not waive the floor). The floor is
    waived, with the reason recorded, when the safety stop or turn limit fires, or when the budget for a kind of
    call is used up so the floor can no longer be reached."""
    ok_s, ok_f = lt.ok_searches, lt.ok_fetches
    need_s, need_f = max(cfg.min_searches - ok_s, 0), max(cfg.min_fetches - ok_f, 0)
    waived = None
    if need_s or need_f:
        if safety.get("hard_fired") or safety.get("soft_fired"):
            waived = f"safety_{safety.get('hard_fired') or safety.get('soft_fired')}"
        elif turn >= cfg.max_turns - 1:
            waived = "turn_limit"
        elif (need_s and lt.n_search >= lt.max_searches) or (need_f and lt.n_fetch >= lt.max_fetches):
            waived = "budget_exhausted"
    return {"min_searches": cfg.min_searches, "min_fetches": cfg.min_fetches, "ok_searches": ok_s, "ok_fetches": ok_f,
            "failed_searches": lt.n_search - ok_s, "failed_fetches": lt.n_fetch - ok_f,
            "met": not (need_s or need_f), "short_by": {"searches": need_s, "fetches": need_f}, "waived": waived}


def depth_error(d: dict, effort: str) -> str | None:
    if d["met"] or d["waived"]:
        return None
    parts = [f"{n} more successful {k}" for k, n in (("searches", d["short_by"]["searches"]),
                                                       ("fetches", d["short_by"]["fetches"])) if n]
    return (f"Research depth: effort={effort} requires at least {d['min_searches']} successful searches and "
            f"{d['min_fetches']} fetches before you submit; you have {d['ok_searches']} and {d['ok_fetches']}. "
            f"Do {' and '.join(parts)} (aim them at the fields you are least sure of), then submit.")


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
{reader_note}
- Issue independent searches/fetches in parallel in one turn when you can.
{verify}
Finishing:
- End by calling submit_answer exactly once with your final answer. Never answer in plain text.
- Every claim needs a citation by evidence id. Each search result, extracted passage and page you receive is labeled with an id like [S3], [E7] or [P2]; cite that id for each field. When citing a whole page (P#), also give a short verbatim quote from it.
- If the information is not publicly available or you could not find reliable evidence, set unanswerable=true and explain briefly. Do not guess; a confident wrong answer is worse than no answer.
- Your effort level is {effort}; you have {budget}.{minimum} Spend the rest on what the answer needs, not more."""

READER_NOTE = """- linkup_fetch does not return the raw page: a reader extracts the verbatim passages relevant to your task, labeled [E#] and tagged with the fields they support. If it found nothing relevant, try another source.{raw}
"""

VERIFY = """- Thoroughness is required at this effort level: before submitting, corroborate each field with a second independent source or with the primary source itself, and check that you have the most recent value. Note conflicts between sources and resolve them by recency and authority.
"""


# ---- list mode -------------------------------------------------------------------------------
# Diagnosis (docs/listbuild_diagnosis.md): on list tasks the agent stopped after one discovery search and
# built items from aggregator/listing snippets. List mode = discover, then verify each item on its own
# source, enforced at submit time. Budgets are per item; the Exa-price cost cap still applies.
LIST_BUDGET = {"low": dict(max_turns=5, max_searches=4, max_fetches=1),
               "medium": dict(max_turns=10, max_searches=12, max_fetches=6),
               "high": dict(max_turns=24, max_searches=30, max_fetches=16)}
LIST_REPAIRS = 3

LIST_NOTE_VERIFY = """
This is a LIST task: `{field}` must hold up to {n} items, and every item must satisfy every requirement in the task.
1. Discover: 1-2 broad searches to collect about {n2} candidates. Listing pages, directories, "top N" articles and
   funding trackers are fine for finding candidates.
2. Verify: call verify_candidates ONCE with all candidates (name + the exact values you would report). The harness
   searches each candidate on its own and checks every claim, returning SUPPORTED / CONTRADICTED / NOT FOUND with
   evidence ids. Keep candidates whose claims are supported and that meet the requirements; drop contradicted ones;
   for a NOT FOUND claim either run one targeted search/fetch or drop the candidate. Use the verified values.
Return fewer items rather than unverified ones. Cite each item at item level (e.g. "{field}.0.amount") with the
[E#] ids from verification. Each item needs at least one citation that is not an aggregator/listing page.
"""

LIST_NOTE = """
This is a LIST task: `{field}` must hold up to {n} items, and every item must satisfy every requirement in the task.
Work in two phases:
1. Discover: 1-2 broad searches to collect about {n2} candidates. Listing pages, directories, "top N" articles and
   funding trackers are fine for finding candidates.
2. Verify: for EACH candidate, run its own targeted search in parallel in one turn (candidate name + the facts the
   task asks for), and prefer the candidate's own announcement, official page, filing or a dedicated news article.
   Fetch the page when the snippet does not state every required fact (date, amount, role, ID ...).
Then keep only verified candidates; return fewer items rather than unverified ones.
Citations: cite each item at item level, e.g. field "{field}.0.amount" or "{field}.0", with evidence about THAT item.
Each item needs at least one citation that is not an aggregator/listing page (directories, paginated feeds,
"top N" lists, funding trackers): those may support discovery, not be an item's only source.
"""


def list_field(output_schema: dict | None) -> tuple[str, int] | None:
    """(field, maxItems) when the schema asks for a list of objects, else None."""
    for name, prop in ((output_schema or {}).get("properties") or {}).items():
        if isinstance(prop, dict) and prop.get("type") == "array" and (prop.get("items") or {}).get("type") == "object":
            return name, int(prop.get("maxItems") or 5)
    return None


def _item_index(field: str, lf: str) -> int | None:
    m = re.match(rf"^{re.escape(lf)}(?:\.|\[)(\d+)", field or "")
    return int(m.group(1)) if m else None


def validate_list_items(sub: dict, lf: str, tools: LinkupTools) -> list[str]:
    """Each item needs item-level citations, and at least one from a non-aggregator source."""
    data = sub.get("data") or {}
    items = data.get(lf) if isinstance(data, dict) else None
    if sub.get("unanswerable") or not isinstance(items, list):
        return []
    per_item: dict[int, list[str]] = {}
    for c in sub.get("citations") or []:
        i = _item_index(c.get("field", ""), lf)
        if i is None:
            continue
        ev = tools.get(c["id"]) if c.get("id") else None
        per_item.setdefault(i, []).append(ev.url if ev else c.get("url", ""))
    errors = []
    no_cite = [i for i in range(len(items)) if i not in per_item]
    agg_only = [i for i in range(len(items)) if i in per_item and all(is_aggregator(u) for u in per_item[i])]
    if no_cite:
        errors.append(f"List items {no_cite} have no item-level citation (cite e.g. '{lf}.{no_cite[0]}.<field>').")
    if agg_only:
        errors.append(f"List items {agg_only} are cited only to aggregator/listing pages. Verify each with its own "
                      f"search or fetch (official page, announcement, dedicated article), or drop the item.")
    return errors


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
    fetch_props: dict[str, Any] = {"url": {"type": "string"}, "render_js": {"type": "boolean"}}
    if cfg.reader:
        fetch_desc = ("Fetch a web page with Linkup. Returns the verbatim passages relevant to your task, each with an "
                      "evidence id [E#]. Set render_js=true for JavaScript-heavy pages that come back empty.")
        if cfg.max_raw:
            fetch_props["raw"] = {"type": "boolean", "description": f"Return the raw page instead of extracted passages "
                                                                   f"(limited to {cfg.max_raw} per run)."}
    else:
        fetch_desc = ("Fetch a web page with Linkup and return its content as markdown, labeled with an evidence id [P#]. "
                      "Set render_js=true for JavaScript-heavy pages that come back empty.")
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
            "description": fetch_desc,
            "input_schema": {"type": "object", "properties": fetch_props, "required": ["url"]},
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
                                       "or 'answer' when there is no schema. id = the evidence id that supports it.",
                        "items": {"type": "object", "properties": {
                            "field": {"type": "string"}, "id": {"type": "string", "description": "Evidence id, e.g. S3, E7, P2."},
                            "quote": {"type": "string", "description": "Short verbatim text from that evidence. Required for P# ids."}},
                            "required": ["field", "id"]},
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
        if c.get("id"):
            ev = tools.get(c["id"])
            if ev is None:
                errors.append(f"Unknown evidence id {c['id']!r} (field {c.get('field')}). Cite ids shown in tool results.")
            elif ev.kind == "page" and not c.get("quote"):
                errors.append(f"Citing a raw page ({ev.id}) needs a short verbatim quote (field {c.get('field')}).")
            elif c.get("quote") and not tools.quote_in(ev, c["quote"]):
                warnings.append(f"quote not found verbatim in {ev.id}: field={c.get('field')}")
            continue
        url = c.get("url", "")
        if not tools.was_seen(url):
            errors.append(f"Citation URL was not returned by any tool this run: {url}. Cite only URLs you retrieved.")
        elif not tools.quote_supported(url, c.get("quote", "")):
            warnings.append(f"quote not found verbatim in retrieved text: field={c.get('field')} url={url}")
    return errors, warnings


def resolve_citations(cites: list[dict], tools: LinkupTools) -> list[dict]:
    """Evidence ids -> {field, id, url, quote}. The quote is the agent's if given, else the evidence text."""
    out = []
    for c in cites or []:
        ev = tools.get(c.get("id", "")) if c.get("id") else None
        if ev is not None:
            out.append({"field": c.get("field"), "id": ev.id, "url": ev.url,
                        "quote": c.get("quote") or ev.text[:400], "kind": ev.kind})
        else:
            out.append({"field": c.get("field"), "id": c.get("id"), "url": c.get("url"), "quote": c.get("quote"), "kind": None})
    return out


def schema_fields(output_schema: dict | None) -> list[str]:
    props = (output_schema or {}).get("properties")
    return list(props) if isinstance(props, dict) and props else ["answer"]


def _with_note(msg: dict, note: str) -> dict:
    """Append a harness note to a user message: inside its last tool_result if it has one, else as text."""
    content = msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}]
    content = [dict(b) if isinstance(b, dict) else b for b in content]
    for b in reversed(content):
        if isinstance(b, dict) and b.get("type") == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list):
                b["content"] = list(inner) + [{"type": "text", "text": note}]
            else:
                b["content"] = f"{inner or ''}\n\n{note}"
            return {"role": "user", "content": content}
    return {"role": "user", "content": content + [{"type": "text", "text": note}]}


def llm_call(client: anthropic.Anthropic, kwargs: dict) -> tuple[BetaMessage, dict]:
    """One Claude call through the response cache. Live and cached paths both rebuild the message
    from its JSON dump, so the next request (and its cache key) is identical either way."""
    def call():
        for attempt in range(3):
            events = []
            with client.beta.messages.stream(**kwargs) as s:
                if os.environ.get("LINKUP_AGENT_DEBUG_EMPTY") == "1":  # capture raw events for diagnosis
                    events = [ev.model_dump(mode="json") if hasattr(ev, "model_dump") else str(ev) for ev in s]
                msg = s.get_final_message().model_dump(mode="json")
            if not msg.get("content") and events:
                dbg = cache.REPO_ROOT / "results" / "debug_empty_message.json"
                dbg.write_text(json.dumps({"request_tail": kwargs["messages"][-2:], "events": events, "kwargs": kwargs}, default=cache._default))
            # Seen twice in ~1,500 calls: stop_reason "tool_use" with an empty content list. Treat as a
            # transient API fault: retry, and never cache it (cost of the empty attempt is not counted).
            if msg.get("content"):
                return msg
        raise RuntimeError("Anthropic returned an empty message 3 times")
    value, meta = cache.cached_call("anthropic_messages", kwargs, call)
    return BetaMessage.model_validate(value), meta


def _run_single(query: str, effort: str, output_schema: dict | None, client: anthropic.Anthropic,
                tools_factory=None, cost_cap: float | None = None, reader: bool | None = None,
                coverage: bool | None = None, list_mode: bool | str = False) -> dict:
    """list_mode: False | True/"verify" (code-driven per-item verification) | "manual" (first version:
    per-item searches by the agent itself, kept for reproducing earlier runs)."""
    cfg = EFFORTS[effort]
    lst = list_field(output_schema) if list_mode else None
    list_kind = ("verify" if list_mode is True else list_mode) if lst else None
    if lst:
        cfg = EffortConfig(**{**cfg.__dict__, **LIST_BUDGET[effort]})
    use_reader = cfg.reader if reader is None else reader
    use_coverage = (cfg.coverage if coverage is None else coverage) and use_reader and not lst  # per-field is wrong for lists
    fields = schema_fields(output_schema)
    cap = COST_CAP[effort] if cost_cap is None else cost_cap
    soft_t, hard_t = SOFT_TIMEOUT_S[effort], SOFT_TIMEOUT_S[effort] * HARD_TIMEOUT_FACTOR
    safety: dict[str, Any] = {"cap_usd": cap, "soft_fired": None, "hard_fired": None}
    lt = (tools_factory or LinkupTools)(max_searches=cfg.max_searches, max_fetches=cfg.max_fetches,
                                        max_deep=cfg.max_deep, allowed_depths=list(cfg.depths),
                                        result_chars=cfg.result_chars, fetch_chars=cfg.fetch_chars,
                                        max_raw=cfg.max_raw if use_reader else 0)

    def open_fields() -> list[str]:
        return [f for f, ids in lt.field_coverage(fields).items() if not ids]

    if use_reader:
        lt.reader = make_reader(client, query, fields, open_fields)
    cfg_eff = cfg if use_reader == cfg.reader else EffortConfig(**{**cfg.__dict__, "reader": use_reader,
                                                                   "max_raw": cfg.max_raw if use_reader else 0})
    budget = f"{cfg.max_searches} searches ({cfg.max_deep} deep), {cfg.max_fetches} fetches and {cfg.max_turns} turns"
    raw_note = (f" To read a whole page instead, call linkup_fetch with raw=true (max {cfg.max_raw} per run)."
                if cfg_eff.max_raw else "")
    minimum = (f" Before submitting you must complete at least {cfg.min_searches} successful searches"
               f"{f' and {cfg.min_fetches} fetches' if cfg.min_fetches else ''}; a submission with less is rejected.")
    system = SYSTEM.format(today=date.today().isoformat(), verify=VERIFY if cfg.verify else "",
                           effort=effort, budget=budget, minimum=minimum,
                           reader_note=READER_NOTE.format(raw=raw_note) if use_reader else "")
    if lst:
        note = LIST_NOTE_VERIFY if list_kind == "verify" else LIST_NOTE
        system += note.format(field=lst[0], n=lst[1], n2=2 * lst[1])
    max_repairs = LIST_REPAIRS if lst else MAX_REPAIRS
    user = f"Research task:\n{query}"
    if output_schema:
        user += f"\n\nReturn `data` matching this JSON Schema:\n{json.dumps(output_schema, indent=2)}"
    messages: list[dict] = [{"role": "user", "content": user}]
    tool_defs = _tools(cfg_eff, output_schema)
    verifier = None
    if list_kind == "verify":
        tool_defs = tool_defs[:2] + [VERIFY_TOOL] + tool_defs[2:]
        verifier = make_verifier(client, query, lst[0], lt, cfg.depths[-1])

    t0 = time.monotonic()
    llm_calls, events, warnings = [], [], []
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    llm_cost, llm_real_cost, repairs, final, stop = 0.0, 0.0, 0, None, "max_turns"
    turn_latency: list[float] = []  # per turn: Claude latency + slowest parallel tool call (original timings)
    nudged = False

    def spent() -> float:
        return llm_cost + lt.cost_usd + lt.reader_cost_usd

    spent_before_last, nudged_at = 0.0, None
    coverage_log: list[dict] = []
    pending_note: str | None = None  # coverage note from the previous round, merged into one harness note

    for turn in range(cfg.max_turns + max_repairs + 1):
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
        notes = [pending_note] if pending_note else []
        pending_note = None
        if safety["soft_fired"] is None and (spent() + next_turn >= SOFT_FRACTION * cap or over_cost
                                             or elapsed >= soft_t or over_time):
            safety["soft_fired"] = "cost" if spent() + next_turn >= SOFT_FRACTION * cap or over_cost else "time"
            nudged_at = turn
            notes = ["Budget nearly used: stop researching and call submit_answer now with the best answer "
                     "your evidence supports."]
        elif turn == cfg.max_turns - 1:
            notes = ["This is your last turn: call submit_answer now with the best answer your evidence supports."]
        if notes and messages[-1]["role"] == "user":
            # Harness notes are appended INSIDE the last tool_result. Two placements made the API return the
            # model's next tool call as an EMPTY message (stop_reason tool_use, no blocks), reproduced 2/2 each
            # on 2026-12-03: a trailing {"role": "system"} message, and a separate text block after the tool
            # results. The same text inside the tool_result returned the call 2/2 (results/debug_empty_message.json).
            messages[-1] = _with_note(messages[-1], "[harness note] " + "\n".join(notes))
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
                out, err, rec = lt.fetch(b.input.get("url", ""), b.input.get("render_js", False),
                                         bool(b.input.get("raw", False)))
            elif name == "verify_candidates" and verifier is not None:
                out, err, rec = verifier(b.input.get("candidates") or [])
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
            if lst:
                errs += validate_list_items(sub, lst[0], lt)
            dstat = depth_status(cfg, lt, turn, safety)
            derr = depth_error(dstat, effort)
            events.append({"turn": turn, "tool": "submit_answer", "errors": errs + ([derr] if derr else []),
                           "warnings": warns})
            if not (errs or derr) or repairs >= max_repairs or safety["hard_fired"]:
                final, stop = sub, "submitted" if not errs else "submitted_with_errors"
                warnings += warns + [f"unresolved: {e}" for e in errs]
                if derr:  # repairs ran out: keep the answer, record that the floor was not reached
                    warnings.append(f"depth floor not met after {repairs} repairs: {derr}")
                break
            repairs += 1
            tool_results.append({"type": "tool_result", "tool_use_id": submits[-1].id, "is_error": True,
                                 "content": "Answer rejected:\n- " + "\n- ".join(errs + ([derr] if derr else []))
                                 + "\nFix these and call submit_answer again."})
        messages.append({"role": "user", "content": tool_results})
        if lst and not submits:
            primary = {e.url for e in lt.evidence.values() if not is_aggregator(e.url)}
            pending_note = (f"List progress: {lt.n_search} searches and {lt.n_fetch} fetches used; evidence from "
                            f"{len(primary)} non-aggregator pages so far for up to {lst[1]} items. Verify each "
                            f"candidate on its own source before submitting.")
        if use_coverage:
            cov = lt.field_coverage(fields)
            missing = [f for f, ids in cov.items() if not ids]
            coverage_log.append({"turn": turn, "covered": {f: ids for f, ids in cov.items() if ids}, "missing": missing})
            if missing:
                have = "; ".join(f"{f}: {', '.join(ids)}" for f, ids in cov.items() if ids) or "none"
                pending_note = (f"Evidence status. Fields with tagged evidence: {have}. Fields with NO evidence yet: "
                                f"{', '.join(missing)}. Aim your next searches/fetches at the missing fields "
                                f"(search results [S#] are untagged, so a field may already be answered by one).")

    if final is None:
        final = {"answer": "", "data": None, "citations": [], "confidence": "low", "unanswerable": False}
        warnings.append(f"no answer produced ({stop})")

    linkup_cost = lt.cost_usd
    reader_cost, reader_real = lt.reader_cost_usd, lt.reader_real_cost_usd
    record_anthropic(llm_real_cost + reader_real, note=f"{effort}:{query[:60]}")
    total = llm_cost + reader_cost + linkup_cost
    return {
        "query": query, "effort": effort, "model": cfg.model,
        "answer": final.get("answer"), "data": final.get("data"),
        "citations": resolve_citations(final.get("citations", []), lt),
        "confidence": final.get("confidence"), "unanswerable": final.get("unanswerable", False),
        "trace": {
            "stop": stop, "turns": len(llm_calls), "repairs": repairs,
            "latency_s": round(sum(turn_latency), 3),  # original timings, cache replays excluded
            "wall_s": round(time.monotonic() - t0, 3),  # this execution (fast on cache hits)
            "tool_calls": lt.calls, "tool_events": events, "llm_calls": llm_calls,
            "n_searches": lt.n_search, "n_deep": lt.n_deep, "n_fetches": lt.n_fetch,
            "depth": depth_status(cfg, lt, turn, safety),
            "tokens": tokens,
            "cost_usd": {"llm": round(llm_cost, 6), "reader": reader_cost, "linkup": linkup_cost,
                         "total": round(total, 6)},
            "real_spend_usd": {"llm": round(llm_real_cost, 6), "reader": reader_real, "linkup": lt.real_cost_usd},
            "warnings": warnings,
            "safety": dict(safety, overshoot_usd=round(max(0.0, total - cap), 6)),
            "features": {"reader": use_reader, "coverage": use_coverage, "list_mode": list_kind or False},
            "reader_calls": lt.reader_calls, "coverage": coverage_log,
            "evidence": {e.id: {"kind": e.kind, "url": e.url, "fields": e.fields} for e in lt.evidence.values()},
        },
    }


def run_agent(query: str, effort: str = "medium", output_schema: dict | None = None,
              input_data: list[dict] | None = None, max_parallel_rows: int = 4,
              client: anthropic.Anthropic | None = None, tools_factory=None, cost_cap: float | None = None,
              reader: bool | None = None, coverage: bool | None = None, list_mode: bool | str = False) -> dict:
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {list(EFFORTS)}")
    client = client or anthropic.Anthropic()
    if not input_data:
        return _run_single(query, effort, output_schema, client, tools_factory, cost_cap, reader, coverage, list_mode)

    # input.data: research each row independently (in parallel), then merge.
    def one(row):
        q = f"{query}\n\nRow to research/enrich (use these values to identify the entity):\n{json.dumps(row)}"
        return _run_single(q, effort, output_schema, client, tools_factory, cost_cap, reader, coverage, list_mode)  # cap per row

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_parallel_rows) as ex:
        rows = list(ex.map(one, input_data))
    # original-timing latency: rows dispatched in order onto max_parallel_rows workers (makespan)
    workers = [0.0] * max_parallel_rows
    for r in rows:
        i = workers.index(min(workers))
        workers[i] += r["trace"]["latency_s"]
    tok = {k: sum(r["trace"]["tokens"][k] for r in rows) for k in rows[0]["trace"]["tokens"]}
    cost = {k: round(sum(r["trace"]["cost_usd"][k] for r in rows), 6) for k in ("llm", "reader", "linkup", "total")}
    return {
        "query": query, "effort": effort, "model": EFFORTS[effort].model,
        "answer": f"Enriched {len(rows)} rows.",
        "data": {"rows": [{"input": row, "output": r["data"], "answer": r["answer"], "unanswerable": r["unanswerable"]}
                          for row, r in zip(input_data, rows)]},
        "citations": [dict(c, field=f"rows.{i}.output.{c.get('field')}") for i, r in enumerate(rows) for c in r["citations"]],
        "confidence": None, "unanswerable": all(r["unanswerable"] for r in rows),
        "trace": {"stop": "rows_done", "latency_s": round(max(workers), 3), "wall_s": round(time.monotonic() - t0, 3),
                  "tokens": tok, "cost_usd": cost,
                  "real_spend_usd": {k: round(sum(r["trace"]["real_spend_usd"][k] for r in rows), 6) for k in ("llm", "reader", "linkup")},
                  "n_searches": sum(r["trace"]["n_searches"] for r in rows),
                  "n_fetches": sum(r["trace"]["n_fetches"] for r in rows),
                  "rows": [r["trace"] for r in rows]},
    }
