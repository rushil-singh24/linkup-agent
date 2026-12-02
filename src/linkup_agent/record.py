"""One run-record format for both agents, so results compare field for field.

Fields Exa does not expose are None, never estimated:
  tokens (Exa reports agent compute units instead), quotes on citations, exact search queries
  (arguments are redacted; we keep Exa's search_trace description), and which pages were read in
  full versus only seen in results (n_fetches).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import jsonschema

from .agent import _covered, leaf_paths


def _ts(s: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    except ValueError:
        return None


def shared_checks(data: Any, citations: list[dict], sources_seen: set[str], schema: dict | None,
                  unanswerable: bool) -> dict:
    """Identical checks applied to both agents' outputs."""
    out: dict[str, Any] = {}
    if schema:
        try:
            jsonschema.validate(data, schema)
            out["schema_valid"] = True
        except (jsonschema.ValidationError, jsonschema.SchemaError):
            out["schema_valid"] = False
        leaves = leaf_paths(data) if isinstance(data, (dict, list)) else []
        cited = {c["field"] for c in citations}
        out["fields_total"] = len(leaves)
        out["fields_cited"] = sum(_covered(p, cited) for p in leaves)
        out["field_citation_rate"] = (out["fields_cited"] / len(leaves)) if leaves else None
    else:
        out.update(schema_valid=None, fields_total=None, fields_cited=None, field_citation_rate=None)
    urls = [c["url"] for c in citations if c.get("url")]
    norm = {u.rstrip("/") for u in sources_seen}
    out["n_citations"] = len(urls)
    out["cited_urls_retrieved_rate"] = (sum(u.rstrip("/") in norm for u in urls) / len(urls)) if urls else None
    out["abstained"] = bool(unanswerable)
    return out


def from_linkup(res: dict, task_id: str | None = None, schema: dict | None = None) -> dict:
    t = res["trace"]
    rows = t.get("rows")
    calls = [c for r in rows for c in r["tool_calls"]] if rows else t["tool_calls"]
    tool_calls, seen = [], set()
    for c in calls:
        if c["tool"] == "linkup_search":
            urls = c.get("urls") or []
            tool_calls.append({"tool": "search", "query": c["args"].get("q"), "depth": c["args"].get("depth"),
                               "urls": urls, "latency_s": c.get("latency_s"), "cached": c.get("cached"),
                               "error": c.get("error")})
        else:
            urls = [c["args"].get("url")]
            tool_calls.append({"tool": "fetch", "query": None, "urls": urls, "latency_s": c.get("latency_s"),
                               "cached": c.get("cached"), "error": c.get("error")})
        if not c.get("error"):
            seen.update(u for u in urls if u)
    citations = [{"field": c.get("field"), "url": c.get("url"), "quote": c.get("quote"), "confidence": None,
                  "id": c.get("id")} for c in res.get("citations") or []]
    stop = t.get("stop")
    return {
        "agent": "linkup", "task_id": task_id, "query": res["query"], "effort": res["effort"],
        "model": res.get("model"), "status": "completed" if res.get("answer") or res.get("unanswerable") else "failed",
        "stop_reason": stop,
        "answer": res.get("answer"), "data": res.get("data"), "citations": citations,
        "unanswerable": bool(res.get("unanswerable")), "confidence": res.get("confidence"),
        "latency_s": t["latency_s"],
        "cost_usd": t["cost_usd"]["total"],
        "cost_breakdown": {"llm": round(t["cost_usd"]["llm"] + t["cost_usd"].get("reader", 0.0), 6),
                           "search_and_fetch": t["cost_usd"]["linkup"]},
        "n_searches": t["n_searches"], "n_search_calls_traced": sum(1 for c in tool_calls if c["tool"] == "search"),
        "n_fetches": t["n_fetches"], "n_sources_seen": len(seen),
        "tokens": t["tokens"], "compute_units": None,
        "tool_calls": tool_calls, "sources_seen": sorted(seen),
        "warnings": t.get("warnings") or [w for r in rows or [] for w in r.get("warnings", [])],
        "cached": all(c.get("cached") for c in calls) if calls else None,
        "checks": shared_checks(res.get("data"), citations, seen, schema, bool(res.get("unanswerable"))),
    }


def from_exa(r: Any, query: str, task_id: str | None = None, schema: dict | None = None) -> dict:
    """r is an ExaResult. Search calls are rebuilt from events grouped by callId."""
    by_call: dict[str, dict] = {}
    order: list[str] = []
    for e in r.events or []:
        ev, d, ts = e.get("event"), e.get("data") or {}, _ts(e.get("createdAt"))
        if ev == "agent_run.output_item.added":
            item = d.get("item") or {}
            cid = item.get("call_id")
            if cid:
                by_call.setdefault(cid, {"tool": item.get("name"), "query": None, "urls": [], "start": ts, "end": ts})
                order.append(cid)
        elif ev == "agent_run.search_trace" and d.get("callId") in by_call:
            by_call[d["callId"]]["query"] = d.get("text")
        elif ev == "agent_run.source.added":
            src = d.get("source") or {}
            c = by_call.get(src.get("callId"))
            if c is not None:
                c["urls"].append(src.get("url"))
                c["end"] = ts
    tool_calls, seen = [], set()
    for cid in dict.fromkeys(order):
        c = by_call[cid]
        lat = (c["end"] - c["start"]).total_seconds() if c["start"] and c["end"] else None
        tool_calls.append({"tool": c["tool"], "query": c["query"], "depth": None, "urls": c["urls"],
                           "latency_s": round(lat, 3) if lat is not None else None, "cached": r.cached, "error": None})
        seen.update(u for u in c["urls"] if u)

    citations = []
    for g in r.grounding or []:
        field = (g.get("field") or "").removeprefix("structured.")
        if field in ("", "text", "output.text"):
            field = "answer"
        for c in g.get("citations") or []:
            citations.append({"field": field, "url": c.get("url"), "quote": None, "confidence": g.get("confidence"),
                              "id": None})
    usage = r.raw.get("usage") or {}
    cost = r.raw.get("costDollars") or {}
    return {
        "agent": "exa", "task_id": task_id, "query": query, "effort": r.effort, "model": "exa-agent",
        "status": r.status, "stop_reason": r.stop_reason,
        "answer": r.output_text, "data": r.structured, "citations": citations,
        "unanswerable": None,  # Exa has no explicit abstain flag; graded from the answer text
        "confidence": None,
        "latency_s": r.latency_s,
        "cost_usd": r.cost_usd,
        "cost_breakdown": {"llm": cost.get("agentCompute"), "search_and_fetch": cost.get("search")},
        "n_searches": usage.get("searches"), "n_search_calls_traced": sum(1 for c in tool_calls if c["tool"] == "search"),
        "n_fetches": None, "n_sources_seen": len(seen),
        "tokens": None, "compute_units": usage.get("agentComputeUnits"),
        "tool_calls": tool_calls, "sources_seen": sorted(seen),
        "warnings": [], "cached": r.cached,
        "checks": shared_checks(r.structured, citations, seen, schema, False),
    }
