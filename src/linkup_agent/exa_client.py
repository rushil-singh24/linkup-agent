"""Exa Agent baseline client with a per-account spend guard.

Follows Exa's build-with-exa skill (references/agent.md): always send an
explicit effort, wait for a terminal status, check status before reading
output, and keep output.grounding. Fixed efforts bill a flat price and reject
`budget`, so we never send it.

Every run is appended to results/exa_spend.jsonl. Before each create we check
the ledger for the current EXA_ACCOUNT: warn at EXA_WARN_FRACTION (default 90%)
of EXA_CREDIT_LIMIT and refuse any call that would push spend past EXA_HARD_STOP.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from exa_py import Exa

from . import cache

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER = REPO_ROOT / "results" / "exa_spend.jsonl"

# Flat per-request prices from https://exa.ai/docs/agent/quickstart#pricing
FIXED_PRICE = {"minimal": 0.012, "low": 0.025, "medium": 0.10, "high": 0.50, "xhigh": 1.00}
TERMINAL = {"completed", "failed", "cancelled"}


class ExaBudgetExceeded(RuntimeError):
    pass


def _account() -> str:
    return os.environ.get("EXA_ACCOUNT", "exa-1")


def spent(account: str | None = None) -> float:
    account = account or _account()
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("account") == account:
                total += float(row.get("cost_usd") or 0.0)
    return total


def check_budget(effort: str) -> None:
    limit = float(os.environ.get("EXA_CREDIT_LIMIT", "10"))
    hard = float(os.environ.get("EXA_HARD_STOP", str(limit)))
    warn = float(os.environ.get("EXA_WARN_FRACTION", "0.9"))
    price = FIXED_PRICE.get(effort, 1.0)
    cur = spent()
    if cur + price > hard:
        raise ExaBudgetExceeded(
            f"[EXA BUDGET] account {_account()} has spent ${cur:.2f}; this {effort} run "
            f"(${price:.3f}) would cross the hard stop ${hard:.2f}. Switch EXA_ACCOUNT/EXA_API_KEY "
            f"or add credits."
        )
    if cur + price > warn * limit:
        print(
            f"[EXA BUDGET WARNING] account {_account()} at ${cur + price:.2f} of ${limit:.2f} "
            f"after this run. Flag to user: switch account or add credits soon.",
            file=sys.stderr,
        )


def _record(row: dict[str, Any]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _cost_total(cost: Any) -> float | None:
    if cost is None:
        return None
    if isinstance(cost, (int, float)):
        return float(cost)
    if isinstance(cost, dict):
        for k in ("total", "totalDollars", "total_dollars"):
            if k in cost and isinstance(cost[k], (int, float)):
                return float(cost[k])
    return None


@dataclass
class ExaResult:
    run_id: str
    status: str
    effort: str
    output_text: str | None
    structured: Any
    grounding: Any
    cost_usd: float | None
    latency_s: float
    stop_reason: str | None
    raw: dict[str, Any] = field(repr=False)
    events: list[dict[str, Any]] = field(default_factory=list, repr=False)
    cached: bool = False


def server_latency(raw: dict) -> float | None:
    """createdAt -> completedAt from Exa's own timestamps (excludes our polling granularity)."""
    try:
        from datetime import datetime as _dt
        c = _dt.fromisoformat(raw["createdAt"].replace("Z", "+00:00"))
        d = _dt.fromisoformat(raw["completedAt"].replace("Z", "+00:00"))
        return round((d - c).total_seconds(), 3)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def fetch_events_for(exa: Exa, run_id: str) -> list[dict[str, Any]]:
    """All stored events for a run (search_trace text, sources per callId, tool calls). Free to read."""
    events: list[dict[str, Any]] = []
    cursor = None
    while True:
        page = exa.agent.runs.events.list(run_id, cursor=cursor, limit=100)
        d = page.model_dump(mode="json", by_alias=True)
        events.extend(d.get("data") or [])
        cursor = d.get("nextCursor")
        if not d.get("hasMore") or not cursor:
            return events


def run_exa_agent(
    query: str,
    effort: str,
    output_schema: dict | None = None,
    input_data: list[dict] | None = None,
    task_id: str | None = None,
    fetch_events: bool = True,
) -> ExaResult:
    if effort not in FIXED_PRICE:
        raise ValueError(f"use a fixed effort for matched comparisons, got {effort!r}")

    kwargs: dict[str, Any] = {"query": query, "effort": effort}
    if output_schema:
        kwargs["output_schema"] = output_schema
    if input_data:
        kwargs["input"] = {"data": input_data}

    hit = cache.get("exa_agent", kwargs)
    if hit is not None:  # replay: original latency/cost, no budget check, nothing billed or logged
        v = hit["value"]
        return _result(v["raw"], v["events"], effort, hit["latency_s"], v["cost_usd"], cached=True)

    check_budget(effort)
    exa = Exa(api_key=os.environ["EXA_API_KEY"])
    t0 = time.monotonic()
    run = exa.agent.runs.create(**kwargs)
    finished = exa.agent.runs.poll_until_finished(run.id, poll_interval=3000, timeout_ms=1_800_000)
    latency = round(time.monotonic() - t0, 3)

    raw = finished.model_dump(mode="json", by_alias=True) if hasattr(finished, "model_dump") else dict(finished)
    raw["_client_latency_s"] = latency
    latency = server_latency(raw) or latency  # polling every 3s would add up to 3s of noise
    cost = _cost_total(raw.get("costDollars"))
    if cost is None:
        cost = FIXED_PRICE[effort]  # fixed efforts bill a flat price; fall back to it for the ledger

    _record({
        "ts": datetime.now(timezone.utc).isoformat(),
        "account": _account(),
        "run_id": run.id,
        "task_id": task_id,
        "effort": effort,
        "status": raw.get("status"),
        "cost_usd": cost,
        "cost_raw": raw.get("costDollars"),
    })

    events: list[dict[str, Any]] = []
    if fetch_events:
        try:
            events = fetch_events_for(exa, run.id)
        except Exception as e:  # events are trace garnish; never fail the run over them
            events = [{"error": f"events fetch failed: {e}"}]

    if raw.get("status") == "completed":  # failed/cancelled runs are not cached, so they can be retried
        cache.put("exa_agent", kwargs, {"raw": raw, "events": events, "cost_usd": cost}, latency, cost)
    return _result(raw, events, effort, latency, cost, cached=False)


def _result(raw: dict, events: list, effort: str, latency: float, cost: float, cached: bool) -> ExaResult:
    status = raw.get("status")
    out = (raw.get("output") or {}) if status == "completed" else {}
    return ExaResult(
        run_id=raw.get("id"),
        status=status,
        effort=effort,
        output_text=out.get("text"),
        structured=out.get("structured"),
        grounding=out.get("grounding"),
        cost_usd=cost,
        latency_s=latency,
        stop_reason=raw.get("stopReason"),
        raw=raw,
        events=events,
        cached=cached,
    )
