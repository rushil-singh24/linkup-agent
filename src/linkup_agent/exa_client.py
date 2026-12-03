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
from contextlib import contextmanager
import os
import sys
import time
import uuid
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


@dataclass
class ExaAccount:
    label: str
    key: str
    limit: float


def accounts() -> list[ExaAccount]:
    """Exa accounts in rotation order.

    Numbered form (preferred once you have several):  EXA_API_KEY_1, EXA_API_KEY_2, ...
      optional per account: EXA_ACCOUNT_<n> (ledger label, default exa-<n>), EXA_CREDIT_LIMIT_<n> (default EXA_CREDIT_LIMIT or 10)
    Legacy single-key form: EXA_API_KEY (+ EXA_ACCOUNT, EXA_CREDIT_LIMIT/EXA_HARD_STOP), used only when EXA_API_KEY_1 is unset.
    """
    default_limit = float(os.environ.get("EXA_CREDIT_LIMIT", "10"))
    out = []
    i = 1
    while os.environ.get(f"EXA_API_KEY_{i}"):
        out.append(ExaAccount(os.environ.get(f"EXA_ACCOUNT_{i}", f"exa-{i}"), os.environ[f"EXA_API_KEY_{i}"],
                              float(os.environ.get(f"EXA_CREDIT_LIMIT_{i}", default_limit))))
        i += 1
    if not out and os.environ.get("EXA_API_KEY") is not None:
        hard = float(os.environ.get("EXA_HARD_STOP", default_limit))
        out.append(ExaAccount(_account(), os.environ.get("EXA_API_KEY", ""), min(default_limit, hard)))
    return out


def _account() -> str:
    return os.environ.get("EXA_ACCOUNT", "exa-1")


def _ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def spent(account: str | None = None) -> float:
    """Billed runs plus open reservations (a reservation is closed by the row that settles it, or by a
    release row if the run never started)."""
    account = account or _account()
    rows = [r for r in _ledger_rows() if r.get("account") == account]
    closed = {r.get("reservation_id") for r in rows if r.get("reservation_id") and not r.get("reservation")}
    total = 0.0
    for r in rows:
        if r.get("reservation"):
            if r["reservation_id"] not in closed:
                total += float(r.get("cost_usd") or 0.0)
        elif not r.get("release"):
            total += float(r.get("cost_usd") or 0.0)
    return total


@contextmanager
def _ledger_lock():
    """Cross-process lock: budget check + reservation must be atomic across threads and processes."""
    import fcntl
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER.with_suffix(".lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def exhausted(account: str) -> bool:
    return any(r.get("account") == account and r.get("exhausted") for r in _ledger_rows())


def mark_exhausted(account: str, reason: str) -> None:
    _record({"ts": datetime.now(timezone.utc).isoformat(), "account": account, "exhausted": True,
             "cost_usd": 0.0, "reason": reason[:300]})


def pool_status() -> list[dict]:
    return [{"account": a.label, "spent": round(spent(a.label), 4), "limit": a.limit,
             "exhausted": exhausted(a.label)} for a in accounts()]


def reserve_account(effort: str) -> tuple[ExaAccount, str]:
    """pick_account + a reservation row, atomically, so concurrent runs cannot overdraw an account."""
    with _ledger_lock():
        acct = pick_account(effort)
        rid = uuid.uuid4().hex
        _record({"ts": datetime.now(timezone.utc).isoformat(), "account": acct.label, "reservation": True,
                 "reservation_id": rid, "effort": effort, "cost_usd": FIXED_PRICE.get(effort, 1.0)})
    return acct, rid


def release_reservation(acct: ExaAccount, rid: str) -> None:
    _record({"ts": datetime.now(timezone.utc).isoformat(), "account": acct.label, "release": True,
             "reservation_id": rid, "cost_usd": 0.0})


def pick_account(effort: str) -> ExaAccount:
    """First account with room for this call. Warns at EXA_WARN_FRACTION (90%) per account and when the
    whole pool is that far used; raises ExaBudgetExceeded when no account can pay for the call."""
    warn = float(os.environ.get("EXA_WARN_FRACTION", "0.9"))
    price = FIXED_PRICE.get(effort, 1.0)
    accts = accounts()
    if not accts:
        raise ExaBudgetExceeded("No Exa API key configured (EXA_API_KEY_1=... in .env).")
    pool_limit = sum(a.limit for a in accts if not exhausted(a.label))
    pool_spent = sum(spent(a.label) for a in accts if not exhausted(a.label))
    for a in accts:
        cur = spent(a.label)
        if exhausted(a.label) or cur + price > a.limit:
            continue
        if cur + price > warn * a.limit:
            print(f"[EXA BUDGET WARNING] account {a.label} at ${cur + price:.2f} of ${a.limit:.2f} after this run; "
                  f"rotation will move to the next account when it is full.", file=sys.stderr)
        if pool_limit and pool_spent + price > warn * pool_limit:
            print(f"[EXA POOL WARNING] ${pool_spent + price:.2f} of ${pool_limit:.2f} across all Exa accounts used. "
                  f"Flag to user: add another Exa account/key.", file=sys.stderr)
        return a
    raise ExaBudgetExceeded(
        f"[EXA BUDGET] no Exa account can pay for a {effort} run (${price:.3f}). Pool: {pool_status()}. "
        f"Add EXA_API_KEY_<n> to .env or add credits.")


def check_budget(effort: str) -> ExaAccount:
    return pick_account(effort)


def _is_credit_error(e: Exception) -> bool:
    msg = str(e).lower()
    return ("402" in msg or "insufficient" in msg or "credit" in msg or "balance" in msg
            or "payment" in msg or "quota" in msg) and "429" not in msg and "rate" not in msg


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

    while True:
        acct, rid = reserve_account(effort)
        exa = Exa(api_key=acct.key)
        t0 = time.monotonic()
        try:
            run = exa.agent.runs.create(**kwargs)
            break
        except Exception as e:  # out of credits -> mark and rotate; anything else is a real error
            release_reservation(acct, rid)
            if not _is_credit_error(e):
                raise
            print(f"[EXA] account {acct.label} rejected for credits ({str(e)[:120]}); rotating.", file=sys.stderr)
            mark_exhausted(acct.label, str(e))
    try:
        finished = exa.agent.runs.poll_until_finished(run.id, poll_interval=3000, timeout_ms=1_800_000)
    except Exception:
        # the run was created and may still bill: settle at the fixed price rather than release
        _record({"ts": datetime.now(timezone.utc).isoformat(), "account": acct.label, "run_id": run.id,
                 "reservation_id": rid, "task_id": task_id, "effort": effort, "status": "poll_failed",
                 "cost_usd": FIXED_PRICE[effort]})
        raise
    latency = round(time.monotonic() - t0, 3)

    raw = finished.model_dump(mode="json", by_alias=True) if hasattr(finished, "model_dump") else dict(finished)
    raw["_client_latency_s"] = latency
    latency = server_latency(raw) or latency  # polling every 3s would add up to 3s of noise
    cost = _cost_total(raw.get("costDollars"))
    if cost is None:
        cost = FIXED_PRICE[effort]  # fixed efforts bill a flat price; fall back to it for the ledger

    _record({
        "ts": datetime.now(timezone.utc).isoformat(),
        "account": acct.label,
        "reservation_id": rid,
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
