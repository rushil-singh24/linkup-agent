"""Linkup /search and /fetch, the agent's only web tools, plus the evidence store.

Costs were measured against /v1/credits/balance deltas on 2026-12-02:
fast/standard search $0.005, deep search $0.05, fetch $0.001, fetch+renderJs $0.005.

Every piece of evidence the agent is shown gets an id it cites instead of a URL:
  S#  a search result (title + snippet)
  E#  a verbatim passage the Haiku reader extracted from a fetched page (medium/high)
  P#  a raw fetched page (low effort, or the high-effort raw escape hatch)
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

from . import cache

load_dotenv()

API = "https://api.linkup.so/v1"
SEARCH_COST = {"fast": 0.005, "standard": 0.005, "deep": 0.05}
FETCH_COST = {False: 0.001, True: 0.005}


# Listing/aggregator pages: fine for discovering candidates, weak as the only source for a list item
# (they mix rows, paginate, and drift). Used by list mode; matches the diagnosis in docs/listbuild_diagnosis.md.
AGGREGATOR_RE = re.compile(
    r"[?&]page=|/page/\d|/directory|/stage/|/all\?|/tag/|/tags/|/category/|/categories/|/topics?/|/lists?/|"
    r"/top-\d|/best-|ranking|/funding/|crunchbase\.com|tracxn\.com|dealroom\.co|cbinsights\.com|pitchbook\.com|"
    r"startup-guide|sesamers\.com|midu\.si|f6s\.com|seedtable\.com|growjo\.com|/companies\?|/search\?", re.I)


def is_aggregator(url: str) -> bool:
    return bool(AGGREGATOR_RE.search(url or ""))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


@dataclass
class Evidence:
    id: str
    kind: str  # search | snippet | page
    url: str
    text: str  # what the agent was shown (snippet/quote/page excerpt)
    fields: list[str] = field(default_factory=list)  # fields the reader tagged (snippets only)
    title: str | None = None


# reader(url, markdown) -> (snippets [{"quote", "fields"}], meta {"latency_s", "cost_usd", "cached", "dropped", ...})
Reader = Callable[[str, str], tuple[list[dict], dict]]


class LinkupTools:
    """Executes Linkup calls, enforces per-run caps, and keeps every piece of evidence the agent
    was shown so citations can be resolved and checked."""

    def __init__(self, max_searches: int, max_fetches: int, max_deep: int,
                 allowed_depths: list[str], result_chars: int, fetch_chars: int,
                 client: httpx.Client | None = None, reader: Reader | None = None, max_raw: int = 0):
        self.max_searches, self.max_fetches, self.max_deep = max_searches, max_fetches, max_deep
        self.allowed_depths = allowed_depths
        self.result_chars, self.fetch_chars = result_chars, fetch_chars
        self.reader, self.max_raw = reader, max_raw
        self.http = client or httpx.Client(
            timeout=60, headers={"Authorization": f"Bearer {os.environ.get('LINKUP_API_KEY', '')}"})
        self.n_search = self.n_fetch = self.n_deep = self.n_raw = 0
        self.evidence: dict[str, Evidence] = {}
        self._counters = {"S": 0, "E": 0, "P": 0}
        self.calls: list[dict[str, Any]] = []
        self.reader_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    # ---- evidence -----------------------------------------------------------
    def _add(self, prefix: str, kind: str, url: str, text: str, fields=None, title=None) -> Evidence:
        with self._lock:
            self._counters[prefix] += 1
            ev = Evidence(f"{prefix}{self._counters[prefix]}", kind, url, text, list(fields or []), title)
            self.evidence[ev.id] = ev
        return ev

    def get(self, evidence_id: str) -> Evidence | None:
        return self.evidence.get((evidence_id or "").strip().upper())

    def was_seen(self, url: str) -> bool:
        u = (url or "").rstrip("/")
        return any(e.url.rstrip("/") == u for e in self.evidence.values())

    def quote_supported(self, url: str, quote: str) -> bool:
        q = _norm(quote)
        u = (url or "").rstrip("/")
        return bool(q) and any(q in _norm(e.text) for e in self.evidence.values() if e.url.rstrip("/") == u)

    def quote_in(self, ev: Evidence, quote: str) -> bool:
        q = _norm(quote)
        return bool(q) and q in _norm(ev.text)

    def field_coverage(self, fields: list[str]) -> dict[str, list[str]]:
        """field -> evidence ids the reader tagged for it."""
        cov: dict[str, list[str]] = {f: [] for f in fields}
        for e in self.evidence.values():
            for f in e.fields:
                if f in cov:
                    cov[f].append(e.id)
        return cov

    # ---- budget -------------------------------------------------------------
    def remaining(self) -> str:
        raw = f", {self.max_raw - self.n_raw} raw" if self.max_raw else ""
        return (f"[budget left: {self.max_searches - self.n_search} searches "
                f"({max(self.max_deep - self.n_deep, 0)} deep), {self.max_fetches - self.n_fetch} fetches{raw}]")

    def _failed(self, tool: str) -> int:
        return sum(1 for c in self.calls if c.get("tool") == tool and c.get("error"))

    @property
    def ok_searches(self) -> int:
        """Searches that returned (reserved minus the ones whose API call failed)."""
        return self.n_search - self._failed("linkup_search")

    @property
    def ok_fetches(self) -> int:
        return self.n_fetch - self._failed("linkup_fetch")

    def _reserve(self, kind: str, depth: str | None = None, raw: bool = False) -> str | None:
        with self._lock:
            if kind == "search":
                if self.n_search >= self.max_searches:
                    return "Search budget exhausted. Answer with what you have by calling submit_answer."
                if depth == "deep" and self.n_deep >= self.max_deep:
                    return "Deep-search budget exhausted. Use depth 'standard' or 'fast'."
                self.n_search += 1
                if depth == "deep":
                    self.n_deep += 1
            else:
                if self.n_fetch >= self.max_fetches:
                    return "Fetch budget exhausted. Answer with what you have by calling submit_answer."
                if raw and self.reader is not None and self.n_raw >= self.max_raw:
                    return "Raw-page budget exhausted. Fetch without raw=true to get extracted evidence."
                self.n_fetch += 1
                if raw and self.reader is not None:
                    self.n_raw += 1
        return None

    def _post(self, endpoint: str, body: dict, cost: float) -> tuple[dict, dict]:
        def call():
            r = self.http.post(f"{API}/{endpoint}", json=body)
            r.raise_for_status()
            return r.json()
        return cache.cached_call(f"linkup_{endpoint}", body, call, cost_usd=cost)

    # ---- tools --------------------------------------------------------------
    def search(self, query: str, depth: str = "standard", include_domains: list[str] | None = None) -> tuple[str, bool, dict]:
        if depth not in self.allowed_depths:
            return f"depth must be one of {self.allowed_depths}", True, {}
        if err := self._reserve("search", depth):
            return err, True, {}
        body: dict[str, Any] = {"q": query, "depth": depth, "outputType": "searchResults"}
        if include_domains:
            body["includeDomains"] = include_domains
        t0 = time.monotonic()
        rec: dict[str, Any] = {"tool": "linkup_search", "args": body, "cost_usd": SEARCH_COST[depth]}
        try:
            data, meta = self._post("search", body, SEARCH_COST[depth])
            results = data.get("results", [])
        except Exception as e:
            rec.update(latency_s=round(time.monotonic() - t0, 3), error=str(e)[:300], cost_usd=0.0)
            self.calls.append(rec)
            return f"Search failed: {e}", True, rec
        rec.update(latency_s=meta["latency_s"], cached=meta["cached"], n_results=len(results),
                   urls=[x.get("url") for x in results])
        lines, ids = [], []
        for x in results:
            content = (x.get("content") or "")[: self.result_chars]
            ev = self._add("S", "search", x.get("url", ""), (x.get("name") or "") + "\n" + content, title=x.get("name"))
            ids.append(ev.id)
            lines.append(f"[{ev.id}] {x.get('name')}\nURL: {x.get('url')}\n{content}")
        rec["evidence_ids"] = ids
        self.calls.append(rec)
        return ("\n\n".join(lines) or "No results.") + "\n\n" + self.remaining(), False, rec

    def raw_search(self, query: str, depth: str = "standard", max_results: int = 5) -> tuple[list[dict], dict]:
        """A budgeted, billed search whose results are NOT shown to the agent (used by the list-mode
        verifier, which hands them to a Haiku checker). Returns (results, call record)."""
        depth = depth if depth in self.allowed_depths else self.allowed_depths[-1]
        if err := self._reserve("search", depth):
            return [], {"tool": "verify_search", "error": err, "cost_usd": 0.0}
        body: dict[str, Any] = {"q": query, "depth": depth, "outputType": "searchResults"}
        t0 = time.monotonic()
        rec: dict[str, Any] = {"tool": "linkup_search", "args": body, "cost_usd": SEARCH_COST[depth], "purpose": "verify"}
        try:
            data, meta = self._post("search", body, SEARCH_COST[depth])
            results = (data.get("results") or [])[:max_results]
        except Exception as e:
            rec.update(latency_s=round(time.monotonic() - t0, 3), error=str(e)[:300], cost_usd=0.0)
            self.calls.append(rec)
            return [], rec
        rec.update(latency_s=meta["latency_s"], cached=meta["cached"], n_results=len(results),
                   urls=[x.get("url") for x in results])
        self.calls.append(rec)
        return results, rec

    def add_evidence(self, prefix: str, kind: str, url: str, text: str, fields=None) -> Evidence:
        return self._add(prefix, kind, url, text, fields)

    def fetch(self, url: str, render_js: bool = False, raw: bool = False) -> tuple[str, bool, dict]:
        if err := self._reserve("fetch", raw=raw):
            return err, True, {}
        body = {"url": url, "renderJs": bool(render_js)}
        t0 = time.monotonic()
        rec: dict[str, Any] = {"tool": "linkup_fetch", "args": body, "cost_usd": FETCH_COST[bool(render_js)]}
        try:
            data, meta = self._post("fetch", body, FETCH_COST[bool(render_js)])
            md = data.get("markdown") or ""
        except Exception as e:
            rec.update(latency_s=round(time.monotonic() - t0, 3), error=str(e)[:300], cost_usd=0.0)
            self.calls.append(rec)
            return f"Fetch failed: {e}. Try render_js=true or another URL.", True, rec
        rec.update(latency_s=meta["latency_s"], cached=meta["cached"], chars=len(md))

        if self.reader is not None and not raw:
            snippets, rmeta = self.reader(url, md)
            rec["latency_s"] = round(rec["latency_s"] + rmeta.get("latency_s", 0.0), 3)  # reader runs in series
            rec["reader"] = rmeta
            self.reader_calls.append(dict(rmeta, url=url))
            lines, ids = [], []
            for s in snippets:
                ev = self._add("E", "snippet", url, s["quote"], s.get("fields"))
                ids.append(ev.id)
                tag = f" (fields: {', '.join(ev.fields)})" if ev.fields else ""
                lines.append(f"[{ev.id}]{tag} \"{s['quote']}\"")
            rec["evidence_ids"] = ids
            self.calls.append(rec)
            body_txt = "\n".join(lines) if lines else "No passages relevant to the task were found on this page."
            return (f"URL: {url}\nEvidence extracted from this page ({len(md)} chars):\n{body_txt}\n\n"
                    f"{self.remaining()}"), False, rec

        shown = md[: self.fetch_chars]
        ev = self._add("P", "page", url, shown)
        rec["evidence_ids"] = [ev.id]
        self.calls.append(rec)
        note = f"\n\n[truncated: showed {len(shown)} of {len(md)} chars]" if len(md) > len(shown) else ""
        return f"[{ev.id}] URL: {url}\n\n{shown}{note}\n\n{self.remaining()}", False, rec

    # ---- cost ---------------------------------------------------------------
    @property
    def cost_usd(self) -> float:
        """Linkup cost as originally incurred (same on cached replays)."""
        return round(sum(c["cost_usd"] for c in self.calls), 4)

    @property
    def real_cost_usd(self) -> float:
        """Linkup money actually spent in this execution (cache hits are free)."""
        return round(sum(c["cost_usd"] for c in self.calls if not c.get("cached")), 4)

    @property
    def reader_cost_usd(self) -> float:
        return round(sum(r.get("cost_usd", 0.0) for r in self.reader_calls), 6)

    @property
    def reader_real_cost_usd(self) -> float:
        return round(sum(r.get("cost_usd", 0.0) for r in self.reader_calls if not r.get("cached")), 6)
