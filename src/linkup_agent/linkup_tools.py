"""Linkup /search and /fetch, the agent's only web tools.

Costs were measured against /v1/credits/balance deltas on 2026-12-02:
fast/standard search $0.005, deep search $0.05, fetch $0.001, fetch+renderJs $0.005.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from . import cache

load_dotenv()

API = "https://api.linkup.so/v1"
SEARCH_COST = {"fast": 0.005, "standard": 0.005, "deep": 0.05}
FETCH_COST = {False: 0.001, True: 0.005}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


class LinkupTools:
    """Executes Linkup calls, enforces per-run caps, and remembers every URL and text it saw
    so the harness can check that citations point at pages the agent actually retrieved."""

    def __init__(self, max_searches: int, max_fetches: int, max_deep: int,
                 allowed_depths: list[str], result_chars: int, fetch_chars: int,
                 client: httpx.Client | None = None):
        self.max_searches, self.max_fetches, self.max_deep = max_searches, max_fetches, max_deep
        self.allowed_depths = allowed_depths
        self.result_chars, self.fetch_chars = result_chars, fetch_chars
        self.http = client or httpx.Client(
            timeout=60, headers={"Authorization": f"Bearer {os.environ.get('LINKUP_API_KEY', '')}"})
        self.n_search = self.n_fetch = self.n_deep = 0
        self.seen: dict[str, str] = {}  # url -> text the agent was shown (normalized)
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    # ---- budget -------------------------------------------------------------
    def remaining(self) -> str:
        return (f"[budget left: {self.max_searches - self.n_search} searches "
                f"({max(self.max_deep - self.n_deep, 0)} deep), {self.max_fetches - self.n_fetch} fetches]")

    def _reserve(self, kind: str, depth: str | None = None) -> str | None:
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
                self.n_fetch += 1
        return None

    def _remember(self, url: str, text: str) -> None:
        with self._lock:
            self.seen[url.rstrip("/")] = self.seen.get(url.rstrip("/"), "") + " " + _norm(text)

    def was_seen(self, url: str) -> bool:
        return url.rstrip("/") in self.seen

    def quote_supported(self, url: str, quote: str) -> bool:
        text = self.seen.get(url.rstrip("/"), "")
        q = _norm(quote)
        return bool(q) and q in text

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
        self.calls.append(rec)
        lines = []
        for i, x in enumerate(results, 1):
            content = (x.get("content") or "")[: self.result_chars]
            self._remember(x.get("url", ""), (x.get("name") or "") + " " + content)
            lines.append(f"[{i}] {x.get('name')}\nURL: {x.get('url')}\n{content}")
        return ("\n\n".join(lines) or "No results.") + "\n\n" + self.remaining(), False, rec

    def fetch(self, url: str, render_js: bool = False) -> tuple[str, bool, dict]:
        if err := self._reserve("fetch"):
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
        self.calls.append(rec)
        shown = md[: self.fetch_chars]
        self._remember(url, shown)
        note = f"\n\n[truncated: showed {len(shown)} of {len(md)} chars]" if len(md) > len(shown) else ""
        return f"URL: {url}\n\n{shown}{note}\n\n{self.remaining()}", False, rec

    def _post(self, endpoint: str, body: dict, cost: float) -> tuple[dict, dict]:
        def call():
            r = self.http.post(f"{API}/{endpoint}", json=body)
            r.raise_for_status()
            return r.json()
        return cache.cached_call(f"linkup_{endpoint}", body, call, cost_usd=cost)

    @property
    def cost_usd(self) -> float:
        """Cost as originally incurred (same on cached replays)."""
        return round(sum(c["cost_usd"] for c in self.calls), 4)

    @property
    def real_cost_usd(self) -> float:
        """Money actually spent in this execution (cache hits are free)."""
        return round(sum(c["cost_usd"] for c in self.calls if not c.get("cached")), 4)
