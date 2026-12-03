"""Response cache for Linkup, Exa and Anthropic calls.

Each entry is keyed by a hash of the exact request (plus an optional namespace tag) and stores
the response together with the ORIGINAL latency and cost. On a hit the caller reports those
original numbers, so a replayed run has the same latency/cost profile as the run that produced
it, while real spend is $0.

Controls (env or set_cache):
  LINKUP_AGENT_CACHE=0   disable reads and writes (fresh calls, nothing stored)
  CACHE_TAG=rep2         separate namespace, e.g. for repeat runs that must sample fresh
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("LINKUP_AGENT_CACHE_DIR", REPO_ROOT / "results" / "cache"))

_settings = {"enabled": os.environ.get("LINKUP_AGENT_CACHE", "1") != "0", "tag": os.environ.get("CACHE_TAG", ""),
             "kind_tags": {}}


def set_cache(enabled: bool | None = None, tag: str | None = None, directory: Path | None = None,
              kind_tags: dict[str, str] | None = None) -> None:
    """kind_tags overrides the namespace for specific call kinds (e.g. {"exa_agent": "rep2"}), so a paired
    Linkup+Exa run can use each arm's own namespace inside one process."""
    global CACHE_DIR
    if enabled is not None:
        _settings["enabled"] = enabled
    if tag is not None:
        _settings["tag"] = tag
    if kind_tags is not None:
        _settings["kind_tags"] = dict(kind_tags)
    if directory is not None:
        CACHE_DIR = Path(directory)


def cache_enabled() -> bool:
    return _settings["enabled"]


def _default(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    return str(o)


def canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=_default, ensure_ascii=False)


def cache_key(kind: str, payload: Any) -> str:
    tag = _settings["kind_tags"].get(kind, _settings["tag"])
    return hashlib.sha256(f"{kind}|{tag}|{canonical(payload)}".encode()).hexdigest()


def _path(kind: str, key: str) -> Path:
    return CACHE_DIR / kind / key[:2] / f"{key}.json.gz"


def get(kind: str, payload: Any) -> dict | None:
    if not _settings["enabled"]:
        return None
    p = _path(kind, cache_key(kind, payload))
    if not p.exists():
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, EOFError, ValueError):  # corrupt/partial entry: treat as a miss; it gets rewritten
        return None


def put(kind: str, payload: Any, value: Any, latency_s: float, cost_usd: float | None = None) -> None:
    if not _settings["enabled"]:
        return
    p = _path(kind, cache_key(kind, payload))
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = {"kind": kind, "created_at": datetime.now(timezone.utc).isoformat(), "latency_s": latency_s,
             "cost_usd": cost_usd, "value": value}
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # unique per writer
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(entry, f, default=_default, ensure_ascii=False)
    tmp.replace(p)  # atomic, safe with parallel writers


def cached_call(kind: str, payload: Any, fn: Callable[[], Any], cost_usd: float | None = None) -> tuple[Any, dict]:
    """Run fn() through the cache. Returns (value, meta) where meta has latency_s (original),
    cached (bool), created_at. fn must return something JSON-serializable. Exceptions are not cached."""
    hit = get(kind, payload)
    if hit is not None:
        return hit["value"], {"latency_s": hit["latency_s"], "cached": True, "created_at": hit["created_at"],
                              "cost_usd": hit.get("cost_usd")}
    t0 = time.monotonic()
    value = fn()
    lat = round(time.monotonic() - t0, 3)
    put(kind, payload, value, lat, cost_usd)
    return value, {"latency_s": lat, "cached": False, "created_at": datetime.now(timezone.utc).isoformat(),
                   "cost_usd": cost_usd}
