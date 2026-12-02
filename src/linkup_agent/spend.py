"""Real-spend ledger for Anthropic (cache hits cost $0 and are not recorded).
Warns at ANTHROPIC_WARN_FRACTION (90%) of ANTHROPIC_CREDIT_LIMIT ($25)."""

from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone

from .cache import REPO_ROOT

LEDGER = REPO_ROOT / "results" / "anthropic_spend.jsonl"
_lock = threading.Lock()


def anthropic_spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(float(json.loads(l)["cost_usd"]) for l in LEDGER.read_text().splitlines() if l.strip())


def record_anthropic(cost_usd: float, note: str = "") -> None:
    if cost_usd <= 0:
        return
    with _lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "cost_usd": round(cost_usd, 6),
                                "note": note}) + "\n")
        limit = float(os.environ.get("ANTHROPIC_CREDIT_LIMIT", "25"))
        frac = float(os.environ.get("ANTHROPIC_WARN_FRACTION", "0.9"))
        total = anthropic_spent()
    if total > frac * limit:
        print(f"[ANTHROPIC BUDGET WARNING] ${total:.2f} of ${limit:.2f} credits used. "
              f"Flag to user: add Anthropic credits.", file=sys.stderr)
