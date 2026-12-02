"""Linkup credit balance check. Warns when remaining balance falls below
LINKUP_WARN_FRACTION (default 10%) of LINKUP_STARTING_BALANCE, i.e. ~90% used."""

from __future__ import annotations

import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()


def linkup_balance() -> float:
    r = httpx.get(
        "https://api.linkup.so/v1/credits/balance",
        headers={"Authorization": f"Bearer {os.environ['LINKUP_API_KEY']}"},
        timeout=15,
    )
    r.raise_for_status()
    return float(r.json()["balance"])


def check_linkup_budget(balance: float | None = None) -> bool:
    """Return True if a warning was issued."""
    start = float(os.environ.get("LINKUP_STARTING_BALANCE", "0") or 0)
    frac = float(os.environ.get("LINKUP_WARN_FRACTION", "0.1"))
    bal = linkup_balance() if balance is None else balance
    if start > 0 and bal < frac * start:
        print(
            f"[LINKUP BUDGET WARNING] balance {bal:.2f} of starting {start:.2f} "
            f"({(1 - bal / start):.0%} used). Flag to user: top up Linkup credits.",
            file=sys.stderr,
        )
        return True
    return False
