"""Run or score benchmark arms.

    uv run python scripts/run_bench.py run   --arm linkup-medium [--ids 1,2] [--concurrency 4]
    uv run python scripts/run_bench.py score --arm linkup-medium [--provider gemini|claude] [--ids ...]
    uv run python scripts/run_bench.py list
"""

import argparse
import sys

from linkup_agent.bench import ARMS, run_arm, score_arm

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["run", "score", "list"])
ap.add_argument("--arm", action="append", default=[])
ap.add_argument("--ids")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--provider", default="claude")
ap.add_argument("--no-support", action="store_true")
a = ap.parse_args()
ids = a.ids.split(",") if a.ids else None

if a.cmd == "list":
    for n, arm in ARMS.items():
        print(f"{n:<28} {arm.agent:<10} {arm.effort:<7} tag={arm.tag or '-':<5} subset={len(arm.subset) if arm.subset else 'all'}")
    sys.exit(0)
for name in a.arm:
    if a.cmd == "run":
        print(run_arm(name, ids, a.concurrency))
    else:
        print(score_arm(name, a.provider, ids, a.concurrency, support=not a.no_support))
