"""Run or score benchmark arms.

    uv run python scripts/run_bench.py run   --arm linkup-medium [--ids 1,2] [--concurrency 4]
    uv run python scripts/run_bench.py score --arm linkup-medium [--provider gemini|claude] [--ids ...]
    uv run python scripts/run_bench.py pair  --arm linkup-low --arm exa-low   (both agents start each task together)
    uv run python scripts/run_bench.py freeze  (record the sha256 of benchmarks/tasks.jsonl; scoring checks it)
    uv run python scripts/run_bench.py list
"""

import argparse
import sys

import json
from datetime import datetime, timezone

from linkup_agent.bench import ARMS, KEYS_LOCK, keys_hash, load_bench_tasks, run_arm, run_pair, score_arm

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["run", "score", "pair", "freeze", "list"])
ap.add_argument("--arm", action="append", default=[])
ap.add_argument("--ids")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--provider", default="claude")
ap.add_argument("--no-support", action="store_true")
ap.add_argument("--tasks-file", default=None, help="for freeze: benchmarks/<file> (default tasks.jsonl)")
a = ap.parse_args()
ids = a.ids.split(",") if a.ids else None

if a.cmd == "freeze":
    from linkup_agent.bench import _paths
    tasks_path, lock_path = _paths(a.tasks_file)
    lock_path.write_text(json.dumps({"file": tasks_path.name, "sha256": keys_hash(a.tasks_file),
                                     "n_tasks": len(load_bench_tasks(tasks_file=a.tasks_file)),
                                     "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
    print(lock_path.name, lock_path.read_text())
    sys.exit(0)
if a.cmd == "pair":
    print(run_pair(a.arm[0], a.arm[1], ids, a.concurrency))
    sys.exit(0)
if a.cmd == "list":
    for n, arm in ARMS.items():
        print(f"{n:<28} {arm.agent:<10} {arm.effort:<7} tag={arm.tag or '-':<5} subset={len(arm.subset) if arm.subset else 'all'}")
    sys.exit(0)
for name in a.arm:
    if a.cmd == "run":
        print(run_arm(name, ids, a.concurrency))
    else:
        print(score_arm(name, a.provider, ids, a.concurrency, support=not a.no_support))
