"""Benchmark runner: same task, same schema, same input.data to every arm.

Each arm writes results/bench/<arm>/results.jsonl (scorable rows), errors.jsonl (infra failures,
never scored as wrong), and traces/<task_id>.json.gz (the full raw result). Runs are resumable:
a task already in results.jsonl is skipped.
"""

from __future__ import annotations

import gzip
import json
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import cache
from .cache import REPO_ROOT

TASKS_PATH = REPO_ROOT / "benchmarks" / "tasks.jsonl"
BENCH_DIR = REPO_ROOT / "results" / "bench"

# 20-task stratified subset for high effort (Exa high is $0.50/run): every category except enrichment
# (5 rows x Opus is the costliest unit and Exa bills a run, not a row), mixing sample and new tasks.
HIGH_SUBSET = ["1", "4", "n21", "9", "12", "n01", "n04", "15", "18", "n18", "20", "23", "n13",
               "25", "27", "n08", "29", "n24", "l01", "l02"]

# Exa medium repeat: every other task within each category (stratified half, fixed rule, 33 tasks).
REP2_HALF = ["1", "3", "5", "7", "n21", "9", "11", "13", "n01", "n03", "n05", "15", "17", "19", "n19", "n23",
             "20", "22", "24", "n14", "n16", "25", "27", "n07", "n09", "n11", "29", "n24", "n26", "n28",
             "l01", "l03", "l05"]


@dataclass
class Arm:
    name: str
    agent: str  # linkup | exa | closedbook
    effort: str
    tag: str | None = None  # cache namespace; default: the arm's own name (fresh, independent samples)
    subset: list[str] | None = None
    kwargs: dict = field(default_factory=dict)
    tasks_file: str = "tasks.jsonl"  # benchmarks/<file>; each file has its own freeze record
    query_suffix: str = ""  # appended (after a space) to every query sent to the agent; recorded in the trace

    def __post_init__(self):
        # Own namespace per arm: replaying turns cached by another run and then going live would miss
        # Anthropic's server-side prompt cache and inflate cost (seen in the pilot: $0.12 vs ~$0.08).
        if self.tag is None:
            self.tag = self.name


ARMS = {a.name: a for a in [
    Arm("linkup-low", "linkup", "low"),
    Arm("linkup-medium", "linkup", "medium"),
    Arm("linkup-high", "linkup", "high", subset=HIGH_SUBSET),
    Arm("linkup-medium-nocoverage", "linkup", "medium", kwargs={"coverage": False}),
    Arm("linkup-medium-noreader", "linkup", "medium", kwargs={"reader": False, "coverage": False}),
    Arm("exa-low", "exa", "low", tag=""),  # Exa runs are server-side: no prompt-cache effect
    Arm("exa-medium", "exa", "medium", tag=""),
    Arm("exa-high", "exa", "high", tag="", subset=HIGH_SUBSET),
    Arm("exa-low-rep2", "exa", "low", tag="rep2"),
    Arm("exa-medium-rep2", "exa", "medium", tag="rep2", subset=REP2_HALF),
    Arm("closedbook", "closedbook", "medium"),
    # second, larger trap set (20 unanswerable + 7 answerable controls), run paired like the main set
    Arm("linkup-low-traps2", "linkup", "low", tasks_file="tasks_traps2.jsonl"),
    Arm("exa-low-traps2", "exa", "low", tag="", tasks_file="tasks_traps2.jsonl"),
    Arm("linkup-medium-traps2", "linkup", "medium", tasks_file="tasks_traps2.jsonl"),
    Arm("exa-medium-traps2", "exa", "medium", tag="", tasks_file="tasks_traps2.jsonl"),
    # v2 harness: harness notes inside the user turn (fixes the empty-message bug). Fresh namespace.
    Arm("linkup-medium-v2", "linkup", "medium"),
    # list mode (discover -> verify per item, enforced at submit) on the original list tasks
    Arm("linkup-medium-listmode", "linkup", "medium", subset=["l01", "l02", "l03", "l04", "l05"],
        kwargs={"list_mode": "manual"}),
    # second list set, written after the diagnosis: v2 without list mode, v2 with list mode, and Exa
    Arm("linkup-medium-v2-lists2", "linkup", "medium", tasks_file="tasks_lists2.jsonl"),
    Arm("linkup-medium-listmode-lists2", "linkup", "medium", tasks_file="tasks_lists2.jsonl", kwargs={"list_mode": "manual"}),
    Arm("exa-medium-lists2", "exa", "medium", tag="", tasks_file="tasks_lists2.jsonl"),
    # v3 harness: notes inside the last tool_result (v2's separate text block still triggered empty messages)
    Arm("linkup-medium-v3", "linkup", "medium"),
    Arm("linkup-medium-v3-lists2", "linkup", "medium", tasks_file="tasks_lists2.jsonl"),
    Arm("linkup-medium-listmode-v3", "linkup", "medium", subset=["l01", "l02", "l03", "l04", "l05"],
        kwargs={"list_mode": "manual"}),
    Arm("linkup-medium-listmode-v3-lists2", "linkup", "medium", tasks_file="tasks_lists2.jsonl", kwargs={"list_mode": "manual"}),
    # list mode v2: code-driven per-item verification (verify_candidates: Linkup search + Haiku claim check)
    Arm("linkup-medium-listverify", "linkup", "medium", subset=["l01", "l02", "l03", "l04", "l05"],
        kwargs={"list_mode": "verify"}),
    Arm("linkup-medium-listverify-lists2", "linkup", "medium", tasks_file="tasks_lists2.jsonl", kwargs={"list_mode": "verify"}),
    # Exa medium on trap set 2 with an explicit instruction to return null for non-public fields (own cache namespace
    # = the arm name, so it cannot replay the original run): does the trap result come from the prompt?
    Arm("exa-medium-traps2-nullhint", "exa", "medium", tasks_file="tasks_traps2.jsonl",
        query_suffix="Return null for any field that is not publicly available."),
    # depth floors (min_searches / min_fetches): low and medium on the same 20 tasks as linkup-high
    Arm("linkup-low-floor", "linkup", "low", subset=HIGH_SUBSET),
    Arm("linkup-medium-floor", "linkup", "medium", subset=HIGH_SUBSET),
]}


def load_bench_tasks(ids: list[str] | None = None, tasks_file: str | None = None) -> list[dict]:
    path = TASKS_PATH.parent / tasks_file if tasks_file else TASKS_PATH
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if ids:
        want = set(ids)
        rows = [r for r in rows if r["id"] in want]
    return rows


# ---------------------------------------------------------------- per-agent execution

def _served_models(res: dict) -> list[str]:
    t = res["trace"]
    traces = t.get("rows") or [t]
    return sorted({c.get("model") for tr in traces for c in tr.get("llm_calls", []) if c.get("model")})


def run_linkup(task: dict, arm: Arm) -> tuple[dict, dict]:
    from .agent import EFFORTS, run_agent
    from .record import from_linkup
    res = run_agent(task["task"], arm.effort, task["schema"], input_data=task.get("input_data"), **arm.kwargs)
    rec = from_linkup(res, task["id"], task["schema"])
    served = _served_models(res)
    want = EFFORTS[arm.effort].model
    rec["served_models"] = served
    rec["served_model_ok"] = all(s.startswith(want) for s in served)
    return rec, res


def run_exa(task: dict, arm: Arm) -> tuple[dict, dict]:
    from .exa_client import run_exa_agent
    from .record import from_exa
    query = f'{task["task"]} {arm.query_suffix}' if arm.query_suffix else task["task"]
    r = run_exa_agent(query, arm.effort, task["schema"], task.get("input_data"), task_id=task["id"])
    if r.status != "completed":
        raise RuntimeError(f"exa run {r.run_id} ended with status {r.status} ({r.stop_reason})")
    rec = from_exa(r, query, task["id"], task["schema"])
    rec["served_models"], rec["served_model_ok"] = ["exa-agent"], True
    raw = {"run_id": r.run_id, "status": r.status, "raw": r.raw, "events": r.events, "cached": r.cached,
           "latency_s": r.latency_s, "cost_usd": r.cost_usd}
    return rec, raw


CLOSEDBOOK_MODEL = "claude-sonnet-5-5"
CLOSEDBOOK_SYSTEM = ("Answer from your own knowledge only; you have no tools. Reply with only a JSON object "
                     "matching the schema. Use null for any field you do not know.")


def run_closedbook(task: dict, arm: Arm) -> tuple[dict, dict]:
    """No retrieval: shows which tasks a model answers from memory."""
    import anthropic
    from .pricing import usage_cost
    from .spend import record_anthropic
    client = anthropic.Anthropic()
    schema = task["schema"]
    if task.get("input_data"):
        schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {
            "type": "object", "properties": {"input": {"type": "object"}, "output": task["schema"]}}}}}
        user = f"{task['task']}\n\nRows: {json.dumps(task['input_data'])}"
    else:
        user = task["task"]
    kwargs = {"model": CLOSEDBOOK_MODEL, "max_tokens": 4000, "system": CLOSEDBOOK_SYSTEM,
              "messages": [{"role": "user", "content": f"{user}\n\nJSON schema:\n{json.dumps(schema)}"}],
              "output_config": {"effort": "medium"}}

    def call():
        m = client.messages.create(**kwargs)
        _, cost = usage_cost(CLOSEDBOOK_MODEL, m.usage)
        record_anthropic(cost)
        return {"text": "".join(b.text for b in m.content if b.type == "text"), "model": m.model,
                "usage": m.usage.model_dump(), "cost_usd": cost}

    v, meta = cache.cached_call("closedbook", kwargs, call)
    text = v["text"]
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    rec = {"agent": "closedbook", "task_id": task["id"], "query": task["task"], "effort": arm.effort,
           "model": v["model"], "status": "completed", "answer": text, "data": data, "citations": [],
           "unanswerable": None, "latency_s": meta["latency_s"], "cost_usd": v["cost_usd"],
           "served_models": [v["model"]], "served_model_ok": v["model"].startswith(CLOSEDBOOK_MODEL)}
    return rec, {"response": v}


RUNNERS = {"linkup": run_linkup, "exa": run_exa, "closedbook": run_closedbook}
TRANSIENT = re.compile(r"429|500|502|503|504|overloaded|timeout|timed out|connection|rate", re.I)


# ---------------------------------------------------------------- arm execution

def arm_dir(name: str) -> Path:
    return BENCH_DIR / name


def done_ids(name: str) -> set[str]:
    p = arm_dir(name) / "results.jsonl"
    return {json.loads(l)["task_id"] for l in p.read_text().splitlines() if l.strip()} if p.exists() else set()


_write_lock = threading.Lock()
KEYS_LOCK = REPO_ROOT / "benchmarks" / "KEYS_FROZEN.json"


def _paths(tasks_file: str | None) -> tuple[Path, Path]:
    if not tasks_file or tasks_file == TASKS_PATH.name:
        return TASKS_PATH, KEYS_LOCK
    stem = Path(tasks_file).stem.removeprefix("tasks_")
    return TASKS_PATH.parent / tasks_file, KEYS_LOCK.with_name(f"KEYS_FROZEN_{stem}.json")


def keys_hash(tasks_file: str | None = None) -> str:
    import hashlib
    return hashlib.sha256(_paths(tasks_file)[0].read_bytes()).hexdigest()


def check_keys_frozen(tasks_file: str | None = None) -> str:
    """Scoring refuses to run if tasks/keys changed after they were frozen."""
    _, lock_path = _paths(tasks_file)
    if not lock_path.exists():
        raise RuntimeError(f"answer keys are not frozen ({lock_path.name} missing)")
    lock = json.loads(lock_path.read_text())
    h = keys_hash(tasks_file)
    if h != lock["sha256"]:
        raise RuntimeError(f"benchmarks/tasks.jsonl changed after freezing ({h[:12]} != {lock['sha256'][:12]})")
    return h


def _execute(arm: Arm, task: dict, stats: dict, log, max_attempts: int = 3) -> None:
    d = arm_dir(arm.name)
    (d / "traces").mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            rec, raw = RUNNERS[arm.agent](task, arm)
            wall = round(time.monotonic() - t0, 2)
            with gzip.open(d / "traces" / f"{task['id']}.json.gz", "wt") as f:
                json.dump({"task": task, "arm": arm.name, "record": rec, "raw": raw}, f, default=str)
            row = {"task_id": task["id"], "arm": arm.name, "agent": arm.agent, "effort": arm.effort, "tag": arm.tag,
                   "attempts": attempt, "wall_s": wall, "started_at": started,
                   "ts": datetime.now(timezone.utc).isoformat(), "record": rec}
            with _write_lock, (d / "results.jsonl").open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
                stats["ok"] += 1
            log(f"[{arm.name}] {task['id']:>4} ok  {rec.get('latency_s') or 0:>6.1f}s ${rec.get('cost_usd') or 0:.4f} "
                f"{json.dumps(rec.get('data'), ensure_ascii=False)[:80]}")
            return
        except Exception as e:  # infra failure; retry transient ones
            last = f"{type(e).__name__}: {e}"
            if not TRANSIENT.search(last) or attempt == max_attempts:
                break
            time.sleep(5 * attempt)
    with _write_lock, (d / "errors.jsonl").open("a") as f:
        f.write(json.dumps({"task_id": task["id"], "arm": arm.name, "error": last[:2000],
                            "traceback": traceback.format_exc()[-3000:], "started_at": started,
                            "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
        stats["error"] += 1
    log(f"[{arm.name}] {task['id']:>4} ERROR {last[:200]}")


def _tasks_for(arm: Arm, ids: list[str] | None) -> list[dict]:
    tasks = load_bench_tasks(ids or arm.subset, arm.tasks_file)
    if arm.subset:
        tasks = [t for t in tasks if t["id"] in arm.subset]
    return tasks


def run_arm(name: str, ids: list[str] | None = None, concurrency: int = 4, max_attempts: int = 3,
            log=print) -> dict:
    arm = ARMS[name]
    cache.set_cache(tag=arm.tag)
    done = done_ids(name)
    todo = [t for t in _tasks_for(arm, ids) if t["id"] not in done]
    log(f"[{name}] {len(todo)} to run ({len(done)} already done)")
    stats = {"ok": 0, "error": 0}
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(lambda t: _execute(arm, t, stats, log, max_attempts), todo))
    cache.set_cache(tag="")
    return stats


def run_pair(linkup_name: str, exa_name: str, ids: list[str] | None = None, concurrency: int = 4,
             max_attempts: int = 3, log=print) -> dict:
    """Run both agents on each task at the same moment (same task submitted to both together), so
    fresh-fact tasks see the same state of the world. Each arm keeps its own cache namespace."""
    la, ea = ARMS[linkup_name], ARMS[exa_name]
    assert la.agent == "linkup" and ea.agent == "exa"
    cache.set_cache(tag=la.tag, kind_tags={"exa_agent": ea.tag})
    dl, de = done_ids(linkup_name), done_ids(exa_name)
    ids_l = {t["id"] for t in _tasks_for(la, ids)}
    todo = [t for t in _tasks_for(ea, ids) if t["id"] in ids_l and not (t["id"] in dl and t["id"] in de)]
    log(f"[pair {linkup_name} + {exa_name}] {len(todo)} tasks")
    stats = {linkup_name: {"ok": 0, "error": 0}, exa_name: {"ok": 0, "error": 0}}

    def one(task):
        with ThreadPoolExecutor(2) as inner:
            futs = []
            if task["id"] not in dl:
                futs.append(inner.submit(_execute, la, task, stats[linkup_name], log, max_attempts))
            if task["id"] not in de:
                futs.append(inner.submit(_execute, ea, task, stats[exa_name], log, max_attempts))
            for f in futs:
                f.result()

    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, todo))
    cache.set_cache(tag="", kind_tags={})
    return stats


def load_results(name: str) -> list[dict]:
    p = arm_dir(name) / "results.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    latest: dict[str, dict] = {}
    for r in rows:
        latest[r["task_id"]] = r
    return list(latest.values())


def score_arm(name: str, provider: str = "claude", ids: list[str] | None = None, concurrency: int = 4,
              support: bool = True, log=print) -> Path:
    from .score import score_task
    arm = ARMS[name]
    keys_sha = check_keys_frozen(arm.tasks_file)
    tasks = {t["id"]: t for t in load_bench_tasks(tasks_file=arm.tasks_file)}
    out = arm_dir(name) / f"scores_{provider}.jsonl"
    have = {json.loads(l)["task_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    rows = [r for r in load_results(name) if r["task_id"] not in have and (not ids or r["task_id"] in ids)]
    lock = threading.Lock()

    def one(r):
        s = score_task(tasks[r["task_id"]], r["record"], provider=provider, support=support)
        s["arm"], s["keys_sha256"] = name, keys_sha
        if s["judge_errors"]:
            log(f"[score {name}] {r['task_id']} judge errors: {s['judge_errors'][:2]}")
            return  # unscored; retried on the next scoring pass
        with lock, out.open("a") as f:
            f.write(json.dumps(s, default=str) + "\n")
        log(f"[score {name}] {r['task_id']:>4} {s.get('task_score')} "
            f"{ {k: v['label'] for k, v in s['fields'].items()} if s['fields'] else s.get('rubric', {}).get('valid')}")

    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, rows))
    return out
