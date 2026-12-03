import json

from linkup_agent import bench


def test_run_arm_writes_results_errors_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    tasks = [{"id": "a", "task": "qa", "schema": {}}, {"id": "b", "task": "qb", "schema": {}}]
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None, tasks_file=None: [t for t in tasks if not ids or t["id"] in ids])
    calls = []

    def fake(task, arm):
        calls.append(task["id"])
        if task["id"] == "b":
            raise ValueError("schema broke")  # non-transient: no retry, goes to errors
        return {"data": {"x": 1}, "latency_s": 1.0, "cost_usd": 0.01}, {"raw": True}
    monkeypatch.setitem(bench.RUNNERS, "linkup", fake)
    monkeypatch.setitem(bench.ARMS, "t-arm", bench.Arm("t-arm", "linkup", "low"))
    st = bench.run_arm("t-arm", log=lambda *a: None)
    assert st == {"ok": 1, "error": 1} and calls == ["a", "b"] or sorted(calls) == ["a", "b"]
    assert (tmp_path / "t-arm" / "traces" / "a.json.gz").exists()
    err = [json.loads(l) for l in (tmp_path / "t-arm" / "errors.jsonl").read_text().splitlines()]
    assert err[0]["task_id"] == "b" and "schema broke" in err[0]["error"]
    calls.clear()
    bench.run_arm("t-arm", log=lambda *a: None)
    assert calls == ["b"]  # a is done; only the failed one is retried


def test_transient_errors_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None, tasks_file=None: [{"id": "a", "task": "q", "schema": {}}])
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    n = {"c": 0}

    def flaky(task, arm):
        n["c"] += 1
        if n["c"] < 2:
            raise RuntimeError("529 overloaded")
        return {"data": {}, "latency_s": 1.0, "cost_usd": 0.0}, {}
    monkeypatch.setitem(bench.RUNNERS, "linkup", flaky)
    monkeypatch.setitem(bench.ARMS, "t2", bench.Arm("t2", "linkup", "low"))
    assert bench.run_arm("t2", log=lambda *a: None) == {"ok": 1, "error": 0}
    row = json.loads((tmp_path / "t2" / "results.jsonl").read_text())
    assert row["attempts"] == 2


def test_high_subset_ids_exist():
    ids = {t["id"] for t in bench.load_bench_tasks()}
    assert set(bench.HIGH_SUBSET) <= ids and len(bench.HIGH_SUBSET) == 20


def test_tag_restored_after_arm(tmp_path, monkeypatch):
    from linkup_agent import cache
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None, tasks_file=None: [])
    monkeypatch.setitem(bench.ARMS, "t3", bench.Arm("t3", "exa", "low", tag="rep2"))
    bench.run_arm("t3", log=lambda *a: None)
    assert cache._settings["tag"] == ""


def test_linkup_arms_have_own_namespace_exa_rep1_default():
    assert bench.ARMS["linkup-medium"].tag == "linkup-medium"
    assert bench.ARMS["exa-medium"].tag == "" and bench.ARMS["exa-medium-rep2"].tag == "rep2"


def test_kind_tags_namespace_per_call_kind():
    from linkup_agent import cache
    cache.set_cache(tag="linkup-medium", kind_tags={"exa_agent": ""})
    try:
        k_exa = cache.cache_key("exa_agent", {"q": 1})
        k_llm = cache.cache_key("anthropic_messages", {"q": 1})
        cache.set_cache(tag="", kind_tags={})
        assert k_exa == cache.cache_key("exa_agent", {"q": 1})  # exa: default namespace
        assert k_llm != cache.cache_key("anthropic_messages", {"q": 1})  # linkup: own namespace
    finally:
        cache.set_cache(tag="", kind_tags={})


def test_run_pair_runs_both_agents_same_task_together(tmp_path, monkeypatch):
    import threading
    from linkup_agent import cache
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None, tasks_file=None: [{"id": "a", "task": "q", "schema": {}},
                                                                    {"id": "b", "task": "q", "schema": {}}])
    barrier = threading.Barrier(2, timeout=5)  # deadlocks unless both agents run the same task concurrently
    seen = []

    def runner(name):
        def f(task, arm):
            seen.append((name, task["id"], cache._settings["kind_tags"].get("exa_agent"), cache._settings["tag"]))
            barrier.wait()
            return {"data": {}, "latency_s": 1.0, "cost_usd": 0.0}, {}
        return f
    monkeypatch.setitem(bench.RUNNERS, "linkup", runner("linkup"))
    monkeypatch.setitem(bench.RUNNERS, "exa", runner("exa"))
    monkeypatch.setitem(bench.ARMS, "L", bench.Arm("L", "linkup", "low"))
    monkeypatch.setitem(bench.ARMS, "E", bench.Arm("E", "exa", "low", tag="rep2"))
    st = bench.run_pair("L", "E", concurrency=1, log=lambda *a: None)
    assert st == {"L": {"ok": 2, "error": 0}, "E": {"ok": 2, "error": 0}}
    assert all(k == "rep2" and t == "L" for _, _, k, t in seen)
    assert cache._settings["kind_tags"] == {} and cache._settings["tag"] == ""
    row = json.loads((tmp_path / "E" / "results.jsonl").read_text().splitlines()[0])
    assert "started_at" in row


def test_score_refuses_when_keys_not_frozen_or_changed(tmp_path, monkeypatch):
    import pytest
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"id": "a"}\n')
    monkeypatch.setattr(bench, "TASKS_PATH", tasks)
    monkeypatch.setattr(bench, "KEYS_LOCK", tmp_path / "lock.json")
    with pytest.raises(RuntimeError, match="not frozen"):
        bench.check_keys_frozen()
    (tmp_path / "lock.json").write_text(json.dumps({"sha256": bench.keys_hash()}))
    assert bench.check_keys_frozen() == bench.keys_hash()
    tasks.write_text('{"id": "b"}\n')
    with pytest.raises(RuntimeError, match="changed after freezing"):
        bench.check_keys_frozen()


def test_traps2_arms_use_own_file_and_freeze_record(tmp_path, monkeypatch):
    tl, ll = bench._paths("tasks_traps2.jsonl")
    assert tl.name == "tasks_traps2.jsonl" and ll.name == "KEYS_FROZEN_traps2.json"
    assert bench._paths(None)[1] == bench.KEYS_LOCK
    assert bench.ARMS["exa-medium-traps2"].tasks_file == "tasks_traps2.jsonl"
    ids = {t["id"] for t in bench.load_bench_tasks(tasks_file="tasks_traps2.jsonl")}
    assert {"u01", "u20", "c01", "c07"} <= ids and len(ids) == 27
