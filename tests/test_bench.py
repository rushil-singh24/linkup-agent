import json

from linkup_agent import bench


def test_run_arm_writes_results_errors_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    tasks = [{"id": "a", "task": "qa", "schema": {}}, {"id": "b", "task": "qb", "schema": {}}]
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None: [t for t in tasks if not ids or t["id"] in ids])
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
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None: [{"id": "a", "task": "q", "schema": {}}])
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
    monkeypatch.setattr(bench, "load_bench_tasks", lambda ids=None: [])
    monkeypatch.setitem(bench.ARMS, "t3", bench.Arm("t3", "exa", "low", tag="rep2"))
    bench.run_arm("t3", log=lambda *a: None)
    assert cache._settings["tag"] == ""


def test_linkup_arms_have_own_namespace_exa_rep1_default():
    assert bench.ARMS["linkup-medium"].tag == "linkup-medium"
    assert bench.ARMS["exa-medium"].tag == "" and bench.ARMS["exa-medium-rep2"].tag == "rep2"
