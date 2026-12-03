import httpx

from linkup_agent import cache
from linkup_agent.linkup_tools import LinkupTools


def setup_function(_):
    pass


def test_cached_call_keeps_original_latency(tmp_path):
    cache.set_cache(enabled=True, tag="", directory=tmp_path)
    calls = []

    def fn():
        calls.append(1)
        return {"x": 1}

    v1, m1 = cache.cached_call("k", {"a": 1, "b": [2]}, fn, cost_usd=0.5)
    v2, m2 = cache.cached_call("k", {"b": [2], "a": 1}, fn, cost_usd=0.5)  # key order must not matter
    assert v1 == v2 == {"x": 1} and len(calls) == 1
    assert m1["cached"] is False and m2["cached"] is True
    assert m2["latency_s"] == m1["latency_s"] and m2["cost_usd"] == 0.5


def test_tag_and_disable(tmp_path):
    cache.set_cache(enabled=True, tag="", directory=tmp_path)
    cache.cached_call("k", {"a": 1}, lambda: 1)
    cache.set_cache(tag="rep2")
    assert cache.get("k", {"a": 1}) is None  # separate namespace
    cache.set_cache(enabled=False, tag="")
    assert cache.get("k", {"a": 1}) is None
    cache.set_cache(enabled=True)
    assert cache.get("k", {"a": 1}) is not None


def test_linkup_replay_is_free_and_same_latency(tmp_path):
    cache.set_cache(enabled=True, tag="", directory=tmp_path)
    hits = []

    def handler(req):
        hits.append(1)
        return httpx.Response(200, json={"results": [{"name": "n", "url": "https://a.com", "content": "c"}]})

    def mk():
        return LinkupTools(3, 1, 0, ["fast"], 500, 1000, client=httpx.Client(transport=httpx.MockTransport(handler)))

    t1 = mk(); _, _, r1 = t1.search("q", "fast")
    t2 = mk(); _, _, r2 = t2.search("q", "fast")
    assert len(hits) == 1
    assert r2["cached"] and r2["latency_s"] == r1["latency_s"]
    assert t2.cost_usd == t1.cost_usd == 0.005 and t2.real_cost_usd == 0.0 and t1.real_cost_usd == 0.005
    assert t2.was_seen("https://a.com")  # replayed results still feed citation checks


def teardown_module(_):
    cache.set_cache(enabled=True, tag="", directory=cache.REPO_ROOT / "results" / "cache")


def test_corrupt_entry_is_a_miss_and_parallel_puts_do_not_collide(tmp_path):
    import threading
    from linkup_agent import cache
    cache.set_cache(enabled=True, directory=tmp_path)
    p = cache._path("k", cache.cache_key("k", {"a": 1}))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x84#garbage")
    assert cache.get("k", {"a": 1}) is None
    ts = [threading.Thread(target=cache.put, args=("k", {"a": 1}, {"v": i}, 0.1)) for i in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert cache.get("k", {"a": 1})["value"]["v"] in range(16)
    assert not list(p.parent.glob("*.tmp"))
