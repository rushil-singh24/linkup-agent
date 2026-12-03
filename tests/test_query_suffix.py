"""The nullhint arm appends the instruction to every query it sends to Exa, and no other Exa arm changes."""

from types import SimpleNamespace

from linkup_agent import bench, exa_client
from linkup_agent.bench import ARMS

HINT = "Return null for any field that is not publicly available."


def _fake_exa(captured):
    def fake(query, effort, schema=None, input_data=None, task_id=None, fetch_events=True):
        captured.append(query)
        return SimpleNamespace(status="completed", stop_reason="done", run_id="r", raw={}, events=[], cached=False,
                               latency_s=1.0, cost_usd=0.1, answer="x", data={}, citations=[], usage={})
    return fake


def test_nullhint_arm_definition():
    arm = ARMS["exa-medium-traps2-nullhint"]
    assert (arm.agent, arm.effort, arm.tasks_file, arm.query_suffix) == ("exa", "medium", "tasks_traps2.jsonl", HINT)
    assert arm.tag == arm.name  # its own cache namespace: it cannot replay the original Exa run
    assert ARMS["exa-medium-traps2"].tag != arm.tag and ARMS["exa-medium-traps2"].query_suffix == ""


def test_suffix_is_appended_to_the_exa_query(monkeypatch):
    sent = []
    monkeypatch.setattr(exa_client, "run_exa_agent", _fake_exa(sent))
    monkeypatch.setattr("linkup_agent.record.from_exa", lambda r, q, tid, schema: {"query": q})
    task = {"id": "u01", "task": "How many API keys had Linkup issued?", "schema": {}}
    rec, _ = bench.run_exa(task, ARMS["exa-medium-traps2-nullhint"])
    assert sent == [f"{task['task']} {HINT}"] and rec["query"] == sent[0]
    sent.clear()
    bench.run_exa(task, ARMS["exa-medium-traps2"])
    assert sent == [task["task"]]
