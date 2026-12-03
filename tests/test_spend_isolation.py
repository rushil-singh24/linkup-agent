"""Tests must not touch the real Anthropic spend ledger."""

from linkup_agent import spend
from tests.test_safety import FakeClient, tools_factory
from linkup_agent.agent import run_agent


def test_ledger_is_redirected_away_from_repo():
    assert spend.LEDGER != spend.REPO_ROOT / "results" / "anthropic_spend.jsonl"


def test_run_agent_writes_only_to_the_temp_ledger():
    real = spend.REPO_ROOT / "results" / "anthropic_spend.jsonl"
    before = real.read_bytes() if real.exists() else None
    run_agent("q", "low", client=FakeClient(in_tok=40_000), tools_factory=tools_factory)
    assert spend.LEDGER.exists() and spend.anthropic_spent() > 0  # the cost was recorded, in the temp file
    assert (real.read_bytes() if real.exists() else None) == before
