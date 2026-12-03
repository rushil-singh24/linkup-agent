import pytest

from linkup_agent import cache, spend


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    """Never let tests read or write the real results/cache."""
    cache.set_cache(enabled=True, tag="", directory=tmp_path / "cache")
    yield
    cache.set_cache(enabled=True, tag="", directory=cache.REPO_ROOT / "results" / "cache")


@pytest.fixture(autouse=True)
def isolated_spend_ledger(tmp_path, monkeypatch):
    """Never let tests append to the real results/anthropic_spend.jsonl (the README cites it as the real total)."""
    monkeypatch.setattr(spend, "LEDGER", tmp_path / "anthropic_spend.jsonl")
