import pytest

from linkup_agent import cache


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    """Never let tests read or write the real results/cache."""
    cache.set_cache(enabled=True, tag="", directory=tmp_path / "cache")
    yield
    cache.set_cache(enabled=True, tag="", directory=cache.REPO_ROOT / "results" / "cache")
