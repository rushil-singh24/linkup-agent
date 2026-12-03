"""The README's effort table must match EFFORTS, so the documented minimums and caps cannot drift."""

import re

from linkup_agent.agent import EFFORTS
from linkup_agent.cache import REPO_ROOT

ROW = re.compile(r"^\|\s*(low|medium|high)\s*\|[^|]*\|\s*(\d+) / (\d+)\s*\|\s*(\d+) / (\d+)\s*\|\s*$", re.M)


def test_readme_effort_table_matches_config():
    text = (REPO_ROOT / "README.md").read_text()
    section = text[text.index("### Effort levels"):]
    rows = {m.group(1): tuple(int(g) for g in m.groups()[1:]) for m in ROW.finditer(section)}
    assert set(rows) == set(EFFORTS), f"README effort table rows: {sorted(rows)}"
    for level, (min_s, min_f, max_s, max_f) in rows.items():
        cfg = EFFORTS[level]
        assert (min_s, min_f, max_s, max_f) == (cfg.min_searches, cfg.min_fetches, cfg.max_searches, cfg.max_fetches), level
