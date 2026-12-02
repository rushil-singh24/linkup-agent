"""One cheap Exa Agent run (effort=low, $0.025) to verify the key, response shape and ledger.

    uv run python scripts/exa_smoke.py
"""

import json
from pathlib import Path

from linkup_agent.exa_client import REPO_ROOT, run_exa_agent, spent

schema = {
    "type": "object",
    "properties": {"ceo": {"type": "string"}, "hq_city": {"type": "string"}},
    "required": ["ceo", "hq_city"],
}

res = run_exa_agent(
    "Who is the CEO of Datadog and where is it headquartered?",
    effort="low",
    output_schema=schema,
    task_id="smoke-7",
)
out = REPO_ROOT / "results" / "smoke" / f"exa_{res.run_id}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"raw": res.raw, "events": res.events}, indent=2))

print("status:", res.status, "| stop:", res.stop_reason)
print("structured:", json.dumps(res.structured))
print("grounding:", json.dumps(res.grounding)[:600])
print(f"cost: ${res.cost_usd} | latency: {res.latency_s:.1f}s | events: {len(res.events)}")
print(f"ledger total for account: ${spent():.3f}")
print("saved:", out.relative_to(REPO_ROOT))
