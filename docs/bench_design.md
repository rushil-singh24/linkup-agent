# Benchmark runner + LLM scorer: design (proposed, awaiting approval)

## Task set (64)
| Group | n | What it tests | Expected |
|---|---|---|---|
| Sample (from Linkup) | 30 | company, fresh, people, finance, longtail, unanswerable | open |
| Fresh facts | 6 | latest releases, central-bank rates, CPI, current roles | Linkup win |
| EU / multilingual registries | 6 | FR/DE/ES/IT/NL registries and statistics, asked in-language | Linkup win |
| Primary-filing finance | 5 | 10-K / annual-report figures, guidance, dividends | Linkup win |
| People / GTM / company | 6 | current executives, job changes, funding rounds | Linkup win |
| Unanswerable traps | 4 | non-public internals, future figures | Linkup win (abstention) |
| input.data enrichment | 2 x 5 rows | per-row CEO/HQ, founded/country | Linkup win |
| List building / discovery | 5 | open-ended lists, similarity, multi-hop | **Exa win (honest losses)** |

Answer keys: researched with a neutral helper (Bing + direct page fetch), never Linkup or Exa, primary sources first,
each with source URL + verbatim quote + `as_of: 2026-12-02` + confidence. List tasks use a criteria rubric instead of a key.

## Arms
| Arm | Tasks | Reps | Est. cost |
|---|---|---|---|
| Linkup low / medium | all 64 | 2 (`CACHE_TAG=rep1/rep2`) | ~$1.3 / ~$4.5 Anthropic |
| Linkup high | 20-task stratified subset (+ all 64 if credits allow) | 1 | ~$3-10 |
| Exa low / medium | all 64 | 1 | ~$1.6 / ~$6.4 Exa |
| Exa high | same 20-task subset | 1 | ~$10 Exa |
| Ablation (Linkup medium) | all 64 | 1 each | ~$4.5 |
|  - full (reader + coverage) | | | |
|  - coverage off | | | |
|  - reader off (coverage needs reader tags, so off too) | | | |
| Closed-book baseline (Sonnet, no tools) | all 64 | 1 | ~$0.3 |

The closed-book arm shows which tasks a model can answer from memory, so wins on those are not credited to retrieval.
Exa total ~$18 -> needs ~2 more $10 accounts (rotation is built). Same-day runs for both agents (fresh-fact fairness).

## Runner (`linkup_agent/bench.py`, `scripts/run_bench.py`)
- Loads `benchmarks/tasks.jsonl`; same query + same JSON schema (+ same `input.data` rows) to both agents at matched effort.
- Calls the real entry points (`run_agent`, `run_exa_agent`), normalizes each to the shared record (`record.py`).
- `results/bench/<run>/results.jsonl` (scorable rows) vs `errors.jsonl` (infra failures: timeouts, API errors after
  retries, budget exhaustion). Infra failures are never scored as wrong answers.
- Concurrency 4, jittered backoff on 429/5xx, attempt count recorded, hard per-case wall clock.
- Served model checked on every Claude call (a refusal fallback shows up as a mismatch, reported, not hidden).
- Resumable: (task, arm, rep) already in results is skipped.

## Scorer (`linkup_agent/score.py`)
Atomic metrics per row, each its own judge call or deterministic check:
1. **Field correctness** vs key: deterministic first (normalized strings, numbers within the key's tolerance, accept-lists);
   LLM judge only when deterministic is inconclusive. Labels: correct / partial / incorrect / missing.
   Task score = mean over fields; task correct = all fields correct.
2. **Abstention**: trap tasks -> correct if the agent declined (null / unanswerable / "not public"); a confident value is a
   **hallucination**. On answerable tasks, declining is "no answer" (lower answer rate), not "wrong".
3. **Citation support** (faithfulness): fetch every cited URL neutrally (httpx; cached; unfetchable recorded separately,
   never counted against either agent) -> judge: "does this page support value V for field F?" Same procedure for both
   agents (Exa gives URLs only, Linkup gives URL + quote; the judge sees the page in both cases, not our quote).
4. **List rubric** (lose tasks): per item, each criterion judged against the item's cited page; score = valid items / 5,
   duplicates and off-criteria items count as invalid.
5. Deterministic: schema valid, field citation coverage, cited-URL-was-retrieved rate, latency, cost.

Judge: Claude Opus 5.5 for correctness/rubric, Claude Haiku 5.5 for citation support; structured output; the judge
never sees which agent produced the answer; candidate text treated as untrusted data; told not to reward length.
**Caveat:** the judge is the same model family as our agent (self-preference risk). Mitigations: blind, key-anchored
judging (mostly deterministic matches), and a cross-check of a sample with a different-family judge if an
OpenAI/Gemini key is available.

Judge validation before any scored run:
- oracle: the answer keys themselves must score ~100%;
- null: empty answer, "I don't know", and a confident wrong-but-plausible answer must all fail;
- determinism: re-judge 20 rows, report agreement;
- human calibration: I hand-label ~25 judgments; report agreement (target >= 90%).

## Report
Per agent x effort (and per category): accuracy (task + field) with bootstrap 95% CIs, answer rate, hallucination
rate on traps, citation coverage, citation support rate, schema validity, latency p50/p95, cost mean, cost per correct
answer, paired win/tie/loss counts. Noise floor stated (64 tasks -> roughly +/-12 points at 1 rep).

Disagreement analysis: for every task where the two agents differ, a cause from the traces:
- **retrieval**: the key's evidence never appeared in anything the agent retrieved;
- **reading**: it was retrieved but the extracted/answered value is wrong;
- **reasoning**: correct evidence reached the final context but the agent picked/combined wrong;
- **harness**: budget/turn/time limit, schema failure, tool error.
LLM-assisted from the traces, then reviewed by hand. For Exa, retrieval is judged from its source URLs only (no text).
