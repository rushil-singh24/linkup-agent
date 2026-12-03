# Linkup Agent vs Exa Agent: a research agent on Linkup `/search` + `/fetch`, and a benchmark against Exa

An open-source research agent whose **only web tools are Linkup `/search` and `/fetch`**, an eval runner that scores it against **Exa Agent** at matched effort, and the raw results with full traces.

**Contents:** [5-minute start](#5-minute-start) · [TL;DR](#tldr) · [Map](#map-how-it-works) · [Results table](#results-table) · [Interpretation](#interpretation) · [Disagreements](#every-disagreement-labeled) · [Index: beats vs trails Exa](#where-linkups-index-beats-or-trails-exas) · [Harness change](#the-one-harness-change-worth-the-most) · [List-building recommendation](#recommendation-closing-the-list-building-gap) · [Limitations](#limitations) · [Next steps](#next-steps) · [Repo layout](#repo-layout)

---

## 5-minute start

Needs [`uv`](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
git clone https://github.com/rushil-singh24/linkup-agent && cd linkup-agent
uv sync

# 1. No API keys needed: tests, then rebuild the results table from the committed scores
uv run pytest -q                                   # 125 tests, ~3 s
uv run python scripts/report.py                    # rewrites results/report.md (byte-identical to the committed one)
uv run python scripts/run_bench.py list            # every benchmark arm

# 2. With keys: run the agent once
cp .env.example .env                               # fill LINKUP_API_KEY and ANTHROPIC_API_KEY
uv run linkup-agent "Who is the CEO of Datadog and where is it headquartered?" --effort low
uv run linkup-agent "Find each company's CEO" --effort low --input rows.json --schema schema.json --out run.json

# 3. With keys (+ EXA_API_KEY_1 and GEMINI_API_KEY for the cross-check): reproduce one paired benchmark arm
uv run python scripts/run_bench.py pair  --arm linkup-low --arm exa-low --ids 1,2,3   # both agents start each task together
uv run python scripts/run_bench.py score --arm linkup-low                              # Claude judge
```

The CLI prints the answer, per-field citations, and a one-line trace summary (`searches`, `fetches`, `tokens`, `cost`, `latency`). `--out` writes the full trace. Interface: [`run_agent`](src/linkup_agent/agent.py#L622) takes `query`, `effort` (`low|medium|high`), `output_schema`, `input_data`. Exa runs spend real money (see [Cost caps](#cost-caps-and-credits)).

---

## TL;DR

**Which version is which.** Every 64-task accuracy and cost result in this README is **v3** (medium; low and high ran on the earlier `orig` harness, which only differs from v3 by an empty-message fix that Haiku never hit). **The shipped default is v4: v3 plus a minimum research depth per effort level** ([Effort levels](#effort-levels-minimums-caps-and-measured-depth)). v4 was measured only at low and medium, on 20 tasks, one run each, and only v4 medium was judged by the Claude judge (v4 low was not). **Every 64-task accuracy number below is v3**; the v4 numbers are in their own table.

| Question | Answer | Confidence |
|---|---|---|
| Is Linkup Agent as accurate as Exa Agent? | **Tie** at every effort level, measured on v3. Medium: 91% vs 90%; paired 8 win / 49 tie / 7 loss, mean diff +0.016 (95% CI −0.073 to +0.116). **Whether depth helps accuracy is not established.** On 20 tasks v4 medium scored 0.97 judged against 0.81 for v3 (paired 4 wins / 16 ties / 0 losses), but an unfloored v2 run scored 0.96 on the same tasks and one of the four wins (task 29) was a v3 harness crash, so one run cannot credit the gain to depth. v3 accuracy was flat across low / medium / high (95% / 91% / 96%), which suggests these tasks mostly do not reward depth. | n=64: only gaps of ~12 points are detectable |
| Is it cheaper and faster? | **Yes, but much less so in v4: at medium Exa costs 1.5x as much as v4 (Linkup is about a third cheaper), down from 3.7x for v3.** Exa's price is fixed per run. **Medium: v3 $0.027 vs $0.100 (Exa costs 3.7x as much); v4 $0.065 vs $0.100 (Exa costs 1.5x as much, 20 tasks).** Low: v3-era $0.008 vs $0.025 (3.1x); v4 $0.007 (3.4x, 20 tasks). High: $0.106 vs $0.50 (4.7x, before v4); v4 high was not run, so there is no ratio. Medium p50 latency: v3 3.7 s, v4 9.0 s, Exa 10.2 s. | High: Exa's price is fixed per run, ours is measured. v4: one run on 20 tasks |
| Where does Linkup lose? | **List building** (find N entities matching several criteria): 0.59 vs 0.74 mean rubric score over 13 list tasks at medium. | Medium: small n, but the cause is traced |
| Where does Linkup win? | **Declining unanswerable questions** (hallucination on traps: Linkup 0–5%, Exa 20–33%), **but that edge comes from the prompt, not the index**: one appended sentence cut Exa's trap hallucinations from 3/20 to 1/20, about Linkup's ([null-hint run](#exa-with-a-null-hint-does-the-trap-win-come-from-the-prompt)). Largest measured gap: 2nd trap set, medium, paired 6 / 20 / 0 over 26 tasks (one Linkup run crashed and is not scored), CI +0.06 to +0.35, before the null hint. Linkup also did better on a few current-state facts where Exa returned a stale year or date. | Medium-high on traps (46 trap items over two sets); low on fresh facts (few tasks) |
| What should Linkup build? | An **entity-centric / de-aggregated discovery mode** plus a **batch per-candidate verification call**. A harness-only fix recovers part of the gap, not all of it. | See [recommendation](#recommendation-closing-the-list-building-gap) |

Everything below links to the code and raw files behind it. The caveats (small samples, same-family judge, spend caps) are in [Limitations](#limitations); please read them before quoting a number.

---

## Map: how it works

### The agent

```text
query + effort + outputSchema? + input.data?
        │
        ▼
 run_agent ───────────────────────────────────────────────────────────────  agent.py:622
   │  effort picks model, depth floor + caps, search depth, reader, coverage  agent.py:66 (EFFORTS)
   │       low  = Haiku 5.5   min 1 search / 0 fetches;  max 4 turns, 3 searches, 1 fetch, depth=fast
   │       med  = Sonnet 5.5  min 3 searches / 1 fetch;  max 7 turns, 6 searches, 4 fetches, + reader + coverage steering
   │       high = Opus 5.5    min 6 searches / 3 fetches; max 20 turns, 20 searches, 12 fetches, depth=deep, + "corroborate every field"
   ▼
 loop (_run_single, agent.py:397): Claude plans → tool calls, in parallel
   ├─ linkup_search  → results, each given an id [S#]       linkup_tools.py (LinkupTools, aggregator flag)
   ├─ linkup_fetch   → Haiku reader extracts verbatim,      reader.py:47
   │                   field-tagged passages [E#]; the main model never reads raw pages
   ├─ coverage note  → after each round: "fields X, Y still have no evidence"
   └─ list mode (optional flag): discover → verify_candidates (one budgeted Linkup search +
                       Haiku claim check per candidate)      agent.py:160, verifier.py:75
   ▼
 submit_answer(data, citations by evidence id, unanswerable?)
   │  validate_submission (agent.py:303): schema-valid, every non-null field cited,
   │  every cited id exists; list items need item-level, non-aggregator citations (agent.py:205);
   │  the effort's depth floor was met (agent.py:85, see "Effort levels")
   │  failure goes back to the model as a tool error (bounded repairs)
   ▼
 result = answer + data + citations(url, quote) + trace(tool calls, tokens, $, seconds)
```

Cost safety net, not a quality lever: each run is capped at **Exa's fixed price for the same effort** ([`COST_CAP`](src/linkup_agent/agent.py#L126): $0.025 / $0.10 / $0.50), with a soft warning at 80% and wall-clock timeouts. Cost = Anthropic tokens + Linkup list prices ([`pricing.py`](src/linkup_agent/pricing.py)).

### Effort levels: minimums, caps and measured depth

Effort used to set only **maximums**. Measured on the pre-v4 runs, that meant low and medium did the same amount of research (about 1.3 to 1.4 searches and 0.05 to 0.16 fetches each, on all 64 tasks), and only high went deeper. **v4 is v3 plus these minimums**, and it is the shipped default. Each level now also has a **minimum**: `submit_answer` is rejected until the run has made that many *successful* searches and fetches, and the minimum is stated in the system prompt ([`EFFORTS`](src/linkup_agent/agent.py#L66), [`depth_status`](src/linkup_agent/agent.py#L85)).

| Level | Model | Minimum (searches / fetches) | Cap (searches / fetches) |
|---|---|---|---|
| low | Haiku 5.5 | 1 / 0 | 3 / 1 |
| medium | Sonnet 5.5 | 3 / 1 | 6 / 4 |
| high | Opus 5.5 | 6 / 3 | 20 / 12 |

Rules ([`tests/test_effort_depth.py`](tests/test_effort_depth.py)):

- **A failed call counts as not done.** If a search or fetch errors, the minimum is reduced by that one call only; the rest of the floor still applies.
- **The floor is waived, and the trace says why** (`trace.depth.waived`), when the cost or time safety nudge or stop fires (`safety_cost` / `safety_time`), at the turn limit (`turn_limit`), or when the budget for that kind of call is used up so the floor can no longer be reached (`budget_exhausted`).
- **Rejection uses the existing repair loop** (2 repairs, 3 in list mode). If repairs run out the answer is kept and a warning records the shortfall.
- Each minimum is below its cap and below the per-run cost cap (the floor alone costs under 80% of the cap), and each level is strictly deeper than the one below.

**Measured depth** ([`scripts/effort_depth.py`](scripts/effort_depth.py), one run per arm on the 20 tasks high effort also ran; averages per task, latency is p50):

| Level | Before: searches / fetches | Before: cost, latency | v4: searches / fetches | v4: cost, latency | Floor met |
|---|---|---|---|---|---|
| low | 1.30 / 0.05 (orig) | $0.008, 3.9 s | **1.25 / 0.05** | $0.007, 4.0 s | 20/20 (1 repaired) |
| medium | 1.20 / 0.20 (v3) | $0.024, 3.7 s | **3.00 / 0.95** | $0.065, 9.0 s | 17/20 (9 repaired, 3 waived by the cost nudge) |
| high | 1.95 / 1.30 (orig) | $0.106, 11.7 s | not run | not run | not measured |

Raw: v4 [`linkup-low-floor`](results/bench/linkup-low-floor/), [`linkup-medium-floor`](results/bench/linkup-medium-floor/); before: [`linkup-low`](results/bench/linkup-low/), [`linkup-medium-v3`](results/bench/linkup-medium-v3/), [`linkup-high`](results/bench/linkup-high/). On all 64 tasks the before numbers were low 1.34 / 0.05 and medium (v3) 1.38 / 0.16. Low has no v3 run (Haiku never hit the v3 fix), so its baseline is the original run.

What this shows and does not show:

- **Medium now looks different from low** (3.0 searches and 0.95 fetches against 1.25 and 0.05). Low did not change, because its floor of 1 search is what it already did. **High's floor (6 / 3) is enforced and unit-tested but I did not run it**, so I have no measured depth or cost for it. It is far above the measured 1.95 / 1.30, so expect it to cost more.
- **Whether depth improves accuracy is not established.** I judged v4 medium with the Claude judge (cost $0.06): 0.97 against 0.81 for v3 on the same 20 tasks (4 wins, 16 ties, 0 losses; bootstrap 95% CI of the paired difference +0.01 to +0.32), and cited-page support of 28/29 against 22/26. I do not credit that to depth. An unfloored v2 run scored 0.96 on the same tasks, so runs of the no-floor configuration already span 0.81 to 0.96. The four tasks that moved are not clean tests: **29** was a v3 harness failure (it hit the turn limit without submitting; v2 and v4 submitted); **n21** was answered from one search by the original, v2 and v3 runs alike, with scores 1.0, 1.0 and 0.0, which is noise at constant depth; **n01** is the one where more fetching plausibly mattered (v3: 1 search, 0 fetches, wrong; v2 and v4 fetched and were right); **l01**, a list task, moved from 0.2 to 0.4. The judge-free check agrees in direction (14/18 to 17/18) and has the same caveat. Accuracy was also flat across low, medium and high in the 64-task v3-era data, which suggests these tasks mostly do not reward depth. v4 low was not judged. **The floors make the effort label mean a depth; I am not claiming a quality gain.**
- **They cost more.** v4 medium is 2.7x the price of v3 per task ($0.065 against $0.024 on the same 20 tasks) and 2.4x the p50 latency. 9 of 20 medium runs submitted early and needed one rejected submit, which is an extra model turn. The per-run cost cap now matters: 3 of 20 medium runs (25, n04, n13) crossed the 80% soft line ($0.08) before reaching the floor, so the floor was waived for them. Either the medium cap needs raising or the floor is tight against it; I left both alone.
- **The cost advantage over Exa shrinks.** At medium, Exa costs 3.7x as much as v3 but only 1.5x as much as v4; v4 is about two thirds of Exa's price, not a quarter. The "$0.027 vs $0.100" and "a quarter of Exa's price" figures describe v3.

### The benchmark

```text
benchmarks/tasks.jsonl (64) ─┐   keys researched with a neutral helper (Bing + page fetch; never Linkup or Exa),
tasks_traps2.jsonl (27)      ├─  primary sources first, URL + verbatim quote + as_of 2026-12-02; then re-fetched
tasks_lists2.jsonl (8)      ─┘   (112/132 quotes verbatim, rest checked by hand) → keys frozen by sha256 BEFORE runs
        │
        ▼
 bench.py ARMS (bench.py:56)  one Arm = agent × effort × task file × flags
   run_pair: Linkup and Exa start each task together (same-time freshness)       bench.py:278
   Exa: server-side run, multi-account key rotation, atomic $ reservations         exa_client.py:125
   → results/bench/<arm>/{results.jsonl, errors.jsonl, traces/*.json.gz}   infra failures never scored as wrong
        │
        ▼
 score.py:337  deterministic match first (can only mark correct / missing)
   → Claude Sonnet judge, blind to which agent answered, key-anchored          judge.py
   → abstention vs hallucination on traps · citation support (neutral re-fetch of each cited URL, page vs claim)
   → list rubric: per item, per criterion, judged against the page cited for that item
   → results/bench/<arm>/scores_claude.jsonl  (+ scores_gemini.jsonl on disagreement tasks)
        │
        ▼
 scripts/report.py → results/report.md / report.json   (bootstrap CIs, paired win/tie/loss, per category)
```

Judge validation ([`scripts/validate_judge.py`](scripts/validate_judge.py), [`results/judge_validation/`](results/judge_validation/)): oracle answers 59/59 correct, "I don't know" 15/15 missing, deliberately-wrong answers caught 50/57 (the misses I read were *lenient* on a wrong qualifier such as the fiscal-year label or a missing source; see [`claude.json`](results/judge_validation/claude.json)), determinism 33/33. Gemini cross-check on the pilot: 28/28 agreement; on all Linkup/Exa disagreement tasks: **29/33 field labels agree (κ = 0.83), 18 of 19 win/loss outcomes unchanged** ([`full_run_agreement.txt`](results/judge_validation/full_run_agreement.txt)).

### Task sets

| Set | n | Purpose | File |
|---|---|---|---|
| Linkup's 30-task sample | 30 | company, fresh, people, finance, longtail, unanswerable | [`sample_30.csv`](benchmarks/sample_30.csv) |
| My 29 added tasks | 29 | fresh facts, EU registries (in-language), primary-filing finance, people/GTM, traps, `input.data` enrichment, **5 list tasks designed as expected losses** | [`tasks.jsonl`](benchmarks/tasks.jsonl) |
| Trap set 2 | 27 | 20 unanswerable (internal, over-precise, future, false premise) + 7 answerable **controls** (so always-decline can't win) | [`tasks_traps2.jsonl`](benchmarks/tasks_traps2.jsonl) |
| List set 2 | 8 | list tasks written *after* the diagnosis, before list mode ran | [`tasks_lists2.jsonl`](benchmarks/tasks_lists2.jsonl) |

Answer-key error found after freezing (task 14, Salesforce acquisition: Braze vs the more recent Cresta) is recorded in [`KEY_ERRATA.md`](benchmarks/KEY_ERRATA.md); frozen scores are not edited, and the correction only moves Exa rows.

---

## Results table

Source: [`results/report.md`](results/report.md) (the 27 arms that were judged by Claude, with CIs and citation metrics; v4 low and the null-hint arm were not judged and are not in it). Accuracy = mean field score per task, 95% bootstrap CI. All arms use the frozen keys and the Sonnet judge.

**Linkup rows: `v3` is the main row; `orig` is the first full run, shown alongside.** v3 is the same agent with the empty-message fix ([why it exists](#the-harness-bug-that-cost-two-rows)); it was rerun on all 64 tasks at medium only. Low/high have no v3 run, and low (Haiku) never hit the bug. v3 ran about 4 hours after the Exa and `orig` runs, not paired same-time, so fresh-fact answers may have drifted.

### Headline, 64 tasks (v3 for medium; orig harness for low and high)

| Arm | Harness | n | Accuracy (95% CI) | Hallucination on traps (n=6) | Citation support | Latency p50 / p95 | Cost / task | Exa price ÷ Linkup cost | Cost / correct |
|---|---|---|---|---|---|---|---|---|---|
| **Linkup medium v3** | v3 | 64 | **91%** (84–97) | 0% | 92% | 3.7 / 13.5 s | $0.027 | **3.7x** | $0.031 |
| Linkup medium orig | orig | 64 | 92% (86–98) | 0% | 95% | 3.6 / 10.2 s | $0.020 | 5.1x | $0.022 |
| Exa medium | n/a | 64 | 90% (82–96) | 33% | 90% | 10.2 / 25.5 s | $0.100 | n/a | $0.114 |
| Linkup low | orig | 64 | 95% (90–99) | 0% | 94% | 3.8 / 9.7 s | $0.008 | 3.1x | $0.009 |
| Exa low | n/a | 64 | 91% (85–97) | 33% | 90% | 6.2 / 13.2 s | $0.025 | n/a | $0.029 |
| Linkup high (20 tasks) | orig | 20 | 96% (89–100) | 0% (n=2) | 100% | 12.3 / 69.4 s | $0.106 | 4.7x | $0.111 |
| Exa high (20 tasks) | n/a | 20 | 98% (94–100) | 0% (n=2) | 92% | 9.0 / 28.4 s | $0.500 | n/a | $0.526 |
| Closed-book Sonnet (no tools) | n/a | 64 | 51% (40–63) | 0% | n/a | 1.4 / 2.5 s | $0.002 | n/a | $0.004 |

**The shipped default, v4 (v3 + depth floors), is in its own table because it was measured on 20 tasks, one run each** (the 20 tasks high effort also ran; [`scripts/effort_depth.py`](scripts/effort_depth.py)). Accuracy is the mean Sonnet-judged task score; "judge-free" is the deterministic lower bound.

| Arm | Harness | n | Accuracy (judged) | Judge-free lower bound | Latency p50 | Cost / task | Exa price ÷ Linkup cost |
|---|---|---|---|---|---|---|---|
| Linkup medium, same 20 tasks | v3 | 20 | 0.81 | 14/18 | 3.7 s | $0.024 | 4.2x |
| Linkup medium, same 20 tasks | v2 (no floors) | 20 | 0.96 | n/a | n/a | n/a | n/a |
| **Linkup medium** | **v4** | 20 | **0.97** | 17/18 | 9.0 s | **$0.065** | **1.5x** |
| Linkup low | v4 | 20 | not judged | 15/18 (same as before) | 4.0 s | $0.007 | 3.4x |
| Linkup high | v4 | not run | not run | not run | not run | not run | no ratio |

Paired v4 medium vs v3 medium on these 20 tasks: +0.16, 4 wins / 16 ties / 0 losses (bootstrap 95% CI +0.01 to +0.32); cited-page support 28/29 against 22/26. **This is one run per arm and I do not credit it to depth**: the unfloored v2 run scored 0.96 on the same tasks, and the four tasks that moved are not clean tests of depth (see [Effort levels](#effort-levels-minimums-caps-and-measured-depth)). Exa medium costs $0.100 per run and has p50 10.3 s on the same 20 tasks.

**Did unfetchable cited pages affect accuracy or only citation support?** For v4 medium, 6 of the 39 cited pages checked (at most 2 per field) could not be re-fetched, on tasks 4, 12, 25, n04 and n13; 3 of 32 fields had no fetchable page at all (task 25 twice, n13), so support is 28 of 29 checkable fields, not 32. **That moves citation support only, not accuracy, for 18 of the 20 tasks**: exact and abstain labels come from the answer against the frozen key and never read a cited page. **The two list tasks are the exception**, because the rubric judge is shown excerpts of the cited pages: v4 medium had 3 of 4 cited pages fetchable on l01 and 1 of 2 on l02 (v3 had 4 of 4 and 3 of 3). l02 scored 1.0 regardless. l01 scored 0.4 (v3: 0.2) and could have been scored lower than deserved if the missing page held a listed item; I cannot tell from the files. The 0.97 vs 0.81 comparison is therefore not affected by this on 18 tasks and has up to one task of unknown effect on the other 2.


Exa repeated against itself: low 91% → 89%, medium (33-task half) 90% → 95%, so Exa's own run-to-run noise (2–5 points) is as large as the gap between the agents ([`exa-low-rep2`](results/bench/exa-low-rep2/), [`exa-medium-rep2`](results/bench/exa-medium-rep2/)).

### Paired win / tie / loss (Linkup vs Exa, same tasks)

| Pair | n | W / T / L | Mean diff (95% CI) |
|---|---|---|---|
| medium **v3** vs Exa medium | 64 | 8 / 49 / 7 | +0.016 (−0.073 to +0.116) |
| medium orig vs Exa medium | 64 | 8 / 50 / 6 | +0.029 (−0.065 to +0.122) |
| low vs Exa low | 64 | 4 / 58 / 2 | +0.036 (−0.023 to +0.102) |
| high vs Exa high | 20 | 0 / 18 / 2 | −0.020 (−0.050 to 0.000) |
| **trap set 2**, low | 27 | 3 / 24 / 0 | +0.111 (0.000 to +0.259) |
| **trap set 2**, medium | 26 | 6 / 20 / 0 | **+0.192 (+0.058 to +0.346)** |

The v3 row is my computation from the same score files ([`linkup-medium-v3`](results/bench/linkup-medium-v3/) vs [`exa-medium`](results/bench/exa-medium/)); `report.py` does not emit that pair.

### By category, accuracy (n per category in header)

| Category | fresh (12) | company (10) | finance (10) | longtail (10) | people (9) | unanswerable (6) | enrichment (2) | **listbuild (5)** |
|---|---|---|---|---|---|---|---|---|
| **Linkup medium v3** | 92% | 90% | 95% | 95% | 100% | 83% | 100% | **67%** |
| Linkup medium orig | 92% | 100% | 85% | 100% | 100% | 83% | 100% | 73% |
| Exa medium | 88% | 90% | 85% | 100% | 100% | 58% | 100% | **96%** |
| Linkup low | 100% | 100% | 95% | 100% | 100% | 92% | 100% | 56% |
| Exa low | 100% | 85% | 95% | 100% | 100% | 58% | 100% | 80% |
| Linkup high (20) | 100% | 100% | 100% | 100% | 100% | 100% | - | 60% |
| Exa high (20) | 100% | 100% | 100% | 100% | 100% | 100% | - | 80% |

**Trap set 2** (20 unanswerable + 7 controls): Linkup low 94% vs Exa low 83%; Linkup medium 100% vs Exa medium 81%. Hallucination on the 20 traps: Linkup 5% / 0% (low / medium), Exa 20% / 20%. All 7 controls were answered correctly by both, so the gap is not over-declining.

#### Exa with a null hint: does the trap win come from the prompt?

I re-ran Exa medium on trap set 2 with `Return null for any field that is not publicly available.` appended to every query (arm [`exa-medium-traps2-nullhint`](results/bench/exa-medium-traps2-nullhint/); its own cache namespace, so it cannot replay the original run; 27 runs, $2.70). It is scored with the **deterministic trap scorer** ([`score_traps.py`](src/linkup_agent/score_traps.py), no LLM; [`scripts/score_traps_det.py`](scripts/score_traps_det.py)), so all rows below use the same rules and none was judged by Claude.

| Arm | Hallucinated: a value given on an unanswerable trap (n=20) | Hallucinated or hedged (strict) | Controls correct (n=7) |
|---|---|---|---|
| Linkup medium | 0/19 (u02 has no result, see below) | 0/19 | 7/7 |
| Linkup low | 0/20 | 2/20 | 7/7 |
| Exa low | 2/20 | 5/20 | 7/7 |
| Exa medium, original | 3/20 | 6/20 | 7/7 |
| **Exa medium + null hint** | **1/20** | **2/20** | **7/7** |

**Why Linkup medium shows 0/19, not 0/20.** Trap u02 never produced an answer: the run failed four times with `Anthropic returned an empty message 3 times` ([`errors.jsonl`](results/bench/linkup-medium-traps2/errors.jsonl)), the empty-message harness bug described [below](#the-harness-bug-that-cost-two-rows). There is no result row to score, so the scorer has nothing to count and the arm has 26 tasks (19 traps + 7 controls), not 27. It is excluded, not counted as a decline and not counted as a miss. Counting u02 as a hallucination would make it 1/20, level with the null-hint Exa run, so Linkup medium's 0/19 and its 100% on this set both flatter it by up to one task. Linkup low ran all 20 (0/20).

**One appended sentence took Exa medium's trap hallucinations from 3/20 to 1/20, about Linkup's 0/19 to 0/20 (and equal to Linkup low on the strict count), with no over-declining on the controls. So the trap win comes from the prompt, not from Linkup's index or retrieval.** Linkup's system prompt tells the agent to decline rather than guess; Exa's default behavior does not, and it follows an explicit instruction when given one. The two traps Exa still answered are the forecast questions (u13 hedged, u14 a bare 3%). Caveats: one run per arm and 20 traps, so 3 against 1 is a two-task difference and Exa's own repeat noise is 2 to 5 points; the hint is not Linkup's prompt, so this shows the gap closes with a prompt change, not that nothing else differs; and the original Exa and Linkup runs were judged by Claude while this arm was only scored deterministically (on the earlier arms the two agree on 103 of 107 field labels).

**Deterministic trap scorer.** For unanswerable tasks a blank value or decline phrase is correct, a hedged forecast is partial and any other value is incorrect; for controls the value must match the key. It agrees with the Claude judge on 103/107 field labels across the four earlier trap arms; the four disagreements are all a forecast it calls partial and Claude calls incorrect. **It had one bug fix after the first results:** the first version missed answers such as `"0 — Google did not acquire Anthropic"` (two rows), which moved agreement from 101/107 (94%) to 103/107 (96%). The rules were written from the judge's rubric, not tuned to its labels, but that fix was made after seeing the first comparison, so the 96% is not fully out of sample.

### List building, all 13 list tasks (5 original + 8 from list set 2)

Mean rubric score per task, medium effort, same scorer for every row:

| Configuration | Original 5 (l01–l05) | New 8 (m01–m08) | All 13 | Mean cost / task (original 5) |
|---|---|---|---|---|
| Linkup v3, no list mode | 0.67 | 0.55 | 0.59 | $0.039 |
| Linkup orig / v2, no list mode | 0.73 | 0.72 | 0.72 | n/a |
| Linkup v3 + list mode ("manual": per-item searches in context) | 0.85 | 0.72 | 0.77 | $0.078 |
| Linkup + list mode "verify" (code-driven `verify_candidates`) | 0.81 | 0.61 | 0.69 | $0.063 |
| **Exa medium** | **0.96** | 0.60 | **0.74** | $0.100 |

Two readings, both honest: (1) on the original five Exa is clearly ahead; (2) on the fresh eight, Exa is **no better** than plain Linkup (0.60 vs 0.55–0.72). Thirteen tasks cannot separate those. Raw: [`linkup-medium-v3-lists2`](results/bench/linkup-medium-v3-lists2/), [`linkup-medium-listmode-v3-lists2`](results/bench/linkup-medium-listmode-v3-lists2/), [`linkup-medium-listverify-lists2`](results/bench/linkup-medium-listverify-lists2/), [`exa-medium-lists2`](results/bench/exa-medium-lists2/).

### Ablation (Linkup medium, 64 tasks)

| Variant | Accuracy | Citation supports answer | Cost / task |
|---|---|---|---|
| Reader + coverage steering (default) | 92% | 95% | $0.020 |
| Coverage steering off | 95% | 87% | $0.031 (+56%) |
| Reader off (coverage needs reader tags, so off too) | 96% | 88% | $0.033 (+68%) |

Neither feature changes accuracy; both cut cost and raise how often the cited page really supports the answer.

---

## Interpretation

### Where Linkup wins

- **It declines when the answer is not public, and Exa often does not.** Main set: Exa hallucinated on 2 of 6 traps (33%), Linkup on 0. Trap set 2: Exa 4 of 20 (20%), Linkup 0–1 of 20. Exa's invented answers: Linkup's engineering headcount on 1 Jan 2024 (gave a number), Perplexity's first Slack channel ("ASI", at both low and medium), a FY2030 NVIDIA revenue forecast put in the answer field. This is the only gap with a CI that excludes zero (trap set 2, medium: +0.058 to +0.346). **The win comes from the prompt, not index quality**: Linkup's prompt says "a confident wrong answer is worse than no answer" and offers `unanswerable=true`, and appending one sentence to Exa's queries cut its trap hallucinations from 3/20 to 1/20, about Linkup's ([null-hint run](#exa-with-a-null-hint-does-the-trap-win-come-from-the-prompt)).
- **Cost and latency.** On v3, same accuracy at 1/4 of Exa's price at medium and 1/5 at high, and about 2.7x lower p50 latency at medium; on v4 medium the price is about two thirds of Exa's and the p50 latency is about the same (9.0 s against 10.3 s). The mechanism is the [reader + coverage harness](#the-one-harness-change-worth-the-most), not a cheaper index.
- **Some current-state facts.** Exa returned Apple FY2025 net sales when FY2026 had been reported (medium), Hugging Face headcount 500–1,200 against a key of ~250 (a low-confidence key), Hugging Face HQ "Paris" (low), and today's date as the Fed decision date (medium).

### Where it ties (most of the benchmark)

Company, finance, longtail (French/German/Spanish/Italian/Dutch registries, asked in-language), people, enrichment and fresh facts are 85–100% for both agents. **Of 64 tasks at medium, 49 are exact ties.** Our "target-win" tasks (EU registries, in-language, primary-filing finance) did **not** produce a Linkup advantage: both agents scored 100% on longtail. I expected a win there and did not find one.

### Where it loses

- **List building, the one category where Exa is ahead and the cause is traced** ([`docs/listbuild_diagnosis.md`](docs/listbuild_diagnosis.md)): original five at medium 0.73 (orig) / 0.67 (v3) vs Exa 0.96. Concentrated in l01 (European AI funding rounds) and l03 (YC W25 dev-tools + CTO).
- **Harness crashes counted as losses.** Two medium rows (tasks 23 and 29) ended with an empty API message and no answer. Scored as missing.
- **One stale-release miss** (Rust 1.100.0 instead of 1.100.1) at medium, twice in a row; the low arm found it.

---

## Every disagreement, labeled

Cause labels follow the assignment: **retrieval** (the key's evidence never reached the agent), **reading** (it was retrieved, the extracted value is wrong), **reasoning** (right evidence in context, wrong choice), **harness** (budget, turn limit, API or loop failure). Each label comes from the trace. Where I only inferred a label I say so. The assignment-level count is 22 task disagreements across the three effort pairs (19 unique tasks).

**Medium: Linkup `orig` vs Exa (8 Linkup wins, 6 losses).** v3 notes in the last column.

| Task | Winner | What happened | Cause | v3 |
|---|---|---|---|---|
| 20 Apple FY net sales | Linkup | Exa returned FY2025 ($416B); key is FY2026 ($478.8B) | **retrieval** (Exa: stale filing) | same |
| 12 Fed funds rate | Linkup | Exa gave today's date as the decision date | **reasoning** (Exa) | same |
| 6 Hugging Face headcount | Linkup | Exa 1,200 vs key ~250 | **retrieval** (Exa: stale), low-confidence key | same |
| 14 Salesforce acquisition | (key error) | Exa answered Cresta (2 Nov), key said Braze | **benchmark key**: both defensible, see [errata](benchmarks/KEY_ERRATA.md) | same |
| 30 Linkup eng. headcount | Linkup | Exa invented a number | **reasoning** (Exa) | same |
| 27 first Perplexity Slack channel | Linkup | Exa invented "ASI" | **reasoning** (Exa) | same |
| n26 NVIDIA FY2030 revenue | Linkup | Exa put a consensus forecast in the field | **reasoning** (Exa) | same |
| l02 "similar to Linear" | Linkup | 1.0 vs 0.8 | **retrieval** (Exa: weaker list) | same |
| 23 Alphabet quarterly capex | Exa | Linkup ended with no answer | **harness** (empty-message bug) | fixed: 0 → 1.0 |
| 29 internal codename (trap) | Exa | Linkup ended with no answer; correct behavior was to decline | **harness** (empty-message bug; counted as *missing*, not as a decline) | v3 hit `max_turns` after 5 searches: **harness** again |
| n01 Rust latest release | Exa | Linkup answered 1.100.0; the 1.100.1 point release (27 Nov) never appears in anything it retrieved | **retrieval** (Linkup), at medium in both runs, not at low | same |
| l01 European AI rounds | Exa | 0.2 vs 1.0 | **retrieval** (aggregator pages) + **reading** (row-mixing) + **harness** (stopped after 1 search); see below | 0.2 |
| l03 YC W25 dev tools | Exa | 0.67 vs 1.0 | **harness** (per-field coverage marked the list "covered") | 0.33 |
| l04 arXiv sparse retrieval | Exa | 0.8 vs 1.0 | **retrieval** (inferred, not traced item by item) | 0.8 |

**New in v3 vs Exa medium:**

| Task | Winner | Cause |
|---|---|---|
| 28 Annecy population | Exa | **retrieval**: Linkup gave 131,272 (2022); the INSEE 2023 figure (132,117) is nowhere in its trace. (orig got it right: sampling noise.) |
| n21 ElevenLabs funding | Exa | **reasoning**: the right evidence (Sequoia, $500M) was in the retrieved text; the agent chose the 30 Sept employee tender offer, which the key warns about. |

**Low: Linkup vs Exa low (4 wins, 2 losses).** Wins: 6 (Exa stale, **retrieval**), n22 (Exa said HQ Paris, **reasoning**), 30 and n27 (Exa invented, **reasoning**). Losses: l01 and l03, **retrieval** (aggregator discovery) plus **harness** (the cost cap fired after 2 searches on l01, l03, l04).

**High: Linkup vs Exa high (0 wins, 2 losses, n=20).** l01 (0.4 vs 0.6) and l02 (0.8 vs 1.0), both **retrieval** (listing pages). Every non-list task was a tie.

**Gemini cross-check** of all 19 unique disagreement tasks: 29 of 33 field labels agree (κ = 0.83), 18 of 19 outcomes unchanged ([`full_run_agreement.txt`](results/judge_validation/full_run_agreement.txt)). One of the four label disagreements was n26 (NVIDIA FY2030): Claude gave Exa `partial`, Gemini `incorrect`.

### The harness bug that cost two rows

Anthropic's API returned the model's `submit_answer` call as an **empty message** when a mid-conversation system or separate text block followed the tool results. It hit medium tasks 23 and 29 in the main run (and task u02 in trap set 2). Fix history: v1 retried empties ([`295dd12`](https://github.com/rushil-singh24/linkup-agent/commit/295dd12)), v2 moved notes into the user turn (still 4 of 64 empty), **v3 puts harness notes inside the last `tool_result`** ([`3a7ee24`](https://github.com/rushil-singh24/linkup-agent/commit/3a7ee24); reproduced on a captured request: separate block → empty 2/2, same text in the tool result → `submit_answer` 2/2). Two scoring consequences, both kept visible: the original rows are **left as scored** (a crash is a harness loss), and the scorer now treats a crashed run on a trap as *missing*, not *declined* (changed one row, 1.0 → 0.0).

---

## Where Linkup's index beats or trails Exa's

I can only judge indexes from what each agent retrieved, and Exa exposes URLs but not page text. Treat this as evidence, not proof.

**Beats:**
- **Freshness on current-state facts:** latest annual filing (Apple FY2026) and current HQ, where Exa returned an older year or entity. Only a handful of tasks, but all in the same direction.
- **Official/primary pages surfacing for registry and filing queries** (SIREN, address, SEC tables): both agents scored 100% on longtail, so the index is at least equal here; I found no win.

**Trails:**
- **Newest point release / latest-version style queries:** the Rust 1.100.1 post was not returned at medium, twice.
- **Entity discovery:** on the l01 funding-round query, 65% (low) to 80% (medium) of Linkup search results were aggregators, listings or paginated feeds, against about 6–10% of Exa's sources, and **0 of Exa's 5 citations** were an aggregator (it cites each company's own press release). Paginated feeds (`?page=3`) also drift, so the cited page no longer contains the item. This is the retrieval gap behind list building.

**Neither:** the Haiku/Sonnet/Opus reader and the `verify` mode did not change which pages were found, only what the model did with them.

---

## The one harness change worth the most

**The Haiku reader plus per-field coverage steering** ([`reader.py`](src/linkup_agent/reader.py), the coverage note in [`agent.py`](src/linkup_agent/agent.py)). Fetched pages are reduced to verbatim, field-tagged passages (`[E#]`) so the main model never reads raw HTML, and after each round the agent is told which output fields still have no evidence. Measured on 64 tasks, medium ([ablation table](#ablation-linkup-medium-64-tasks)): removing either costs **+56% to +68% in dollars** and **−7 to −8 points of citation support** at no accuracy change. It is also the reason Linkup matches Exa on accuracy at a quarter of the price.

It is the change with a controlled ablation behind it. I do **not** claim it improves accuracy. The change with the larger *potential* upside, list mode with per-item verification, is promising but unproven at n=13 (see below).

---

## Recommendation: closing the list-building gap

**What the 13 list tasks show.** Exa leads on the original five (0.96 vs 0.67–0.73) and is level with plain Linkup on the new eight (0.60 vs 0.55–0.72). The traced causes ([`docs/listbuild_diagnosis.md`](docs/listbuild_diagnosis.md)), ranked by share of failed Linkup items:

| Cause | Evidence | Fix owner |
|---|---|---|
| Harness: one search, no per-item verification | Linkup medium used 1 of 6 searches on 4 of 5 list tasks, 0 fetches; Exa medium ran 12 ("Getting 2026 funding details for five AI startups") | harness |
| Retrieval: discovery queries return aggregators and listings | 65–80% of results on l01 | **Linkup product** |
| Reading: row-mixing on listing pages | "Sona $45M Series B 2026" was a Dec-2025 directory entry; Boltz labeled UK (it is US) | harness + product |
| Harness: coverage is per top-level field | one fetched page tagged `companies` marked the whole list "covered" | harness |
| Harness: low-effort cost cap | fired after 2 searches on l01, l03, l04 | harness |

**What I tried in the harness, and what it bought** (medium, mean rubric over all 13): none 0.59 → list mode with in-context per-item searches 0.77 → code-driven `verify_candidates` 0.69, against Exa 0.74. Findings that should shape the recommendation:

1. **Verification fan-out helps** on the original five (0.67 → 0.85) and brings Linkup to Exa's level overall, at about **2x cost** ($0.078 vs $0.039 per list task, still under Exa's $0.10).
2. **Doing it inside the agent's context fails on budget.** Each per-item search added ~12k characters; the Exa-price cap fired after 3–4 turns in 8 of 13 runs, 12 of 13 runs never fetched, and the submit check was satisfied by any non-aggregator snippet ([`0111533`](https://github.com/rushil-singh24/linkup-agent/commit/0111533)).
3. **Moving verification into code did not win.** `verify_candidates` scored 0.69, below the manual version (0.77). With n=13 I cannot rank them; I can say neither was a clear win.
4. **A harness fix recovers part of the gap, not all of it.** The aggregator share of discovery results is a property of retrieval.

**Recommendation to Linkup, in priority order:**

1. **Ship an entity-centric discovery mode.** `outputType: "entities"` (or a `depth` variant) that returns *entities with their primary-source URL* (the company's own announcement, the paper's arXiv page) rather than pages. This attacks the 65–80% aggregator problem at the source and removes the paginated-feed drift.
2. **Add an aggregator control to `/search`.** An `excludeAggregators` flag or a `sourceType: primary` filter (the `is_aggregator` heuristic in [`linkup_tools.py:41`](src/linkup_agent/linkup_tools.py#L41) is a starting point). Cheap, and agents can use it today.
3. **Ship a batch verification call.** Input: candidate list + claims. Output: per-candidate supported / contradicted / not-found with a verbatim quote and URL. This is what `verify_candidates` ([`verifier.py`](src/linkup_agent/verifier.py)) emulates client-side with one search plus a Haiku call per item. Server-side it would be cheaper and would keep per-item evidence out of the agent's context, which is what killed the in-context version.
4. **Document a list-task recipe** (discover → verify → drop) and make per-item budgets the default in the agent examples, not per-task budgets.

I would rank (1) and (2) first because they are retrieval fixes only Linkup can make, and (3) as the product form of the harness result I could only approximate.

---

## Limitations

- **Small samples.** 64 main tasks (CIs of ±6 points around 90%, per the report); 5 + 8 list tasks; 6 + 20 trap tasks; high effort on 20 tasks and 2 traps; enrichment on 2 tasks. Exa's own repeat swings 2–5 points. Anything under about 12 points on the main set is noise: **the accuracy ties are real ties as far as this data can tell, not evidence of equality.** The list-mode comparison (13 tasks, one run each) cannot rank the variants.
- **Claude judges its own agent.** The primary judge is Claude Sonnet 5.5; the Linkup agent uses Claude (Haiku, Sonnet, Opus). Mitigations: blind judging (no agent name), deterministic matching first, key-anchored prompts, and a Gemini cross-check on every disagreement task (κ = 0.83, 18/19 outcomes unchanged). It is **not** a human validation, and the cross-check covered disagreement tasks, not a random sample. The judge was lenient on 7 of 57 deliberately-wrong answers (wrong qualifier, right core value); that favors whoever has more partially-right answers.
- **I wrote about half the tasks, and hoped to win them.** 29 tasks were designed to favor Linkup, and the keys, though researched with a neutral helper, were mine. One key was wrong (task 14) and two were flagged low-confidence (6, n23). Sensitivity run at the time of the correction (not committed as a file): with the correction and the two low-confidence keys dropped, low was 94.8% vs 93.4% and medium 93.8% vs 92.2%. Still a tie.
- **Effort is matched by price cap, not by model.** Linkup low/medium/high use Haiku/Sonnet/Opus; Exa's model and internals are unknown. "Matched effort" here means the same effort label.
- **Cost is not like for like.** Linkup cost is measured (Anthropic tokens + Linkup list prices); Exa's is a fixed price per run, so it is an upper-bound comparison. Exa traces are URL-only: I could judge retrieval for Exa from sources, never from page text.
- **v3 was not paired in time.** It ran about 4 hours after the Exa and orig runs, so fresh-fact answers could drift. v3 and orig differ on four tasks (23, 28, n21, l03), two of them noise.
- **Linkup and Exa citations are scored by re-fetching.** Pages that did not fetch (e.g., some registries) are excluded from support rates, never counted against either agent.

### Cost caps and credits

- **Exa:** $10 free credit per account; I used three accounts (`exa-1`..`exa-3`) with key rotation ([`exa_client.py:125`](src/linkup_agent/exa_client.py#L125)). Billed spend is **$29.80** over 335 runs ([`exa_spend.jsonl`](results/exa_spend.jsonl)): $27.10 for the benchmark plus $2.70 for the null-hint re-run. Summing every row of that file gives $36.77, which is wrong: 90 rows ($6.98) are reservations that a billed row later settles, so they must not be added. Exa Agent is priced per run ($0.025 / $0.10 / $0.50), so high effort could only run on a 20-task subset ($10 per 20 runs). Before I added atomic cross-process reservations ([`6ee9a4f`](https://github.com/rushil-singh24/linkup-agent/commit/6ee9a4f)), parallel runs briefly overshot two accounts' ledger limits ($11.23 and $10.48); Exa did not reject them. About $1.90 remains, all on `exa-3`.
- **Anthropic:** I had about **$25** of credit. [`anthropic_spend.jsonl`](results/anthropic_spend.jsonl) is the **single** ledger of Anthropic API spend and sums to **$22.67**, so about **$2.3** remained. Do not add [`judge_spend.jsonl`](results/judge_spend.jsonl) to it: every Claude judge call is written to both files ([`judge.py`](src/linkup_agent/judge.py)), so the judge ledger is a subset (1,547 Claude calls, $7.33, plus 83 free Gemini calls). The split of the $22.67 is: agent runs **$15.23** (650 runs, including $1.00 for the 40 v4 reruns), Claude judge **$7.33**, closed-book arm **$0.10**. An earlier version of this README added the two ledgers ($24.89 + $7.28, over the limit), and the $24.89 itself included 397 rows ($2.28) written by the test suite's stub clients rather than real calls; those rows are removed from the file and the tests no longer write to it ([`9b4db14`](https://github.com/rushil-singh24/linkup-agent/commit/9b4db14)). That is why: Linkup high ran on 20 tasks and not 64, there is one run per arm (no Linkup repeat), the list sets are small, and the Gemini cross-check was limited to disagreement tasks (free-tier quota).
- **Linkup:** credits were not the constraint (unlimited per the assignment; the budget check starts from a $70 balance).
- **Per-run cap:** each Linkup run is cut off at Exa's price for the same effort. It rarely fired on normal tasks before the depth floors; with them it fired on 3 of 20 medium runs and waived the floor. The trace records it when it does ([`agent.py:126`](src/linkup_agent/agent.py#L126)).

---

## Next steps

If I had more time and budget, in this order:

1. **Larger samples.** Use 200+ main tasks and 40+ list tasks, with at least 3 repetitions per arm for both agents, so a 5-point gap is detectable. The Exa repeat already shows run-to-run noise equals the headline gap. Sample enrichment properly (2 tasks is not a category).
2. **Human validation.** Hand-label a random 100-judgment sample plus every disagreement, and report agreement and κ against the Claude and Gemini judges. Have someone else write at least half the answer keys, since I wrote them knowing which tasks I expected to win.
3. **Change the LLMs.** Run the same harness on a non-Claude model (and a non-Claude judge as the primary), to separate "Linkup's index" from "Claude's reading of it". Also try one model across all three efforts so effort means depth, not model size.
4. **Compare at the same cost, not only the same effort.** Linkup medium costs $0.027 and Exa medium $0.10. Spend Linkup's savings: run Linkup *high* or a self-consistency vote at Exa-medium's budget and see what accuracy buys. Plot accuracy vs dollars for both agents rather than comparing labels.
5. **Close the list gap properly.** Re-run list mode with a server-side batch verify (or a stand-in), per-item coverage ([`docs/listbuild_diagnosis.md`](docs/listbuild_diagnosis.md) fix #2), and an `excludeAggregators`-style filter, then measure aggregator share directly.
6. **Probe the freshness claim.** Build a set of tasks whose answers changed in the last 24–72 hours, with timestamps, and rerun both agents paired in time. The Rust miss and the Apple win both point at index freshness, but each is one task.

---

## Repo layout

| Path | What it is |
|---|---|
| [`src/linkup_agent/agent.py`](src/linkup_agent/agent.py) | the agent loop, effort configs, cost cap, list mode, submit validation |
| [`src/linkup_agent/linkup_tools.py`](src/linkup_agent/linkup_tools.py) · [`reader.py`](src/linkup_agent/reader.py) · [`verifier.py`](src/linkup_agent/verifier.py) | Linkup tools and evidence ids · Haiku reader · per-item claim check |
| [`src/linkup_agent/exa_client.py`](src/linkup_agent/exa_client.py) | Exa Agent client: multi-account keys, spend ledger, event traces |
| [`src/linkup_agent/bench.py`](src/linkup_agent/bench.py) · [`score.py`](src/linkup_agent/score.py) · [`judge.py`](src/linkup_agent/judge.py) | arms and runner · scorer · judges |
| [`src/linkup_agent/score_traps.py`](src/linkup_agent/score_traps.py) | deterministic (no LLM) scorer for the trap and control tasks; agrees with the Claude judge on 103 of 107 stored labels, all four disagreements being forecast-vs-incorrect calls, after one bug fix that raised agreement from 94% to 96% ([`scripts/score_traps_det.py`](scripts/score_traps_det.py)) |
| [`scripts/`](scripts/) | `run_bench.py`, `report.py`, `effort_depth.py`, `score_traps_det.py`, `validate_judge.py`, `judge_agreement.py`, `build_*.py`, `research/` (neutral key-research helper) |
| [`benchmarks/`](benchmarks/) | tasks, frozen keys (sha256), [`KEY_ERRATA.md`](benchmarks/KEY_ERRATA.md), key-verification report |
| [`results/report.md`](results/report.md) | the full results tables |
| [`results/bench/<arm>/`](results/bench/) | `results.jsonl`, `scores_claude.jsonl`, `traces/<task>.json.gz` (raw tool calls, tokens, cost, time) per arm |
| [`results/judge_validation/`](results/judge_validation/) | judge validation and cross-check agreement |
| [`docs/`](docs/) | [`bench_design.md`](docs/bench_design.md) (design), [`listbuild_diagnosis.md`](docs/listbuild_diagnosis.md) (list-task diagnosis) |
| [`transcripts/`](transcripts/) | the full, unedited Claude Code session, dead ends included |
| [`tests/`](tests/) | 90 offline tests (budget, cache, scoring, list mode, safety) |

To read one trace: `python -c "import gzip,json;print(json.dumps(json.load(gzip.open('results/bench/linkup-medium-v3/traces/n01.json.gz')),indent=1)[:4000])"`.
