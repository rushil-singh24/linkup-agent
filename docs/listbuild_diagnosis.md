# Why Linkup trails Exa on list-building (l01-l05): diagnosis from traces

Scores (rubric, mean over l01-l05, final scorer): Linkup low 0.56 vs Exa low 0.80 (rep2 0.88);
Linkup medium 0.73 vs Exa medium 0.96 (rep2 0.87); high (2 tasks) 0.6 vs 0.8. The gap is concentrated in
l01 (European AI funding rounds in 2026) and l03 (YC W25 dev tools + CTO), and survives three scorer
variants (page-start excerpt, item-located excerpt, item-located + page header; see table in commit log).

| Cause | Evidence from traces | Share of failed Linkup items |
|---|---|---|
| **Harness / policy: stops after 1 search, no per-item verification** | Linkup medium used 1 of 6 searches on l01/l02/l04/l05, 0 fetches; submitted on turn 2 although the coverage note still said `companies` was missing. Exa medium ran 12 searches ("Getting 2026 funding details for five AI startups" = per-item fan-out); Exa high 60. Where Linkup did per-item searches (l03 medium: "Mastra YC W25 co-founder CTO ...") it matched Exa. | most |
| **Retrieval: discovery queries return aggregator/listing pages** | Share of Linkup search results that are aggregators/listings/paginated feeds on l01: 65% (low), 80% (medium). Exa: ~6-10% of sources, 0 of its 5 citations (Exa cites each company's own press release). Paginated feeds (`midu.si/all?page=3`) also drift, so the cited page no longer contains the item (Boltz). | l01 |
| **Reading: row-mixing on listing pages** | Sona "$45M Series B 2026" is a Dec-2025 directory entry; Boltz labeled UK (it is US). Values pulled from multi-row snippets without opening the row's source. | l01 (2 items) |
| **Harness: coverage note is per top-level field** | A list is one field: one fetched page tagged `companies` (E1-E5) marks the whole list covered, so steering stops though items lack per-item evidence (l03 medium). | l03 |
| **Harness: low-effort cost cap** | Soft cap fired at low on l01/l03/l04 after 2 searches. | low only |
| Scorer artifact (fixed, applied to both agents) | Rubric judge originally saw only the first 1,500 chars of each cited page: listing pages put the entry far down. Final scorer shows the page header + passages around every item field. Nevis/NEURA (l01) are real 2026 rounds and are on the cited listing pages. | partial |

## Highest-impact fixes (ranked)
1. **List mode in the harness (fan-out + verify):** detect array-of-object schemas; step 1 discover
   candidates (2-3 searches incl. `depth=deep`), step 2 one targeted search/fetch **per item** to verify each
   criterion on a primary source, step 3 drop items that fail. Budget per item, not per task. Expected to
   close most of the l01/l03 gap (Linkup already matches Exa when it searches per item).
2. **Per-item coverage:** track evidence per list element and per criterion (`companies[i].round`), so the
   steering note says "items 2, 4 lack a source for round/amount" instead of "covered".
3. **Prefer primary sources over aggregators for list items:** penalize listing/paginated URLs as citations
   (or require a follow-up fetch of the company's own announcement); never cite `?page=N` feeds.
4. **Linkup product:** an entity-centric search mode (return company/paper entities with their primary
   announcement URL) or a `excludeDomains`/"no aggregators" flag would fix the retrieval side at the source.
