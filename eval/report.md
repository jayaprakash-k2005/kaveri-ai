# Midstone 8 Evaluation Report

## Method

The test set has 45 cases: 15 SQL, 15 RAG, and 15 Agent. SQL gold checks execute the `gold_sql` field against an existing SQLite file opened read-only and compare rows with `expected`; no database is created by gold verification. SQL correctness compares generated-query rows with gold rows using a 0.01 numeric tolerance. RAG correctness checks refusal expectations, expected source overlap, and required answer terms; RAG groundedness requires a correct answer with citations or an expected refusal. Agent correctness checks required tools and minimum source count; Agent groundedness checks citations against URLs returned by tools. Latency is wall-clock time per attempt; p95 uses nearest rank. Token counts come from provider usage metadata, with zero where unavailable. Archived records are kept distinct from cases newly executed by this runner.

Gold SQL audit for this validation: **15/15 queries passed**, with 0 mismatches, against the existing `../Midstone 2/kaveri.db` opened using SQLite read-only mode and `PRAGMA query_only=ON`. The database was not changed.

## Results

This table is calculated from the corresponding records in `results.json`. Archived metrics remain historical; new-run columns count only records marked `newly_executed`.

| Part | Cases | Archived completed/correct | New completed/correct | Grounded true/known | Mean latency (ms) | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| sql | 15 | 15/8 | 0/0 | n/a | 11347.376 | 19839 | 944 |
| rag | 15 | 15/9 | 0/0 | 9/15 | 9685.839 | 13966 | 784 |
| agent | 15 | 0/0 | 0/0 | 0/15 | 22213.688 | 6685 | 2785 |

Records: 45 archived, 0 newly executed; 45 total.
Mean latency across all records: 14415.634 ms
Nearest-rank p95 latency across all records: 29261.113 ms
Token totals: 40490 input, 4513 output.
Recorded cost total: $0.00000000 USD.

## Failures

- **sql:** Generated SQL result differed from the gold query rows (sql-03, sql-04, sql-06, sql-07, sql-10, sql-13, sql-14).
- **rag:** Refusal, citation, or required answer terms did not match (rag-02, rag-03, rag-04, rag-05, rag-06, rag-07).
- **agent:** No source results returned; unavailable: SERPAPI_API_KEY is not set; wikipedia: Wikipedia request failed (URLError) (agent-01, agent-02, agent-03, agent-04, agent-05, agent-06, agent-07, agent-08, agent-09, agent-10, agent-11, agent-12, agent-13, agent-14, agent-15).

Archived SQL model answers were correct in 8/15 cases; the other seven are generation/result mismatches. Gold SQL verification is a separate check and does not change those historical correctness flags.
Archived RAG answers were correct and grounded in 9/15 cases; six recorded failures (`rag-02` to `rag-07`) refused supported policy questions or missed required evidence/terms. Fix policy retrieval and grounded answer generation first because these failures affect required employee-policy tasks.
All 15 archived Agent cases errored because SerpAPI credentials were missing and Wikipedia requests failed with `URLError`; no Agent case is recorded as successful. Restore tool configuration and network access before another Agent evaluation.
Fix RAG policy answering first because six archived cases refused supported employee-policy questions; next improve SQL generation accuracy without changing passing gold values; then restore SerpAPI/Wikipedia availability before rerunning Agent research.
Archived prompts differ from the current capstone wording for `rag-01`, `rag-06`, `rag-14`, and `agent-01`. Their historical inputs and outputs remain preserved; those records are not new executions.
Current run distinction: 0 of 45 records are marked newly executed. No archived correctness value is recalculated here.

## Langfuse

Runner connection status for this invocation: not checked during offline validation; no Langfuse request was made.
Archived records marked exported: 30/45; archived records without an export marker: 15.
Newly executed records marked exported: 0/0.
Trace IDs are stored per result; unique IDs: 45/45.
Connectivity is determined only when the runner is invoked; this report does not infer current connectivity from archived export flags.
