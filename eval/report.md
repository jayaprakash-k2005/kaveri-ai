# Midstone 8 Evaluation Report

## Method

The runner executes the case prompts against the project SQL, RAG and agent components. SQL gold queries are run read-only against `kaveri.db` before scoring. RAG correctness checks refusal behavior, expected policy source and required answer terms; groundedness requires cited support. Agent groundedness requires all reported sources to be URLs returned by tools. Latency uses nearest-rank p95. Results are checkpointed after each case.

## Results

Langfuse: missing LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, or LANGFUSE_HOST

| Part | Cases | Completed | Correct | Grounded |
|---|---:|---:|---:|---:|
| sql | 15 | 0 | 0.0% | n/a |
| rag | 15 | 0 | 0.0% | n/a |
| agent | 15 | 0 | 0.0% | n/a |

Average latency (all attempts): 79.69 ms
Nearest-rank p95 latency (all attempts): 122.89 ms
Total cost: $0.00000000 USD
Token totals: 0 input, 0 output

## Failures grouped by cause

- missing LLM_BASE_URL, LLM_API_KEY, or LLM_MODEL configuration: sql-01, sql-02, sql-03, sql-04, sql-05, sql-06, sql-07, sql-08, sql-09, sql-10, sql-11, sql-12, sql-13, sql-14, sql-15, rag-01, rag-02, rag-03, rag-04, rag-05, rag-06, rag-07, rag-08, rag-09, rag-10, rag-11, rag-12, rag-13, rag-14, rag-15, agent-01, agent-02, agent-03, agent-04, agent-05, agent-06, agent-07, agent-08, agent-09, agent-10, agent-11, agent-12, agent-13, agent-14, agent-15

## Langfuse evidence

Langfuse project: not configured
Trace screenshot: none supplied.

## Conclusions and priorities

Configure the local free LLM provider to execute cases. Configure Langfuse credentials to export traces. Replace token pricing environment values only when using a metered provider.
