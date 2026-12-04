# Midstone 8 Evaluation Report

## Method

The runner executes the case prompts against the project SQL, RAG and agent components. SQL gold queries are run read-only against `kaveri.db` before scoring. RAG correctness checks refusal behavior, expected policy source and required answer terms; groundedness requires cited support. Agent groundedness requires all reported sources to be URLs returned by tools. Latency uses nearest-rank p95. Results are checkpointed after each case.

## Results

Langfuse: configured

| Part | Cases | Completed | Correct | Grounded |
|---|---:|---:|---:|---:|
| sql | 15 | 15 | 53.3% | n/a |
| rag | 15 | 15 | 60.0% | 60.0% |
| agent | 15 | 2 | 13.3% | 60.0% |

Average latency (all attempts): 40652.57 ms
Nearest-rank p95 latency (all attempts): 114105.95 ms
Total cost: $0.00000000 USD
Token totals: 74239 input, 13978 output

## Failures grouped by cause

- Generated SQL result differed from the gold query rows: sql-03, sql-04, sql-06, sql-07, sql-10, sql-13, sql-14
- Refusal, citation, or required answer terms did not match: rag-02, rag-03, rag-04, rag-05, rag-06, rag-07
- Research report is shorter than the required 100 words: agent-01, agent-04, agent-06, agent-13, agent-14, agent-15
- Research report must end with a "Sources" section: agent-02
- Every factual sentence must include a source URL: agent-03, agent-09, agent-12
- Research report must list at least two source URLs: agent-07, agent-08, agent-11

## Langfuse evidence

Langfuse project: [https://cloud.langfuse.com](https://cloud.langfuse.com)
Trace reference: [sql-01](https://cloud.langfuse.com/project/cmx8r3e7901bgad0jfhov28yp/traces/e2a49cb8fe584f9c8c9e7a5abbe519e9)
Trace screenshot: [eval/langfuse_trace.png](langfuse_trace.png)

## Conclusions and priorities

Priorities: improve SQL query selection and RAG answer/citation accuracy; tighten Agent report length, source count, and citation formatting; configure SERPAPI_API_KEY for the Agent’s Google-search tool. Ollama ran locally, so measured provider cost is $0.00.
