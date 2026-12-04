# Midstone 8 Evaluation Report

## Method

The runner executes the case prompts against the project SQL, RAG and agent components. SQL gold queries are run read-only against `kaveri.db` before scoring. RAG correctness checks refusal behavior, expected policy source and required answer terms; groundedness requires cited support. Agent groundedness requires all reported sources to be URLs returned by tools. Latency uses nearest-rank p95. Results are checkpointed after each case.

## Results

Langfuse: configured but unreachable; traces remain local

| Part | Cases | Completed | Correct | Grounded |
|---|---:|---:|---:|---:|
| sql | 15 | 15 | 53.3% | n/a |
| rag | 15 | 15 | 60.0% | 60.0% |
| agent | 15 | 0 | 0.0% | 0.0% |

Average latency (all attempts): 14415.63 ms
Nearest-rank p95 latency (all attempts): 29261.11 ms
Total cost: $0.00000000 USD
Token totals: 40490 input, 4513 output

## Failures grouped by cause

- Generated SQL result differed from the gold query rows: sql-03, sql-04, sql-06, sql-07, sql-10, sql-13, sql-14
- Refusal, citation, or required answer terms did not match: rag-02, rag-03, rag-04, rag-05, rag-06, rag-07
- No source results returned; unavailable: SERPAPI_API_KEY is not set; wikipedia: Wikipedia request failed (URLError): agent-01, agent-02, agent-03, agent-04, agent-05, agent-06, agent-07, agent-08, agent-09, agent-10, agent-11, agent-12, agent-13, agent-14, agent-15

## Agent validation diagnosis from the preceding run

- Under 100 report words: agent-01, agent-04, agent-06, agent-13, agent-14, agent-15. The model produced short lists and its revision responses remained too short.
- Missing standalone Sources heading: agent-02. The heading appeared as a report bullet, so the validator did not recognize the source list.
- Uncited factual sentences: agent-03, agent-09, agent-12. Claims lacked an inline URL citation even when sources were listed at the end.
- Fewer than two source URLs: agent-07, agent-08, agent-11. The available tool outputs contained only one distinct usable URL.

The forced rerun supersedes those model-format failures: all 15 now stop with an honest no-evidence result because Wikipedia requests fail at the network layer and SERPAPI_API_KEY is absent.

## Langfuse evidence

Langfuse project: [https://cloud.langfuse.com](https://cloud.langfuse.com)
Current-run trace IDs are local in `eval/results.json`; cloud export was unavailable.
Previously verified trace screenshot: [eval/langfuse_trace.png](langfuse_trace.png)

## Connectivity diagnostics (2026-12-04)

System DNS resolved `en.wikipedia.org`, `cloud.langfuse.com`, and `serpapi.com`. The configured HTTP, HTTPS, and ALL proxy points to `127.0.0.1:9`; HTTPS requests to all three services failed with `ConnectionRefusedError` before a TLS handshake. This is a proxy connectivity failure, not a DNS resolution or SSL certificate failure. Langfuse SDK 3.15.0 is installed, but the SDK exporter cannot reach its configured host through that proxy. `SERPAPI_API_KEY` is missing, so SerpAPI authentication could not be tested. No proxy bypass was attempted.

## Conclusions and priorities

Priorities: correct SQL and RAG failure cases; configure SERPAPI_API_KEY and restore outbound access to Wikipedia before rerunning Agent research. Ollama ran locally, so measured provider cost is $0.00.
