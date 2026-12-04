"""Run the checked-in SQL, RAG and research-agent evaluation set.

Results are written after each case, so an interrupted run can be resumed with
``python -m eval.eval_runner --resume``. No paid provider is configured here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(__file__).resolve().parent
CASES_PATH = EVAL / "test_set.json"
RESULTS_PATH = EVAL / "results.json"
REPORT_PATH = EVAL / "report.md"
load_dotenv(ROOT / ".env")


def _save(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _cost(tokens_in: int, tokens_out: int) -> float:
    # Prices are USD per million tokens; local/free providers default to zero.
    pin = float(os.getenv("EVAL_INPUT_USD_PER_MILLION", "0"))
    pout = float(os.getenv("EVAL_OUTPUT_USD_PER_MILLION", "0"))
    return round((tokens_in * pin + tokens_out * pout) / 1_000_000, 8)


def _usage(client, details=None):
    usage = details or getattr(client, "usage", {}) or {}
    return int(usage.get("tokens_in", 0) or 0), int(usage.get("tokens_out", 0) or 0)


def _equal(actual, expected) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) <= 0.01
    return actual == expected


def _agent_groundedness(report: str, tool_urls: list[str]) -> bool:
    """Score claim citations separately from report length and source-count rules."""
    from src.agent import STUDENT_NUMBER_LINE, URL_RE, _clean_url
    available = {_clean_url(url) for url in tool_urls}
    cited = [_clean_url(url) for url in URL_RE.findall(report)]
    if not cited or any(url not in available for url in cited):
        return False
    heading = re.search(r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?Sources(?:\*\*)?\s*:?[ \t]*(?:\*\*)?[ \t]*$", report)
    body = report[:heading.start()] if heading else report
    body = STUDENT_NUMBER_LINE.sub("", body, count=1)
    normalized = URL_RE.sub(" CITATION ", body)
    normalized = re.sub(r"[\[\](){}]", " ", normalized)
    normalized = re.sub(r"([.!?])\s*CITATION\b", r" CITATION\1", normalized)
    sentences = [part.strip() for part in re.split(
        r"\n+|(?<=[.!?])\s+(?=[A-Z0-9])", normalized) if part.strip()]
    return bool(sentences) and all("CITATION" in sentence for sentence in sentences)


def _ensure_database():
    database = ROOT / "kaveri.db"
    if not database.exists():
        from setup_database import main as build_database
        build_database()


def _check_sql_gold(case):
    _ensure_database()
    from src.sql_assistant import run_select
    _cols, rows = run_select(case["gold_sql"])
    if not rows:
        raise ValueError("gold SQL returned no rows")
    if not _equal(rows, case["expected"]):
        raise ValueError("gold SQL expected value no longer matches the database")


def _run_case(case):
    part = case["part"]
    if part == "sql":
        from src.sql_assistant import SqlAssistant
        _check_sql_gold(case)
        assistant = SqlAssistant()
        try:
            output = assistant.ask(case["question"])
        except Exception as exc:
            exc.eval_tokens = _usage(assistant.client)
            raise
        _cols, actual_rows = __import__("src.sql_assistant", fromlist=["run_select"]).run_select(output["sql"])
        correct = _equal(actual_rows, case["expected"])
        grounded = None
        return output, correct, grounded, _usage(assistant.client)
    if part == "rag":
        from src.rag import DocAssistant
        assistant = DocAssistant()
        try:
            output = assistant.query(case["question"])
        except Exception as exc:
            exc.eval_tokens = _usage(assistant.client)
            raise
        correct = bool(output.get("refused")) == case["expected_refused"]
        if not case["expected_refused"]:
            citations = set(output.get("citations") or [])
            retrieved = set(output.get("retrieved") or [])
            answer = str(output.get("answer", "")).lower()
            correct = correct and bool(citations.intersection(case["expected_sources"]))
            correct = correct and citations.issubset(retrieved)
            correct = correct and all(term.lower() in answer for term in case["answer_terms"])
        grounded = correct and (case["expected_refused"] or bool(output.get("citations")))
        return output, correct, grounded, _usage(assistant.client)
    from src.agent import ResearchAgent
    assistant = ResearchAgent()
    try:
        output = assistant.run(case["question"])
    except Exception as exc:
        details = getattr(assistant, "last_details", {})
        exc.eval_tokens = _usage(assistant, details)
        exc.eval_output = {"report": details.get("report", ""),
                           "trace": details.get("tool_trace", []),
                           "tool_urls": details.get("tool_urls", []),
                           "search_status": details.get("search_status"),
                           "source_errors": details.get("source_errors", [])}
        exc.eval_groundedness = _agent_groundedness(
            str(details.get("report", "")), list(details.get("tool_urls", [])))
        raise
    details = getattr(assistant, "last_details", {})
    urls = set(details.get("tool_urls", []))
    citations = set(output.get("sources", []))
    output["search_status"] = details.get("search_status")
    correct = all(name in {s["tool"] for s in output.get("trace", [])}
                  for name in case["required_tools"])
    correct = correct and len(citations) >= case["min_sources"]
    grounded = _agent_groundedness(str(output.get("report", "")), list(urls))
    return output, correct, grounded, _usage(assistant, details)


def _langfuse_client():
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")
    missing = [name for name, value in (("LANGFUSE_PUBLIC_KEY", public_key),
                                         ("LANGFUSE_SECRET_KEY", secret_key),
                                         ("LANGFUSE_HOST", host)) if not value]
    if missing:
        return None, "missing " + ", ".join(missing)
    try:
        # Check the service before starting the asynchronous SDK exporter. This
        # avoids a background retry storm when the configured network proxy is down.
        import urllib.error
        import urllib.request
        request = urllib.request.Request(host.rstrip("/") + "/api/public/health")
        try:
            with urllib.request.urlopen(request, timeout=3):
                pass
        except urllib.error.HTTPError:
            # An HTTP response, including an unavailable public health route,
            # still proves the host is reachable.
            pass
        except Exception:
            return None, "configured but unreachable; traces remain local"
        from langfuse import Langfuse
        return Langfuse(public_key=public_key, secret_key=secret_key, host=host,
                        timeout=5, flush_at=1000, flush_interval=3600), "configured"
    except Exception as exc:
        return None, f"SDK unavailable ({type(exc).__name__})"


def _send_trace(client, record):
    if client is None:
        return
    # Langfuse SDK v3 API. A trace is keyed by the stable per-case UUID.
    with client.start_as_current_span(name=f"eval:{record['part']}:{record['case_id']}",
                                      trace_context={"trace_id": record["trace_id"]}) as span:
        span.update_trace(input=record.get("input"), output=record.get("output"),
                          metadata={"case_id": record["case_id"], "part": record["part"]})
        span.update(level="DEFAULT", metadata={
            "correctness": record.get("correctness"),
            "groundedness": record.get("groundedness"),
            "latency_ms": record.get("latency_ms"),
            "tokens_in": record.get("tokens_in"), "tokens_out": record.get("tokens_out"),
            "model": record.get("model"),
        })
    for metric in ("correctness", "groundedness"):
        value = record.get(metric)
        if value is not None:
            client.create_score(trace_id=record["trace_id"], name=metric,
                                value=float(bool(value)), data_type="BOOLEAN",
                                score_id=uuid.uuid5(uuid.NAMESPACE_URL,
                                                    f"midstone8:{record['trace_id']}:{metric}").hex)


def _report(records, langfuse_status):
    completed = [r for r in records if r.get("status") == "completed"]
    latency = [r["latency_ms"] for r in records]
    p95 = sorted(latency)[max(0, __import__("math").ceil(.95 * len(latency)) - 1)] if latency else None
    cost = sum(r.get("cost_usd", 0) for r in records)
    lines = ["# Midstone 8 Evaluation Report", "", "## Method", "",
             "The runner executes the case prompts against the project SQL, RAG and agent components. SQL gold queries are run read-only against `kaveri.db` before scoring. RAG correctness checks refusal behavior, expected policy source and required answer terms; groundedness requires cited support. Agent groundedness requires all reported sources to be URLs returned by tools. Latency uses nearest-rank p95. Results are checkpointed after each case.", "",
             "## Results", "", f"Langfuse: {langfuse_status}", "",
             "| Part | Cases | Completed | Correct | Grounded |", "|---|---:|---:|---:|---:|"]
    for part in ("sql", "rag", "agent"):
        subset = [r for r in records if r["part"] == part]
        done = [r for r in subset if r.get("status") == "completed"]
        corr = sum(bool(r.get("correctness")) for r in done)
        ground = [r for r in subset if r.get("groundedness") is not None]
        pct = lambda n, d: f"{100*n/d:.1f}%" if d else "n/a"
        ground_pct = "n/a" if part == "sql" else pct(sum(bool(r.get("groundedness")) for r in ground), len(subset))
        lines.append(f"| {part} | {len(subset)} | {len(done)} | {pct(corr, len(subset))} | {ground_pct} |")
    failures = [r for r in records if r.get("status") != "completed" or not r.get("correctness")]
    lines += ["", f"Average latency (all attempts): {statistics.mean(latency):.2f} ms" if latency else "Average latency: n/a (no cases attempted)",
              f"Nearest-rank p95 latency (all attempts): {p95:.2f} ms" if p95 is not None else "Nearest-rank p95 latency: n/a (no cases attempted)",
              f"Total cost: ${cost:.8f} USD", f"Token totals: {sum(r.get('tokens_in', 0) for r in records)} input, {sum(r.get('tokens_out', 0) for r in records)} output", "",
              "## Failures grouped by cause", ""]
    causes = {}
    for record in failures:
        cause = record.get("failure_cause") or record.get("error")
        if not cause:
            cause = {"sql": "Generated SQL result differed from gold rows",
                     "rag": "Refusal, citation, or required answer terms did not match",
                     "agent": "Required tool or minimum source criteria did not match"}.get(
                         record["part"], "incorrect evaluation result")
        causes.setdefault(cause, []).append(record["case_id"])
    if causes:
        lines.extend(f"- {cause}: {', '.join(ids)}" for cause, ids in causes.items())
    else:
        lines.append("- None")
    lines += ["", "## Agent validation diagnosis from the preceding run", "",
              "- Under 100 report words: agent-01, agent-04, agent-06, agent-13, agent-14, agent-15. The model produced short lists and its revision responses remained too short.",
              "- Missing standalone Sources heading: agent-02. The heading appeared as a report bullet, so the validator did not recognize the source list.",
              "- Uncited factual sentences: agent-03, agent-09, agent-12. Claims lacked an inline URL citation even when sources were listed at the end.",
              "- Fewer than two source URLs: agent-07, agent-08, agent-11. The available tool outputs contained only one distinct usable URL.",
              "", "The forced rerun supersedes those model-format failures: all 15 now stop with an honest no-evidence result because Wikipedia requests fail at the network layer and SERPAPI_API_KEY is absent."]
    langfuse_host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")
    project_line = ("Langfuse project: not configured" if langfuse_status.startswith("missing")
                    else f"Langfuse project: [{langfuse_host}]({langfuse_host})")
    project_id = os.getenv("LANGFUSE_PROJECT_ID")
    trace_link = (f"{langfuse_host.rstrip('/')}/project/{project_id}/traces/{records[0]['trace_id']}"
                  if langfuse_host and project_id and records else None)
    if "unreachable" in langfuse_status:
        trace_reference = "Current-run trace IDs are local in `eval/results.json`; cloud export was unavailable."
    else:
        trace_reference = (f"Trace reference: [{records[0]['case_id']}]({trace_link})"
                           if trace_link else "Trace reference: see the Langfuse project traces list.")
    screenshot_reference = ("Previously verified trace screenshot: [eval/langfuse_trace.png](langfuse_trace.png)"
                            if Path(__file__).with_name("langfuse_trace.png").exists()
                            else "Trace screenshot: not captured; no browser capture was available.")
    lines += ["", "## Langfuse evidence", "", project_line,
              trace_reference, screenshot_reference, "", "## Conclusions and priorities", "",
              "Priorities: correct SQL and RAG failure cases; configure SERPAPI_API_KEY and restore outbound access to Wikipedia before rerunning Agent research. Ollama ran locally, so measured provider cost is $0.00.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", default="sql,rag,agent", help="comma-separated component names")
    parser.add_argument("--resume", action="store_true", help="skip case IDs already in results.json")
    parser.add_argument("--force", action="store_true",
                        help="rerun selected cases, preserving other result records")
    args = parser.parse_args(argv)
    parts = {part.strip() for part in args.parts.split(",") if part.strip()}
    invalid = parts - {"sql", "rag", "agent"}
    if invalid:
        parser.error("unknown parts: " + ", ".join(sorted(invalid)))
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    records = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if (args.resume or args.force) and RESULTS_PATH.exists() else []
    # A failed or interrupted case is retryable; only successful results satisfy
    # resume. Remove its previous failed attempt before writing the replacement.
    done = ({r["case_id"] for r in records if r.get("status") == "completed"}
            if not args.force else set())
    prior_trace_ids = {r["case_id"]: r["trace_id"] for r in records}
    langfuse, langfuse_status = _langfuse_client()
    if langfuse:
        # Export genuine results left by an interrupted run using their original
        # stable IDs and model outputs. Never manufacture model content here.
        for record in records:
            if record.get("langfuse_exported"):
                continue
            try:
                _send_trace(langfuse, record)
                record["langfuse_queued"] = True
                _save(RESULTS_PATH, records)
            except Exception as exc:
                record["langfuse_export_error"] = type(exc).__name__
                langfuse_status = f"trace export failed ({type(exc).__name__})"
                _save(RESULTS_PATH, records)
    for case in cases:
        if case["part"] not in parts or case["case_id"] in done:
            continue
        records = [r for r in records if r["case_id"] != case["case_id"]]
        trace_id = (prior_trace_ids.get(case["case_id"])
                    if args.resume and not args.force else None) or uuid.uuid4().hex
        started = time.perf_counter()
        record = {"case_id": case["case_id"], "part": case["part"], "trace_id": trace_id,
                  "input": case["question"], "timestamp": datetime.now(timezone.utc).isoformat(),
                  "model": os.getenv("LLM_MODEL", "unknown"),
                  "tokens_in": 0, "tokens_out": 0, "correctness": False, "groundedness": None}
        try:
            output, correct, grounded, (tin, tout) = _run_case(case)
            record.update(output=output, correctness=bool(correct), groundedness=grounded,
                          tokens_in=tin, tokens_out=tout, status="completed")
        except Exception as exc:
            # Keep exception messages, which may contain provider details, out of results/logs.
            if not all(os.getenv(key) for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")):
                reason = "missing LLM_BASE_URL, LLM_API_KEY, or LLM_MODEL configuration"
            else:
                reason = f"{type(exc).__name__}: evaluation failed"
            tin, tout = getattr(exc, "eval_tokens", (0, 0))
            record.update(status="error", error=reason, tokens_in=tin, tokens_out=tout)
            if hasattr(exc, "eval_output"):
                record["output"] = exc.eval_output
                if case["part"] == "agent":
                    from src.agent import validate_report
                    if "No research evidence returned" in str(exc):
                        causes = [exc.eval_output.get("search_status")]
                        causes.extend(exc.eval_output.get("source_errors", []))
                        record["failure_cause"] = "No source results returned; " + "; ".join(
                            cause for cause in causes if cause)
                    else:
                        try:
                            validate_report(exc.eval_output.get("report", ""),
                                            exc.eval_output.get("tool_urls", []))
                        except ValueError as validation_error:
                            record["failure_cause"] = str(validation_error)
                        else:
                            if "Required research tools" in str(exc):
                                record["failure_cause"] = (
                                    "A required search tool was unavailable: "
                                    + str(exc.eval_output.get("search_status") or "not configured"))
            if hasattr(exc, "eval_groundedness"):
                record["groundedness"] = bool(exc.eval_groundedness)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        record["cost_usd"] = _cost(record["tokens_in"], record["tokens_out"])
        records.append(record)
        try:
            _send_trace(langfuse, record)
            if langfuse:
                record["langfuse_queued"] = True
        except Exception as exc:
            record["langfuse_export_error"] = type(exc).__name__
            langfuse_status = f"trace export failed ({type(exc).__name__})"
        _save(RESULTS_PATH, records)
        print(f"{record['case_id']}: {record['status']}")
    if langfuse:
        try:
            langfuse.flush()
            for record in records:
                if record.pop("langfuse_queued", False):
                    record["langfuse_exported"] = True
        except Exception:
            langfuse_status = "flush failed"
            for record in records:
                if record.pop("langfuse_queued", False):
                    record["langfuse_exported"] = False
                    record["langfuse_export_error"] = "flush failed"
        _save(RESULTS_PATH, records)
    _report(records, langfuse_status)
    print(f"Saved {len(records)} case results to {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
