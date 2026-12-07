"""Run the checked-in SQL, RAG and research-agent evaluation set.

Results are written after each case, so an interrupted run can be resumed with
``python -m eval.eval_runner --resume``. No paid provider is configured here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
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


def _load_results(path: Path = RESULTS_PATH):
    """Read the wrapped results schema while accepting legacy bare arrays."""
    if not path.exists():
        return [], {"provenance": "Evaluation records written by eval.eval_runner."}
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return value, {"provenance": "Legacy bare-array results loaded by eval.eval_runner."}
    if not isinstance(value, dict) or not isinstance(value.get("cases"), list):
        raise ValueError("results.json must be an object with a top-level cases array")
    metadata = {key: item for key, item in value.items() if key != "cases"}
    records = value["cases"]
    ids = [record.get("case_id") for record in records]
    traces = [record.get("trace_id") for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("results.json contains duplicate case_id values")
    if len(traces) != len(set(traces)):
        raise ValueError("results.json contains duplicate trace_id values")
    return records, metadata


def _save_results(records, metadata, path: Path = RESULTS_PATH) -> None:
    if len({record.get("case_id") for record in records}) != len(records):
        raise ValueError("Refusing to write duplicate result records")
    if len({record.get("trace_id") for record in records}) != len(records):
        raise ValueError("Refusing to write duplicate result trace IDs")
    metadata = {key: value for key, value in metadata.items() if key != "cases"}
    if any(record.get("evaluation_origin") == "newly_executed" for record in records):
        metadata["provenance"] = (
            "Preserved archived records and records newly executed by eval.eval_runner; "
            "see each case's evaluation_origin field.")
    _save(path, {"cases": records, **metadata})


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


def resolve_database_path() -> Path:
    """Find an existing SQLite database without creating or changing one."""
    from sqlalchemy.engine import make_url
    configured = make_url(os.getenv("DATABASE_URL", "sqlite:///kaveri.db"))
    if configured.get_backend_name() != "sqlite" or not configured.database or configured.database == ":memory:":
        raise ValueError("Gold SQL verification requires an existing file-backed SQLite database")
    configured_path = Path(configured.database)
    candidates = [configured_path if configured_path.is_absolute() else ROOT / configured_path,
                  ROOT / "kaveri.db", ROOT.parent / "Midstone 2" / "kaveri.db"]
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError("No existing project SQLite database was found; gold verification will not create one")


def _check_sql_gold(case):
    database = resolve_database_path()
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = [list(row) for row in connection.execute(case["gold_sql"]).fetchall()]
    finally:
        connection.close()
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
    latency = [float(r.get("latency_ms", 0) or 0) for r in records]
    p95 = sorted(latency)[max(0, __import__("math").ceil(.95 * len(latency)) - 1)] if latency else None
    archived = [r for r in records if r.get("evaluation_origin", "archived") == "archived"]
    newly_run = [r for r in records if r.get("evaluation_origin") == "newly_executed"]
    lines = ["# Midstone 8 Evaluation Report", "", "## Method", "",
             "The test set has 45 cases: 15 SQL, 15 RAG, and 15 Agent. SQL gold checks execute the `gold_sql` field against an existing SQLite file opened read-only and compare rows with `expected`; no database is created by gold verification. SQL correctness compares generated-query rows with gold rows using a 0.01 numeric tolerance. RAG correctness checks refusal expectations, expected source overlap, and required answer terms; RAG groundedness requires a correct answer with citations or an expected refusal. Agent correctness checks required tools and minimum source count; Agent groundedness checks citations against URLs returned by tools. Latency is wall-clock time per attempt; p95 uses nearest rank. Token counts come from provider usage metadata, with zero where unavailable. Archived records are kept distinct from cases newly executed by this runner.", "",
             "## Results", "",
             "This table is calculated from the corresponding records in `results.json`. Archived metrics remain historical; new-run columns count only records marked `newly_executed`.", "",
             "| Part | Cases | Archived completed/correct | New completed/correct | Grounded true/known | Mean latency (ms) | Input tokens | Output tokens |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for part in ("sql", "rag", "agent"):
        subset = [r for r in records if r["part"] == part]
        old = [r for r in subset if r.get("evaluation_origin", "archived") == "archived"]
        new = [r for r in subset if r.get("evaluation_origin") == "newly_executed"]
        def completed_correct(group):
            completed = [r for r in group if r.get("status") == "completed"]
            correct = sum(bool(r.get("correctness", r.get("correct"))) for r in completed)
            return f"{len(completed)}/{correct}"
        known_ground = [r for r in subset if r.get("groundedness") is not None]
        ground = ("n/a" if part == "sql" else
                  f"{sum(bool(r.get('groundedness')) for r in known_ground)}/{len(known_ground)}")
        mean_latency = statistics.mean(float(r.get("latency_ms", 0) or 0) for r in subset) if subset else 0
        lines.append(
            f"| {part} | {len(subset)} | {completed_correct(old)} | {completed_correct(new)} | {ground} | "
            f"{mean_latency:.3f} | {sum(int(r.get('tokens_in', 0) or 0) for r in subset)} | "
            f"{sum(int(r.get('tokens_out', 0) or 0) for r in subset)} |")
    cost = sum(float(r.get("cost_usd", 0) or 0) for r in records)
    lines += ["", f"Records: {len(archived)} archived, {len(newly_run)} newly executed; {len(records)} total.",
              f"Mean latency across all records: {statistics.mean(latency):.3f} ms" if latency else "Mean latency: n/a (no records)",
              f"Nearest-rank p95 latency across all records: {p95:.3f} ms" if p95 is not None else "Nearest-rank p95 latency: n/a (no records)",
              f"Token totals: {sum(int(r.get('tokens_in', 0) or 0) for r in records)} input, {sum(int(r.get('tokens_out', 0) or 0) for r in records)} output.",
              f"Recorded cost total: ${cost:.8f} USD.", "",
              "## Failures", ""]
    failures = [r for r in records if r.get("status") != "completed" or
                not bool(r.get("correctness", r.get("correct")))]
    causes = {}
    for record in failures:
        cause = record.get("failure_cause") or record.get("error")
        if not cause:
            cause = {"sql": "Archived generated SQL result differed from gold rows",
                     "rag": "Archived refusal, citation, or required answer terms did not match",
                     "agent": "Archived required-tool or source criteria did not match"}.get(
                         record["part"], "Incorrect archived result")
        causes.setdefault((record["part"], str(cause)), []).append(record["case_id"])
    if causes:
        for (part, cause), ids in causes.items():
            lines.append(f"- **{part}:** {cause} ({', '.join(ids)}).")
    else:
        lines.append("- No failed or incorrect records.")
    lines += ["", "Archived SQL model answers were correct in 8/15 cases; the other seven are generation/result mismatches. Gold SQL verification is a separate check and does not change those historical correctness flags.",
              "Archived RAG answers were correct and grounded in 9/15 cases; six recorded failures (`rag-02`–`rag-07`) refused supported policy questions or missed required evidence/terms. Fix policy retrieval and grounded answer generation first because these failures affect required employee-policy tasks.",
              "All 15 archived Agent cases errored because SerpAPI credentials were missing and Wikipedia requests failed with `URLError`; no Agent case is recorded as successful. Restore tool configuration and network access before another Agent evaluation.",
              "Archived prompts differ from the current capstone wording for `rag-01`, `rag-06`, `rag-14`, and `agent-01`. Their historical inputs and outputs remain preserved; those records are not new executions.",
              f"Current run distinction: {len(newly_run)} of {len(records)} records are marked newly executed. No archived correctness value is recalculated here.", "",
              "## Langfuse", "",
              f"Runner connection status for this invocation: {langfuse_status}.",
              f"Archived records marked exported: {sum(bool(r.get('langfuse_exported')) for r in archived)}/{len(archived)}; archived records without an export marker: {sum('langfuse_exported' not in r for r in archived)}.",
              f"Newly executed records marked exported: {sum(bool(r.get('langfuse_exported')) for r in newly_run)}/{len(newly_run)}.",
              f"Trace IDs are stored per result; unique IDs: {len({r.get('trace_id') for r in records})}/{len(records)}.",
              "Connectivity is determined only when the runner is invoked; this report does not infer current connectivity from archived export flags.", ""]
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
    records, result_metadata = _load_results()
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
                _save_results(records, result_metadata)
            except Exception as exc:
                record["langfuse_export_error"] = type(exc).__name__
                langfuse_status = f"trace export failed ({type(exc).__name__})"
                _save_results(records, result_metadata)
    for case in cases:
        case_id = case.get("case_id", case.get("id"))
        if not case_id:
            raise ValueError("Every evaluation case must include case_id or id")
        if case["part"] not in parts or case_id in done:
            continue
        records = [r for r in records if r["case_id"] != case_id]
        trace_id = (prior_trace_ids.get(case_id)
                    if args.resume and not args.force else None) or uuid.uuid4().hex
        started = time.perf_counter()
        record = {"case_id": case_id, "part": case["part"], "trace_id": trace_id,
                  "input": case["question"], "timestamp": datetime.now(timezone.utc).isoformat(),
                  "model": os.getenv("LLM_MODEL", "unknown"),
                  "evaluation_origin": "newly_executed",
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
        _save_results(records, result_metadata)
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
        _save_results(records, result_metadata)
    _report(records, langfuse_status)
    print(f"Saved {len(records)} case results to {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
