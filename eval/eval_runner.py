"""Run the checked-in SQL, RAG and research-agent evaluation set.

Results are written after each case, so an interrupted run can be resumed with
``python -m eval.eval_runner --resume``. No paid provider is configured here.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(__file__).resolve().parent
CASES_PATH = EVAL / "test_set.json"
RESULTS_PATH = EVAL / "results.json"
REPORT_PATH = EVAL / "report.md"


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
        output = assistant.ask(case["question"])
        _cols, actual_rows = __import__("src.sql_assistant", fromlist=["run_select"]).run_select(output["sql"])
        correct = _equal(actual_rows, case["expected"])
        grounded = None
        return output, correct, grounded, _usage(assistant.client)
    if part == "rag":
        from src.rag import DocAssistant
        assistant = DocAssistant()
        output = assistant.query(case["question"])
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
    output = assistant.run(case["question"])
    details = getattr(assistant, "last_details", {})
    urls = set(details.get("tool_urls", []))
    citations = set(output.get("sources", []))
    correct = all(name in {s["tool"] for s in output.get("trace", [])}
                  for name in case["required_tools"])
    correct = correct and len(citations) >= case["min_sources"]
    grounded = correct and citations.issubset(urls)
    return output, correct, grounded, _usage(assistant, details)


def _langfuse_client():
    if not all(os.getenv(name) for name in
               ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST")):
        return None, "missing LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, or LANGFUSE_HOST"
    try:
        from langfuse import Langfuse
        return Langfuse(), "configured"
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
        })
    for metric in ("correctness", "groundedness"):
        value = record.get(metric)
        if value is not None:
            client.create_score(trace_id=record["trace_id"], name=metric,
                                value=float(bool(value)), data_type="BOOLEAN")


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
        ground = [r for r in done if r.get("groundedness") is not None]
        pct = lambda n, d: f"{100*n/d:.1f}%" if d else "n/a"
        lines.append(f"| {part} | {len(subset)} | {len(done)} | {pct(corr, len(subset))} | {pct(sum(bool(r.get('groundedness')) for r in ground), len(ground))} |")
    failures = [r for r in records if r.get("status") != "completed" or not r.get("correctness")]
    lines += ["", f"Average latency (all attempts): {statistics.mean(latency):.2f} ms" if latency else "Average latency: n/a (no cases attempted)",
              f"Nearest-rank p95 latency (all attempts): {p95:.2f} ms" if p95 is not None else "Nearest-rank p95 latency: n/a (no cases attempted)",
              f"Total cost: ${cost:.8f} USD", f"Token totals: {sum(r.get('tokens_in', 0) for r in records)} input, {sum(r.get('tokens_out', 0) for r in records)} output", "",
              "## Failures grouped by cause", ""]
    causes = {}
    for record in failures:
        cause = record.get("error") or "incorrect evaluation result"
        causes.setdefault(cause, []).append(record["case_id"])
    if causes:
        lines.extend(f"- {cause}: {', '.join(ids)}" for cause, ids in causes.items())
    else:
        lines.append("- None")
    lines += ["", "## Langfuse evidence", "", "Langfuse project: not configured" if langfuse_status.startswith("missing") else "Langfuse project: URL not supplied in the configuration.",
              "Trace screenshot: none supplied.", "", "## Conclusions and priorities", "",
              "Configure the local free LLM provider to execute cases. Configure Langfuse credentials to export traces. Replace token pricing environment values only when using a metered provider.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", default="sql,rag,agent", help="comma-separated component names")
    parser.add_argument("--resume", action="store_true", help="skip case IDs already in results.json")
    args = parser.parse_args(argv)
    parts = {part.strip() for part in args.parts.split(",") if part.strip()}
    invalid = parts - {"sql", "rag", "agent"}
    if invalid:
        parser.error("unknown parts: " + ", ".join(sorted(invalid)))
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    records = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if args.resume and RESULTS_PATH.exists() else []
    done = {r["case_id"] for r in records}
    langfuse, langfuse_status = _langfuse_client()
    for case in cases:
        if case["part"] not in parts or case["case_id"] in done:
            continue
        trace_id = uuid.uuid4().hex
        started = time.perf_counter()
        record = {"case_id": case["case_id"], "part": case["part"], "trace_id": trace_id,
                  "input": case["question"], "timestamp": datetime.now(timezone.utc).isoformat(),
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
            record.update(status="error", error=reason)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        record["cost_usd"] = _cost(record["tokens_in"], record["tokens_out"])
        records.append(record)
        try:
            _send_trace(langfuse, record)
        except Exception as exc:
            langfuse_status = f"trace export failed ({type(exc).__name__})"
        _save(RESULTS_PATH, records)
        print(f"{record['case_id']}: {record['status']}")
    if langfuse:
        try:
            langfuse.flush()
        except Exception:
            langfuse_status = "flush failed"
    _report(records, langfuse_status)
    print(f"Saved {len(records)} case results to {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
