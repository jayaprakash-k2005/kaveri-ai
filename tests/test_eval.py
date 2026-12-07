import json
import sqlite3
from pathlib import Path

from eval.eval_runner import (_agent_groundedness, _cost, _equal, _load_results,
                              _save_results, resolve_database_path)


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_set_has_forty_five_unique_cases_and_required_split():
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))
    assert len(cases) == 45
    assert len({case["case_id"] for case in cases}) == 45
    assert {part: sum(case["part"] == part for case in cases)
            for part in ("sql", "rag", "agent")} == {"sql": 15, "rag": 15, "agent": 15}
    assert len({case["id"] for case in cases}) == 45
    assert all(case["id"] == case["case_id"] for case in cases)
    sql_cases = [case for case in cases if case["part"] == "sql"]
    assert all("gold_sql" in case and "expected" in case for case in sql_cases)
    required_questions = {
        "What is the annual leave entitlement?",
        "How do I claim travel expenses?",
        "What is the share price of Tesla today?",
        "Research vector databases and compare three approaches, citing sources.",
    }
    assert required_questions <= {case["question"] for case in cases}


def test_each_gold_sql_matches_its_checked_in_expected_rows():
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))
    sql_cases = [case for case in cases if case["part"] == "sql"]
    database = resolve_database_path()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        for case in sql_cases:
            rows = [list(row) for row in connection.execute(case["gold_sql"]).fetchall()]
            assert rows == case["expected"], case["case_id"]


def test_archived_results_wrapper_and_metrics_are_intact():
    payload = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict) and isinstance(payload.get("cases"), list)
    records = payload["cases"]
    assert len(records) == len(cases) == 45
    assert {record["case_id"] for record in records} == {case["case_id"] for case in cases}
    assert len({record["trace_id"] for record in records}) == 45
    required_metrics = {"status", "correctness", "groundedness", "latency_ms",
                        "tokens_in", "tokens_out", "cost_usd"}
    assert all(required_metrics <= record.keys() for record in records)
    assert all(record.get("evaluation_origin") == "archived" for record in records)


def test_results_runner_roundtrips_wrapped_json(monkeypatch):
    records = [{"case_id": "test-1", "trace_id": "trace-1"}]
    metadata = {"provenance": "offline fixture"}
    captured = {}
    monkeypatch.setattr("eval.eval_runner._save",
                        lambda path, value: captured.update(path=path, value=value))
    _save_results(records, metadata)
    payload = captured["value"]
    monkeypatch.setattr("eval.eval_runner.Path.exists", lambda _self: True)
    monkeypatch.setattr("eval.eval_runner.Path.read_text",
                        lambda _self, encoding=None: json.dumps(payload))
    loaded_records, loaded_metadata = _load_results(Path("fixture.json"))
    assert loaded_records == records
    assert loaded_metadata == metadata
    assert payload == {"cases": records, "provenance": "offline fixture"}


def test_evaluation_numeric_comparison_and_cost_calculation(monkeypatch):
    assert _equal([[12.0]], [[12]])
    assert not _equal([[12.1]], [[12]])
    monkeypatch.setenv("EVAL_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("EVAL_OUTPUT_USD_PER_MILLION", "4")
    assert _cost(1_000_000, 500_000) == 4.0


def test_agent_groundedness_uses_only_tool_returned_citations():
    first = "https://example.org/first"
    second = "https://example.org/second"
    report = (f"- Vector systems index embeddings [{first}].\n"
              f"- Retrieval returns similar items [{second}].\n\nSources\n{first}\n{second}")
    assert _agent_groundedness(report, [first, second])
    assert not _agent_groundedness(report, [first])
