import json
import sqlite3
from pathlib import Path

from eval.eval_runner import _cost, _equal


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_set_has_forty_five_unique_cases_and_required_split():
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))
    assert len(cases) == 45
    assert len({case["case_id"] for case in cases}) == 45
    assert {part: sum(case["part"] == part for case in cases)
            for part in ("sql", "rag", "agent")} == {"sql": 15, "rag": 15, "agent": 15}


def test_each_gold_sql_matches_its_checked_in_expected_rows():
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))
    sql_cases = [case for case in cases if case["part"] == "sql"]
    with sqlite3.connect(ROOT / "kaveri.db") as connection:
        for case in sql_cases:
            rows = [list(row) for row in connection.execute(case["gold_sql"]).fetchall()]
            assert rows == case["expected"], case["case_id"]


def test_evaluation_numeric_comparison_and_cost_calculation(monkeypatch):
    assert _equal([[12.0]], [[12]])
    assert not _equal([[12.1]], [[12]])
    monkeypatch.setenv("EVAL_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("EVAL_OUTPUT_USD_PER_MILLION", "4")
    assert _cost(1_000_000, 500_000) == 4.0
