"""Safe question-to-SQL prompt chain for the Kaveri Exports database."""
from __future__ import annotations

import json
import os
import re

from sqlalchemy import create_engine, inspect, text

from src.llm_client import LLMClient

PROMPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///kaveri.db"))


def _read(name: str) -> str:
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read()


def schema_text() -> str:
    """Return the live database schema, including SQL types."""
    insp = inspect(engine)
    names = sorted(insp.get_table_names())
    if not names:
        raise RuntimeError("Database has no tables; run setup_database.py first")
    return "\n".join(
        f"{table}({', '.join(c['name'] + ' ' + str(c['type']) for c in insp.get_columns(table))})"
        for table in names
    )


def parse_json(reply: str) -> dict:
    """Parse one JSON object from plain output or a markdown fenced reply."""
    if not isinstance(reply, str):
        raise ValueError("LLM reply must be text")
    fenced = re.search(r"```(?:json)?\s*(.*?)```", reply, flags=re.I | re.S)
    candidate = fenced.group(1).strip() if fenced else reply.strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(candidate):
        if char == "{":
            obj, _ = decoder.raw_decode(candidate[index:])
            if not isinstance(obj, dict):
                break
            return obj
    raise ValueError("LLM reply did not contain a valid JSON object")


def _sql_without_literals_and_comments(sql: str) -> str:
    """Blank comments and quoted values while retaining SQL structure."""
    out = []
    i = 0
    quote = None
    while i < len(sql):
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < len(sql) else ""
        if quote:
            if ch == quote:
                if nxt == quote:
                    out.extend("  "); i += 2; continue
                quote = None
            out.append(" ")
            i += 1
        elif ch in "'\"`":
            quote = ch; out.append(" "); i += 1
        elif ch == "[":
            quote = "]"; out.append(" "); i += 1
        elif ch == "-" and nxt == "-":
            while i < len(sql) and sql[i] not in "\r\n":
                out.append(" "); i += 1
        elif ch == "/" and nxt == "*":
            out.extend("  "); i += 2
            while i < len(sql) and sql[i:i + 2] != "*/":
                out.append(" "); i += 1
            if i < len(sql):
                out.extend("  "); i += 2
        else:
            out.append(ch); i += 1
    if quote:
        raise ValueError("Unterminated quoted value in SQL")
    return "".join(out)


def check_sql(sql: str) -> None:
    """Allow exactly one SELECT statement and reject write/administrative SQL."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty string")
    clean = _sql_without_literals_and_comments(sql).strip()
    if clean.endswith(";"):
        clean = clean[:-1].rstrip()
    if ";" in clean:
        raise ValueError("Multiple SQL statements are not allowed")
    tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*", clean)
    if not tokens or tokens[0].upper() != "SELECT":
        raise ValueError("Only a single SELECT statement is allowed")
    banned = {"DELETE", "DROP", "UPDATE", "INSERT", "ALTER", "CREATE", "ATTACH", "PRAGMA"}
    found = banned.intersection(token.upper() for token in tokens)
    if found:
        raise ValueError("Dangerous SQL keyword blocked: " + ", ".join(sorted(found)))


def run_select(sql: str) -> tuple[list[str], list[list]]:
    """Check the SQL, run it, and return (columns, rows)."""
    check_sql(sql)
    with engine.connect() as con:
        if con.dialect.name == "sqlite":
            # Guard the connection itself as well as the generated SQL.
            con.exec_driver_sql("PRAGMA query_only=ON")
        result = con.execute(text(sql))
        cols, rows = list(result.keys()), [list(r) for r in result.fetchmany(50)]
    return cols, [[round(v, 2) if isinstance(v, float) else v for v in r] for r in rows]


class SqlAssistant:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()

    def _json(self, messages) -> dict:
        try:
            reply = self.client.chat(messages, stream=False, temperature=0)
        except TypeError:
            reply = self.client.chat(messages, stream=False)
        return parse_json(reply.content)

    def write_sql(self, question: str) -> str:
        system = _read("nl2sql_system.md").replace("{schema}", schema_text())
        messages = [{"role": "system", "content": system}]
        for ex in json.loads(_read("nl2sql_few_shot.json")):
            messages.extend([
                {"role": "user", "content": ex["question"]},
                {"role": "assistant", "content": json.dumps({"sql": ex["sql"]})},
            ])
        messages.append({"role": "user", "content": question})
        payload = self._json(messages)
        sql = payload.get("sql")
        if not isinstance(sql, str):
            raise ValueError("LLM JSON response must contain a SQL string")
        sql = sql.strip()
        check_sql(sql)
        return sql.rstrip().removesuffix(";").strip()

    def ask(self, question: str) -> dict:
        steps = []
        sql = self.write_sql(question)
        steps.append({"step": "write_sql", "output": {"sql": sql}})
        try:
            cols, rows = run_select(sql)
        except Exception as first_error:
            # One bounded repair attempt; the candidate is safety-checked before execution.
            steps.append({"step": "run_sql", "sql": sql, "error": str(first_error)})
            repaired = self._json([
                {"role": "system", "content": _read("nl2sql_system.md").replace("{schema}", schema_text())},
                {"role": "user", "content": json.dumps({
                    "question": question, "failed_sql": sql, "database_error": str(first_error),
                    "instruction": "Return corrected SQL as JSON. Keep it to one safe SELECT."
                }, ensure_ascii=False)},
            ]).get("sql")
            if not isinstance(repaired, str):
                raise first_error
            repaired = repaired.strip().removesuffix(";").strip()
            check_sql(repaired)
            steps.append({"step": "repair_sql", "output": {"sql": repaired}})
            sql = repaired
            cols, rows = run_select(sql)
        steps.append({"step": "run_sql", "columns": cols, "rows": rows[:10]})
        said = self._json([
            {"role": "system", "content": _read("answer_system.md")},
            {"role": "user", "content": json.dumps({
                "question": question, "sql": sql, "columns": cols, "rows": rows[:10]
            }, ensure_ascii=False)},
        ])
        if "answer_value" not in said or "answer" not in said:
            raise ValueError("Answer JSON must include answer_value and answer")
        steps.append({"step": "answer", "output": said})
        # The first selected cell is the requested entity in single-result ranked
        # queries (for example, top customer/category/sales head). Use DB data.
        value = rows[0][0] if len(rows) == 1 else said.get("answer_value")
        if isinstance(value, float):
            value = round(value, 2)
        return {"question": question, "sql": sql, "answer_value": value,
                "answer": str(said.get("answer", "")), "steps": steps}
