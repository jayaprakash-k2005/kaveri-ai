"""NL -> SQL as a LangChain chain that remembers the conversation (Midstone 7, P3).

prompt (schema of the tables Chroma picks + definitions + history) -> model ->
JSON {"sql"} -> safety check -> run read-only -> answer. The history holds each
earlier question and the SQL that answered it, so "And in 2023?" is read as
"the same question, for 2023".
"""
from __future__ import annotations

import json
import re

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sqlalchemy import inspect

from src import schema_index                                   # midstone 6
from src.lc import chat_model                                  # this folder: lc.py
from src.sql_assistant import (_read, _sql_without_literals_and_comments, engine,
                               parse_json, run_select)                 # midstone 5

FOLLOW_UP = ("Earlier questions in this conversation are above, each with the SQL that answered "
             "it. A follow-up such as 'And in 2023?' or 'from them' refers to them: keep the same "
             "filters and change only what the new question changes.")


def schema_for(tables: list[str]) -> str:
    insp = inspect(engine)
    return "\n".join(f"{t}({', '.join(c['name'] + ' ' + str(c['type']) for c in insp.get_columns(t))})"
                     for t in tables)


def tables_in_sql(sql: str) -> list[str]:
    """Return real database table names referenced by FROM and JOIN clauses."""
    clean = _sql_without_literals_and_comments(sql)
    available = set(inspect(engine).get_table_names())
    found = re.findall(r"\b(?:FROM|JOIN)\s+(?:[A-Za-z_]\w*\.)?([A-Za-z_]\w*)",
                       clean, flags=re.I)
    return list(dict.fromkeys(name for name in found if name in available))


def _few_shot() -> list:
    msgs = []
    for ex in json.loads(_read("nl2sql_few_shot.json")):
        msgs += [HumanMessage(ex["question"]), AIMessage(json.dumps({"sql": ex["sql"]}))]
    return msgs


class SqlChain:
    def __init__(self, llm=None):
        self.llm = llm or chat_model()
        self.history = InMemoryChatMessageHistory()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "{system}"),
            MessagesPlaceholder("examples"),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _tables(self, question: str) -> list[str]:
        tables = set(schema_index.tables_for(question))
        # A follow-up ("And in 2023?") carries no table words: keep the tables of the turns before.
        for m in self.history.messages:
            if isinstance(m, HumanMessage):
                tables |= set(schema_index.tables_for(m.content))
        return sorted(tables)

    def ask(self, question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be non-empty text")
        tables = self._tables(question)
        # The schema text is passed as a variable, never parsed as a template: its braces stay literal.
        system = _read("nl2sql_system.md").replace("{schema}", schema_for(tables)) + "\n\n" + FOLLOW_UP
        inputs = {"system": system, "examples": _few_shot(), "history": self.history.messages,
                  "question": question}
        payload = parse_json(self.chain.invoke(inputs))
        sql = payload.get("sql") if isinstance(payload, dict) else None
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError('LLM JSON response must contain a non-empty "sql" string')
        sql = sql.strip()
        try:
            cols, rows = run_select(sql)
        except ValueError:              # check_sql refused it: never 'repair' that
            raise
        except Exception as e:          # one repair, with the database's own error
            error = str(getattr(e, "orig", e)).split("\n")[0]
            inputs["question"] = (f"{question}\n\nYour query was: {sql}\nIt failed with: {error}\n"
                                  "Join through the tables the columns belong to, and reply with the "
                                  'corrected query as JSON: {"sql": "..."}')
            payload = parse_json(self.chain.invoke(inputs))
            sql = payload.get("sql") if isinstance(payload, dict) else None
            if not isinstance(sql, str) or not sql.strip():
                raise ValueError('LLM repair response must contain a non-empty "sql" string')
            sql = sql.strip()
            cols, rows = run_select(sql)
        used_tables = tables_in_sql(sql)
        # For a ranked entity question, the first result cell is the answer entity;
        # the remaining cells stay available for the explanatory answer string.
        value = rows[0][0] if len(rows) == 1 else rows
        self.history.add_message(HumanMessage(content=question))
        self.history.add_message(AIMessage(content=json.dumps({"sql": sql}, ensure_ascii=False)))
        if len(rows) == 1 and len(rows[0]) == 1:
            shown = f"${value:,.2f} USD" if isinstance(value, (int, float)) else str(value)
            answer = f"The database result is {shown}."
        elif len(rows) == 1 and len(rows[0]) >= 2:
            name, amount = rows[0][0], rows[0][1]
            shown = f"${amount:,.2f} USD" if isinstance(amount, (int, float)) else str(amount)
            answer = f"The database result is {name}: {shown}."
        else:
            answer = f"The database returned {len(rows)} rows."
        return {"question": question, "sql": sql, "tables": used_tables, "answer_value": value,
                "answer": answer}
