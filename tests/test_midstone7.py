import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from src import agent, rag, retriever, sql_assistant, sql_chain


@pytest.mark.parametrize("query", [
    "UPDATE accounts SET balance = 0",
    "DELETE FROM accounts",
    "INSERT INTO accounts VALUES (1)",
    "DROP TABLE accounts",
    "ALTER TABLE accounts ADD COLUMN secret TEXT",
    "PRAGMA query_only=OFF",
    "ATTACH DATABASE 'other.db' AS other",
    "SELECT 1; DELETE FROM accounts",
])
def test_sql_safety_rejects_non_readonly_or_multiple_statements(query):
    with pytest.raises(ValueError):
        sql_assistant.check_sql(query)


def test_run_select_is_readonly(monkeypatch):
    test_engine = create_engine("sqlite://", poolclass=StaticPool)
    with test_engine.begin() as connection:
        connection.execute(text("CREATE TABLE records (value INTEGER)"))
        connection.execute(text("INSERT INTO records VALUES (7)"))
    monkeypatch.setattr(sql_assistant, "engine", test_engine)

    columns, rows = sql_assistant.run_select("SELECT value FROM records")
    assert columns == ["value"]
    assert rows == [[7]]
    with pytest.raises(ValueError):
        sql_assistant.run_select("DELETE FROM records")
    with test_engine.connect() as connection:
        assert connection.execute(text("SELECT value FROM records")).scalar_one() == 7
    test_engine.dispose()


def test_sql_chain_keeps_three_turn_context_and_uses_db_results(monkeypatch):
    statements = [
        "SELECT SUM(o.total_amount) FROM orders o JOIN customers c ON c.customer_id=o.customer_id WHERE c.country='Germany' AND o.order_date >= '2024-01-01'",
        "SELECT SUM(o.total_amount) FROM orders o JOIN customers c ON c.customer_id=o.customer_id WHERE c.country='Germany' AND o.order_date >= '2023-01-01'",
        "SELECT p.product_name, SUM(oi.line_total) FROM orders o JOIN customers c ON c.customer_id=o.customer_id JOIN order_items oi ON oi.order_id=o.order_id JOIN products p ON p.product_id=oi.product_id WHERE c.country='Germany' AND o.order_date >= '2023-01-01' GROUP BY p.product_name ORDER BY SUM(oi.line_total) DESC LIMIT 1",
    ]
    calls = []

    def fake_model(prompt_value):
        messages = prompt_value.to_messages()
        calls.append(messages)
        return json.dumps({"sql": statements[len(calls) - 1]})

    monkeypatch.setattr(sql_chain, "schema_for", lambda tables: "orders and customers test schema")
    monkeypatch.setattr(sql_chain.schema_index, "tables_for", lambda question: ["orders", "customers"])
    monkeypatch.setattr(sql_chain, "tables_in_sql", lambda statement: ["orders", "customers"] if "order_items" not in statement else ["orders", "customers", "order_items", "products"])

    def fake_run_select(statement):
        sql_assistant.check_sql(statement)
        if "2024-01-01" in statement:
            return ["revenue"], [[88397.96]]
        if "2023-01-01" in statement and "GROUP BY" not in statement:
            return ["revenue"], [[79245.97]]
        return ["product_name", "revenue"], [["Leather Handbag", 10597.71]]

    monkeypatch.setattr(sql_chain, "run_select", fake_run_select)
    chain = sql_chain.SqlChain(llm=RunnableLambda(fake_model))
    turns = [
        chain.ask("What was the total revenue from customers in Germany in 2024?"),
        chain.ask("And in 2023?"),
        chain.ask("Which product earned the most from them that year?"),
    ]

    assert [turn["answer_value"] for turn in turns] == [88397.96, 79245.97, "Leather Handbag"]
    assert turns[0]["tables"] == ["orders", "customers"]
    assert "products" in turns[2]["tables"]
    assert len(chain.history.messages) == 6
    for prior_question in ("What was the total revenue from customers in Germany in 2024?", "And in 2023?"):
        assert any(isinstance(message, HumanMessage) and message.content == prior_question
                   for message in calls[2])
    assert any(isinstance(message, AIMessage) and '"sql"' in message.content
               for message in calls[2])


def test_policy_retriever_filters_scores_and_rag_validates_citation(monkeypatch):
    evidence = rag.Chunk("Leave_Policy.pdf", 2,
                         "Employees receive 12 paid days of sick leave per calendar year.")
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [(0.91, evidence), (0.04, rag.Chunk("Other.pdf", 1, "irrelevant"))])
    policy_retriever = retriever.PolicyRetriever(min_score=0.15)
    documents = policy_retriever.invoke("How many days of sick leave do I get?")
    assert len(documents) == 1
    assert documents[0].metadata == {"source": "Leave_Policy.pdf", "page": 2, "score": 0.91}

    model = RunnableLambda(lambda _: json.dumps({
        "answer": "The policy provides 12 paid days of sick leave per calendar year.",
        "citations": ["Leave_Policy.pdf"], "refused": False,
    }))
    answer = retriever.rag_chain(llm=model)("How many days of sick leave do I get?")
    assert answer == {"answer": "The policy provides 12 paid days of sick leave per calendar year.",
                      "citations": ["Leave_Policy.pdf"], "answer_days": 12, "refused": False}


@pytest.mark.parametrize(("answer", "evidence"), [
    ("12 days of paid sick leave", "Employees receive 12 days of paid sick leave per calendar year."),
    ("12 paid sick leave days", "Employees receive 12 paid sick leave days per calendar year."),
    ("12 days of paid sick leave", "Employees receive 12 paid sick leave days per calendar year."),
    ("12 paid sick leave days", "Employees receive 12 days of paid sick leave per calendar year."),
])
def test_supported_days_accepts_both_word_orders(answer, evidence):
    document = retriever.Document(page_content=evidence,
                                  metadata={"source": "Leave_Policy.pdf", "page": 1})
    assert retriever._supported_days("How many sick leave days do I get?", answer,
                                     [document], ["Leave_Policy.pdf"]) == 12


def test_supported_days_rejects_unsupported_number_and_leave_type():
    sick_policy = retriever.Document(
        page_content="Employees receive 12 days of paid sick leave per calendar year.",
        metadata={"source": "Leave_Policy.pdf", "page": 1},
    )
    assert retriever._supported_days(
        "How many sick leave days do I get?", "You get 13 days of paid sick leave.",
        [sick_policy], ["Leave_Policy.pdf"],
    ) is None

    annual_policy = retriever.Document(
        page_content="Employees receive 20 days of paid annual leave per calendar year.",
        metadata={"source": "Leave_Policy.pdf", "page": 1},
    )
    assert retriever._supported_days(
        "How many sick leave days do I get?", "You get 20 paid annual leave days.",
        [annual_policy], ["Leave_Policy.pdf"],
    ) is None


def test_supported_days_requires_cited_evidence():
    document = retriever.Document(
        page_content="Employees receive 12 paid sick leave days per calendar year.",
        metadata={"source": "Leave_Policy.pdf", "page": 1},
    )
    assert retriever._supported_days(
        "How many sick leave days do I get?", "You get 12 paid sick leave days.",
        [document], [],
    ) is None


def test_rag_refuses_when_retrieval_has_no_support(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [])
    called = []
    model = RunnableLambda(lambda _: called.append(True) or "{}")
    answer = retriever.rag_chain(llm=model)("What is the confidential payroll password?")
    assert answer["refused"] is True
    assert answer["citations"] == []
    assert not called


def _long_cited_report(search_url, wiki_url, student_number=None):
    claims = [
        "Vector search retrieves semantically similar items from indexed representations",
        "The source describes the data as embeddings stored in a vector space",
        "Approximate nearest neighbor methods are used to find similar vectors efficiently",
        "The search source documents indexing as one part of vector retrieval design",
        "Wikipedia describes semantic search among the documented vector database use cases",
        "The search result explains that semantic matching differs from simple keyword matching",
        "The system can return similar items based on their vector representations",
        "The retrieved material identifies retrieval augmented generation as one application",
        "The source also lists recommendation as a possible similarity search application",
        "These citations identify the retrieved evidence used to support this report",
    ]
    report = "\n".join(f"- {claim} [{search_url if i % 2 == 0 else wiki_url}]."
                        for i, claim in enumerate(claims)) + f"\n\nSources\n{search_url}\n{wiki_url}"
    return f"Student number: {student_number}.\n\n{report}" if student_number else report


class _FakeTool:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    def invoke(self, args):
        self.calls += 1
        return self.output


class _ScriptedToolModel:
    def __init__(self, sequence, report):
        self.sequence = list(sequence)
        self.report = report
        self.calls = 0
        self.seen_messages = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen_messages.append(list(messages))
        index = self.calls
        self.calls += 1
        if index < len(self.sequence):
            name = self.sequence[index]
            return AIMessage(content="", tool_calls=[{
                "name": name, "args": {"query": "unit test query"}, "id": f"call-{index}", "type": "tool_call"
            }])
        return AIMessage(content=self.report)


def test_agent_enforces_tool_caps_and_persists_trace_json_and_sqlite(monkeypatch):
    search_url = "https://example.org/vector-search"
    wiki_url = "https://en.wikipedia.org/wiki/Vector_search"
    evidence_text = agent.URL_RE.sub("", _long_cited_report(search_url, wiki_url).split("\n\nSources", 1)[0])
    search_tool = _FakeTool(json.dumps([{"title": "Search evidence", "link": search_url,
                                         "snippet": evidence_text}]))
    wiki_tool = _FakeTool(json.dumps({"title": "Vector search", "url": wiki_url,
                                      "summary": evidence_text}))

    # Repeated identical tool requests return the in-memory result without retrieval.
    sequence = ["serpapi_search", "serpapi_search", "wikipedia", "wikipedia"]
    model = _ScriptedToolModel(sequence, _long_cited_report(search_url, wiki_url, "UNIT-TEST-ID"))
    database = create_engine("sqlite://", poolclass=StaticPool)
    monkeypatch.setattr(agent, "HISTORY_URL", "sqlite://")
    monkeypatch.setattr(agent, "create_engine", lambda *args, **kwargs: database)
    research_agent = agent.ResearchAgent(llm=model)
    research_agent.tools = {"serpapi_search": search_tool, "wikipedia": wiki_tool}

    run = research_agent.run("Research vector search for this unit test.", "UNIT-TEST-ID")
    assert run["report"].startswith("Student number: UNIT-TEST-ID.")
    assert run["report"] == model.report
    assert any(isinstance(message, SystemMessage) and "Student number: UNIT-TEST-ID." in message.content
               for message in model.seen_messages[0])
    assert any(isinstance(message, HumanMessage) and
               message.content == "Research vector search for this unit test."
               for message in model.seen_messages[0])
    assert len(run["trace"]) == 2
    assert sum(step["tool"] == "serpapi_search" for step in run["trace"]) == 1
    assert search_tool.calls == 1
    assert wiki_tool.calls == 1
    assert {step["tool"] for step in run["trace"]} == {"serpapi_search", "wikipedia"}

    decoded = json.loads(json.dumps(run))
    assert {"run_id", "task", "student_number", "report", "sources", "trace"} <= decoded.keys()
    assert decoded["student_number"] == "UNIT-TEST-ID"
    assert len(agent.validate_report(decoded["report"], [search_url, wiki_url])) >= 2

    with database.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == 1
        saved = connection.execute(text("SELECT task, student_number, report FROM runs WHERE run_id=:id"),
                                   {"id": run["run_id"]}).one()
        assert saved.task == run["task"] and saved.student_number == "UNIT-TEST-ID"
        assert saved.report == run["report"]
        records = connection.execute(text(
            "SELECT step_no, tool, input, output FROM steps WHERE run_id=:id ORDER BY step_no"
        ), {"id": run["run_id"]}).all()
        assert [record.step_no for record in records] == [1, 2]
        assert [record.tool for record in records] == [step["tool"] for step in run["trace"]]
        assert all(record.input and record.output for record in records)
    database.dispose()


def test_selected_structured_evidence_reaches_generation_and_all_urls_survive(monkeypatch):
    flat_url, graph_url, ivf_url, evidence, _ = _citation_validation_fixture()
    rows = [
        {"title": "Flat exact search", "link": flat_url, "snippet": evidence[flat_url]},
        {"title": "HNSW graph search", "link": graph_url, "snippet": evidence[graph_url]},
        {"title": "IVF cluster search", "link": ivf_url, "snippet": evidence[ivf_url]},
    ]
    report = f"""| Approach | How it works | Advantages | Disadvantages | Performance/Scalability | Suitable use cases | Supporting source URLs |
|---|---|---|---|---|---|---|
| Flat / Brute-force | Flat exact scanning compares each query vector with all stored vectors. | It returns accurate exact results for each vector query. | Exhaustive scanning has high cost on large collections. | Linear search cost grows with the number of stored vectors. | Choose Flat for smaller collections where exact results matter. | pending |
| HNSW | HNSW graph links guide approximate nearest-neighbor search through vectors. | Graph traversal enables fast retrieval for interactive search. | The graph index requires higher memory use. | Retrieval is fast at larger scale but uses more memory. | Choose HNSW for large collections needing low latency. | pending |
| IVF | IVF partitions vectors into clusters and searches selected clusters. | Searching fewer clusters can lower search cost. | Recall depends on probes and index configuration parameters. | Probe settings trade search cost against recall as collections grow. | Choose IVF when cluster search and recall can be tuned. | pending |

Conclusion
Choose Flat for exact search on smaller collections, HNSW for fast retrieval, and IVF for tunable clustered search.

Sources
{flat_url}
{graph_url}
{ivf_url}"""
    model = _ScriptedToolModel(["serpapi_search", "wikipedia"], report)
    monkeypatch.setenv("SERPAPI_API_KEY", "fixture-key")
    research_agent = agent.ResearchAgent(llm=model)
    research_agent.tools = {
        "serpapi_search": _FakeTool(json.dumps(rows)),
        "wikipedia": _FakeTool(json.dumps({
            "title": "Flat exact search", "url": flat_url,
            "summary": "Flat search compares each query against every stored vector exactly.",
        })),
    }
    monkeypatch.setattr(agent, "save_run", lambda run, outputs: None)

    result = research_agent.run("Research vector databases and compare three approaches, citing sources.")

    selected_urls = set(research_agent.last_details["selected_evidence_urls"])
    assert research_agent.last_details["selected_evidence_count"] == 3
    assert selected_urls == {flat_url, graph_url, ivf_url}
    assert set(result["sources"]) == selected_urls
    assert all(url in result["report"] for url in selected_urls)
    evidence_message = next(message.content for message in model.seen_messages[-1]
                            if isinstance(message, HumanMessage) and
                            "selected structured evidence" in message.content)
    for url in selected_urls:
        assert url in evidence_message
    payload = json.loads(evidence_message.split("\n", 1)[1])
    assert all({"url", "title", "snippet", "relevant_approach", "claims_supported"} <= item.keys()
               for item in payload)
    assert len(agent.validate_agent_report(
        result["report"], research_agent.last_details["tool_urls"], result["task"],
        {item["url"]: item for item in payload}
    )) == 3
    unsupported = result["report"].replace(
        "Exhaustive scanning has high cost on large collections.",
        "Flat indexing uses quantum hashing with guaranteed zero latency.")
    unsupported = agent.attach_supported_comparison_citations(
        unsupported, {item["url"]: item for item in payload})
    with pytest.raises(ValueError, match="does not support"):
        agent.validate_agent_report(
            unsupported, research_agent.last_details["tool_urls"], result["task"],
            {item["url"]: item for item in payload})


def test_report_validator_rejects_unreturned_citation():
    allowed = ["https://example.org/known", "https://en.wikipedia.org/wiki/known"]
    report = _long_cited_report(*allowed).replace(allowed[0], "https://evil.example/fake", 1)
    with pytest.raises(ValueError, match="not returned"):
        agent.validate_report(report, allowed)


def _citation_validation_fixture():
    flat_url = "https://evidence.example/flat"
    graph_url = "https://evidence.example/hnsw"
    ivf_url = "https://evidence.example/ivf"
    evidence = {
        flat_url: ("Flat index performs exact vector scanning by comparing each query vector to every stored vector. "
                   "This exhaustive scan returns accurate exact search results. Linear scanning has high cost "
                   "on large vector collections and suits smaller collections where exact results matter."),
        graph_url: ("HNSW uses graph based approximate nearest neighbor search. Graph links enable fast retrieval "
                    "and HNSW has higher memory use. HNSW suits large vector collections needing low latency."),
        ivf_url: ("IVF partitions vectors into clusters and searches selected clusters. This cluster based index "
                  "can lower search cost when configured appropriately. Recall depends on the number of probes "
                  "and index parameters. IVF suits large collections when search cost and recall can be tuned."),
    }
    group = (
        "This report compares three approaches. Flat index performs exact vector scanning by comparing each query "
        "vector to every stored vector. This exhaustive scan returns accurate exact search results. Linear scanning "
        "has high cost on large vector collections and suits smaller collections where exact results matter. "
        "HNSW uses graph based approximate nearest neighbor search through linked nodes. Graph links enable fast "
        "retrieval and HNSW has higher memory use. HNSW suits large vector collections needing low latency. "
        "IVF partitions vectors into clusters and searches selected clusters. Recall depends on the number of "
        "probes and index parameters. IVF suits large collections where search cost and recall can be tuned."
    )
    return flat_url, graph_url, ivf_url, evidence, group


def test_citation_validator_accepts_grouped_claim_citations():
    flat_url, graph_url, ivf_url, evidence, group = _citation_validation_fixture()
    report = (group + f" [{flat_url}] [{graph_url}] [{ivf_url}]\n\nSources\n"
              + "\n".join((flat_url, graph_url, ivf_url)))
    assert set(agent.validate_report(report, list(evidence), evidence)) == set(evidence)


def test_citation_validator_accepts_one_grounded_citation_per_comparison_row():
    flat_url, graph_url, ivf_url, evidence, _ = _citation_validation_fixture()
    report = f"""| Approach | How it works | Advantages | Disadvantages | Performance/Scalability | Suitable use cases | Supporting source URLs |
|---|---|---|---|---|---|
| Flat / Brute-force | Flat exact scan compares each query with every stored vector. | It preserves accurate exact results for all vector queries. | Exhaustive scanning requires expensive work on larger collections. | Linear scan cost grows with the number of stored vectors. | Choose it for smaller collections where exact search matters. | [{flat_url}] |
| HNSW | HNSW graph links guide approximate nearest neighbor search through vectors. | Graph traversal enables fast retrieval for interactive queries. | Graph structures require higher memory use to maintain. | Fast retrieval scales to larger collections with increased memory. | Suitable for large collections that need low latency. | [{graph_url}] |
| IVF | IVF partitions vectors into clusters and searches selected regions. | Searching fewer clusters can reduce total query cost. | Recall depends on probes and index configuration parameters. | Configuration trades search cost against recall across collections. | Suitable for large collections with tunable search requirements. | [{ivf_url}] |

Conclusion
Choose Flat for exact small searches, HNSW for fast retrieval, and IVF for tunable cluster search.

Sources
{flat_url}
{graph_url}
{ivf_url}"""
    assert len(agent.validate_agent_report(
        report, list(evidence), "Research vector databases and compare three approaches.", evidence
    )) == 3


def test_comparison_requires_each_approach_exactly_once():
    flat_url, graph_url, ivf_url, evidence, _ = _citation_validation_fixture()
    report = f"""| Approach | How it works | Advantages | Disadvantages | Performance/Scalability | Suitable use cases | Supporting source URLs |
|---|---|---|---|---|---|---|
| Flat / Brute-force | Flat exact scan compares each query with every stored vector. | It preserves accurate exact results for all vector queries. | Exhaustive scanning requires expensive work on larger collections. | Linear scan cost grows with the number of stored vectors. | Choose it for smaller collections where exact search matters. | [{flat_url}] |
| HNSW | HNSW graph links guide approximate nearest neighbor search through vectors. | Graph traversal enables fast retrieval for interactive queries. | Graph structures require higher memory use to maintain. | Fast retrieval scales to larger collections with increased memory. | Suitable for large collections that need low latency. | [{graph_url}] |
| HNSW duplicate | IVF partitions vectors into clusters and searches selected regions. | Searching fewer clusters can reduce total query cost. | Recall depends on probes and index configuration parameters. | Configuration trades search cost against recall across collections. | Suitable for large collections with tunable search requirements. | [{ivf_url}] |

Conclusion
Choose Flat for exact small searches, HNSW for fast retrieval, and IVF for tunable cluster search.

Sources
{flat_url}
{graph_url}
{ivf_url}"""
    with pytest.raises(ValueError, match="Flat / Brute-force, HNSW, and IVF"):
        agent.validate_agent_report(
            report, list(evidence), "Research vector databases and compare three approaches.", evidence
        )


def test_citation_validator_rejects_missing_group_citation():
    flat_url, graph_url, ivf_url, evidence, group = _citation_validation_fixture()
    report = group + f"\n\nSources\n{flat_url}\n{graph_url}\n{ivf_url}"
    with pytest.raises(ValueError, match="citation"):
        agent.validate_report(report, list(evidence), evidence)


def test_citation_validator_rejects_fabricated_url():
    flat_url, graph_url, ivf_url, evidence, group = _citation_validation_fixture()
    fake_url = "https://evil.example/fabricated"
    report = (group + f" [{fake_url}] [{graph_url}] [{ivf_url}]\n\nSources\n"
              + "\n".join((fake_url, graph_url, ivf_url)))
    with pytest.raises(ValueError, match="not returned"):
        agent.validate_report(report, list(evidence), evidence)


def test_citation_validator_rejects_retrieved_but_irrelevant_source():
    _, graph_url, _, _, _ = _citation_validation_fixture()
    astronomy_url = "https://evidence.example/astronomy"
    unrelated = {
        astronomy_url: "Astronomy observes distant galaxies, stars, and planetary systems using telescopes.",
        graph_url: "Astronomy uses telescopes to observe distant planets, stars, and galaxies.",
    }
    claim = ("Vector indexing organizes embeddings to optimize retrieval of similar vectors and relevant "
            "representations. " * 8) + f"[{astronomy_url}] [{graph_url}]"
    report = claim + f"\n\nSources\n{astronomy_url}\n{graph_url}"
    with pytest.raises(ValueError, match="does not support"):
        agent.validate_report(report, list(unrelated), unrelated)


def test_agent_without_serpapi_key_uses_honest_wikipedia_fallback(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    research_agent = agent.ResearchAgent(llm=object())
    assert set(research_agent.tools) == {"wikipedia"}
    assert research_agent.required == ("wikipedia",)
    prompt = research_agent._system().lower()
    assert "google search is unavailable" in prompt
    assert "do not claim to have searched google" in prompt
    assert "at least two relevant article urls" in prompt


def test_agent_stops_without_inventing_sources_when_wikipedia_fails(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    model = _ScriptedToolModel(["wikipedia"], "unused")
    research_agent = agent.ResearchAgent(llm=model)
    research_agent.tools["wikipedia"] = _FakeTool(
        json.dumps({"error": "Wikipedia request failed (URLError)"}))
    monkeypatch.setattr(agent, "save_run", lambda run, outputs: None)

    with pytest.raises(RuntimeError, match="No research evidence"):
        research_agent.run("Research vector databases.")

    assert model.calls == 1
    assert research_agent.last_details["tool_urls"] == []
    assert research_agent.last_details["source_errors"] == [
        "wikipedia: Wikipedia request failed (URLError)"]
    assert "no usable results" in research_agent.last_details["report"]


def test_report_validator_accepts_citation_after_sentence_punctuation():
    search_url = "https://example.org/search"
    wiki_url = "https://en.wikipedia.org/wiki/example"
    report = _long_cited_report(search_url, wiki_url)
    report = report.replace(f" [{search_url}].", f". [{search_url}]")
    report = report.replace(f" [{wiki_url}].", f". [{wiki_url}]")
    assert set(agent.validate_report(report, [search_url, wiki_url])) == {search_url, wiki_url}


def test_agent_retries_model_generated_report_until_validation_passes():
    search_url = "https://example.org/vector-search"
    wiki_url = "https://en.wikipedia.org/wiki/Vector_search"
    valid_report = _long_cited_report(search_url, wiki_url, "UNIT-TEST-ID")

    class RevisionModel:
        def __init__(self):
            self.prompts = []

        def invoke(self, messages):
            self.prompts.append(messages)
            if len(self.prompts) == 1:
                short_report = (f"Student number: UNIT-TEST-ID.\n\n- A short cited fact [{search_url}]."
                                f"\n\nSources\n{search_url}\n{wiki_url}")
                return AIMessage(content=short_report)
            return AIMessage(content=valid_report)

    model = RevisionModel()
    research_agent = agent.ResearchAgent(llm=model)
    result = research_agent._revise_report(
        "Research vector database approaches.",
        [{"tool": "serpapi_search", "input": {"query": "vector databases"}}],
        [json.dumps([
            {"title": "Search evidence", "link": search_url,
             "snippet": agent.URL_RE.sub("", valid_report.split("\n\nSources", 1)[0])},
            {"title": "Wikipedia evidence", "link": wiki_url,
             "snippet": agent.URL_RE.sub("", valid_report.split("\n\nSources", 1)[0])},
        ])],
        [search_url, wiki_url],
        "UNIT-TEST-ID",
        "Model response was shorter than required",
    )

    assert result == valid_report
    assert len(model.prompts) == 2
    assert "Student number: UNIT-TEST-ID." in model.prompts[0][-1].content
    assert "Student number: UNIT-TEST-ID." in model.prompts[1][-1].content
    assert "Research report is shorter than the required 100 words" in model.prompts[1][-1].content
    assert search_url in model.prompts[1][-1].content
    assert "claims_supported" in model.prompts[1][-1].content
    assert "Wikipedia evidence" in model.prompts[1][-1].content
    assert len(agent.validate_report(result, [search_url, wiki_url])) >= 2


def test_agent_limits_report_revisions_to_two_attempts():
    search_url = "https://example.org/vector-search"
    wiki_url = "https://en.wikipedia.org/wiki/Vector_search"
    short_report = (f"- A short fact [{search_url}]\n\nSources\n{search_url}\n{wiki_url}")

    class AlwaysShortModel:
        def __init__(self):
            self.prompts = []

        def invoke(self, messages):
            self.prompts.append(messages)
            return AIMessage(content=short_report)

    model = AlwaysShortModel()
    research_agent = agent.ResearchAgent(llm=model)
    evidence = json.dumps([
        {"title": "Search", "link": search_url, "snippet": "Vector search compares embeddings."},
        {"title": "Wikipedia", "link": wiki_url, "snippet": "Vector search compares embeddings."},
    ])
    with pytest.raises(ValueError, match="shorter than the required 100 words"):
        research_agent._revise_report(
            "Research vector search.",
            [{"tool": "serpapi_search", "input": {"query": "vector search"}}],
            [evidence], [search_url, wiki_url], None,
            "Research report is shorter than the required 100 words",
        )
    assert len(model.prompts) == 2
    assert agent.MAX_REPORT_REVISIONS == 2


@pytest.mark.parametrize("trace_name", ["r1.json", "r2.json", "r3.json"])
def test_submission_research_trace_has_student_number_and_valid_schema(trace_name):
    import run_g07

    path = Path(__file__).resolve().parents[1] / "traces" / trace_name
    trace_file = json.loads(path.read_text(encoding="utf-8"))
    assert {"run_id", "task", "student_number", "report", "sources", "trace"} <= trace_file.keys()
    assert isinstance(trace_file["student_number"], str) and trace_file["student_number"]
    assert trace_file["report"].startswith(f"Student number: {trace_file['student_number']}.")
    assert len(trace_file["report"].split("\nSources", 1)[0].split()) >= 100
    assert len(trace_file["sources"]) >= 2
    assert all(urlparse(source).scheme == "https" and urlparse(source).netloc
               for source in trace_file["sources"])
    tools = [step["tool"] for step in trace_file["trace"]]
    assert "serpapi_search" in tools and "wikipedia" in tools
    assert len(tools) <= 6
    assert tools.count("serpapi_search") <= 2


def test_research_trace_writer_preserves_agent_payload(monkeypatch):
    import io
    import run_g07

    task_map = {"r1": "task one", "r2": "task two", "r3": "task three"}
    payloads = {}
    calls = []

    class FakeResearchAgent:
        def __init__(self, use_mcp=False):
            pass

        def run(self, task, student_number):
            calls.append((task, student_number))
            rid = next(key for key, value in task_map.items() if value == task)
            payload = {
                "run_id": f"run-{rid}", "task": task, "student_number": student_number,
                "report": f"Student number: {student_number}.\n\nMock report body.",
                "sources": ["https://example.org/a", "https://example.org/b"],
                "trace": [
                    {"step": 1, "tool": "serpapi_search", "input": {"query": task}},
                    {"step": 2, "tool": "wikipedia", "input": {"query": task}},
                ],
            }
            payloads[rid] = payload
            return payload

    written = {}

    class CapturedFile(io.StringIO):
        def __init__(self, path):
            super().__init__()
            self.path = path

        def __exit__(self, *args):
            written[self.path] = json.loads(self.getvalue())
            self.close()
            return False

    monkeypatch.setattr(run_g07, "REGISTER", "UNIT-TEST-ID")
    monkeypatch.setattr(run_g07, "TASKS", task_map)
    monkeypatch.setattr("src.agent.ResearchAgent", FakeResearchAgent)
    monkeypatch.setattr(run_g07, "open", lambda path, mode, encoding: CapturedFile(path), raising=False)

    run_g07.research()

    assert calls == [(task_map[rid], "UNIT-TEST-ID") for rid in task_map]
    for rid in task_map:
        assert written[f"traces/{rid}.json"] == payloads[rid]
