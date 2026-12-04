"""Expose the Midstone 6 FAISS index as a LangChain retriever and RAG chain (Midstone 7, P4).
"""
from __future__ import annotations

import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from src import rag
from src.lc import chat_model
from src.sql_assistant import parse_json   # midstone 5


class PolicyRetriever(BaseRetriever):
    k: int = rag.TOP_K
    min_score: float = rag.MIN_SCORE

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        documents = []
        for score, chunk in rag.retrieve(query, self.k):
            if score < self.min_score:
                continue
            documents.append(Document(
                page_content=chunk.text,
                metadata={"source": chunk.source, "page": chunk.page, "score": float(score)},
            ))
        return documents


def _format(docs: list[Document]) -> str:
    return "\n\n".join(f"<extract source=\"{d.metadata['source']}\" page=\"{d.metadata['page']}\">\n"
                       f"{d.page_content}\n</extract>" for d in docs)


def _supported_days(question: str, answer: str, docs: list[Document], cited: list[str]):
    """Return a day count only when the answer and cited extract both state it."""
    if not re.search(r"\bdays?\b", question, flags=re.I):
        return None
    question_lower = question.lower()
    topics = ("sick leave", "annual leave", "maternity leave", "paternity leave",
              "parental leave", "public holiday", "carry forward")
    topic = next((value for value in topics if value in question_lower), None)

    def day_count_pattern(value: str) -> re.Pattern:
        """Match both '12 days of paid sick leave' and '12 paid sick leave days'."""
        patterns = [rf"\b{value}\s+(?:(?:paid|working)\s+)?days?\b"]
        relevant_topics = (topic,) if topic else topics
        patterns.extend(
            rf"\b{value}\s+(?:(?:paid|working)\s+)?{re.escape(leave_type)}\s+days?\b"
            for leave_type in relevant_topics
        )
        return re.compile("(?:" + "|".join(patterns) + ")", flags=re.I)

    candidates = list(dict.fromkeys(
        int(value) for value in re.findall(r"\b(\d{1,3})\b", answer)
        if day_count_pattern(value).search(answer)
    ))
    if not candidates:
        return None
    cited_docs = [doc for doc in docs if doc.metadata["source"] in cited]
    for count in candidates:
        count_pattern = day_count_pattern(str(count))
        for doc in cited_docs:
            text = re.sub(r"\s+", " ", doc.page_content)
            sentences = re.split(r"(?<=[.!?])\s+", text)
            if any(count_pattern.search(sentence) and
                   (topic is None or topic in sentence.lower()) for sentence in sentences):
                return count
    return None


def rag_chain(llm=None):
    """question -> retriever -> grounded prompt -> model -> P4 JSON."""
    with open(rag.PROMPT, encoding="utf-8") as f:
        system = f.read()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system}"),
        ("human", "Document extracts:\n{context}\n\nQuestion: {question}")])
    model = prompt | (llm or chat_model()) | StrOutputParser()
    retriever = PolicyRetriever()

    def run(question: str) -> dict:
        docs = retriever.invoke(question)
        if not docs:
            return dict(rag.REFUSAL)
        out = parse_json(model.invoke({"system": system, "context": _format(docs), "question": question}))
        if not isinstance(out, dict):
            return dict(rag.REFUSAL)
        read = {d.metadata["source"] for d in docs}
        cited = [str(c).replace("\\", "/").rsplit("/", 1)[-1]
                 for c in dict.fromkeys(out.get("citations") or []) if isinstance(c, str)]
        cited = [c for c in dict.fromkeys(cited) if c in read]
        answer = str(out.get("answer", "")).strip()
        if out.get("refused") or not cited or not answer:
            return dict(rag.REFUSAL)
        days = _supported_days(question, answer, docs, cited)
        return {"answer": answer, "citations": cited,
                "answer_days": days, "refused": False}

    return run
