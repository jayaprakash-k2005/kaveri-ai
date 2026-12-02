"""Answers from policy documents with citations (Midstone 6, capstone P4).

ingest -> chunk -> HuggingFace embeddings -> FAISS -> grounded answer.

    python -m src.rag build          # (re)build indexes/faiss.index from data/docs
    python -m src.rag ask "How many days of sick leave do I get?"
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from src.llm_client import LLMClient
try:
    from src.sql_assistant import parse_json
except ImportError:
    def parse_json(value: str):
        """Parse a JSON object, tolerating a surrounding Markdown code fence."""
        value = value.strip()
        if value.startswith("```"):
            value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
        return json.loads(value)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "data", "docs")
INDEX_DIR = os.path.join(ROOT, "indexes")
PROMPT = os.path.join(ROOT, "prompts", "grounded_answer.md")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_CHARS = 600
OVERLAP = 100
TOP_K = 6
MIN_SCORE = 0.15          # below this nothing retrieved is about the question


@dataclass
class Chunk:
    source: str
    page: int
    text: str


# ── ingest and chunk ──

def read_documents(folder: str = DOCS_DIR) -> list[tuple[str, int, str]]:
    """(file name, page, text) for every page of every document."""
    from pypdf import PdfReader
    pages = []
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Document folder not found: {folder}")
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        suffix = os.path.splitext(name)[1].lower()
        if not os.path.isfile(path):
            continue
        if suffix == ".pdf":
            for number, page in enumerate(PdfReader(path).pages, 1):
                pages.append((name, number, page.extract_text() or ""))
        elif suffix in (".md", ".txt"):
            with open(path, encoding="utf-8") as f:
                pages.append((name, 1, f.read()))
    return pages


def chunk(pages) -> list[Chunk]:
    """Split on paragraphs, then pack paragraphs into ~CHUNK_CHARS pieces with a
    little overlap, so a fact is never cut off from its heading."""
    chunks = []
    for source, page, text in pages:
        title = source.rsplit(".", 1)[0].replace("_", " ")
        prefix = f"[{title}] "
        limit = max(100, CHUNK_CHARS - len(prefix))
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#+ |\d+\. [A-Z])", text) if p.strip()]
        current = ""
        for original in paras:
            para = original
            while para:
                room = limit - len(current) - (2 if current else 0)
                if room <= 0:
                    chunks.append(Chunk(source, page, prefix + current))
                    current = current[-OVERLAP:]
                    room = max(1, limit - len(current) - 1)
                if len(para) > room:
                    cut = max(para.rfind(" ", 0, room + 1), para.rfind(". ", 0, room + 1))
                    if cut < room // 2:
                        cut = room
                    part = para[:cut].strip()
                    current = f"{current}\n{part}".strip() if current else part
                    para = para[max(0, cut - OVERLAP):].strip()
                    if current:
                        chunks.append(Chunk(source, page, prefix + current))
                        current = current[-OVERLAP:]
                else:
                    current = f"{current}\n\n{para}".strip() if current else para
                    para = ""
        if current:
            chunks.append(Chunk(source, page, prefix + current))
    return chunks


# ── embed and index ──

@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(embedder().encode(texts, normalize_embeddings=True), dtype="float32")


def build(folder: str = DOCS_DIR) -> int:
    import faiss
    chunks = chunk(read_documents(folder))
    if not chunks:
        raise ValueError(f"No text could be extracted from documents in {folder}")
    vectors = embed([c.text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f)
    load.cache_clear()
    return len(chunks)


@lru_cache(maxsize=1)
def load():
    import faiss
    path = os.path.join(INDEX_DIR, "faiss.index")
    chunks_path = os.path.join(INDEX_DIR, "chunks.json")
    if not os.path.exists(path) or not os.path.exists(chunks_path):
        build()
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [Chunk(**c) for c in json.load(f)]
    current = chunk(read_documents())
    if [asdict(c) for c in chunks] != [asdict(c) for c in current]:
        build()
        with open(chunks_path, encoding="utf-8") as f:
            chunks = [Chunk(**c) for c in json.load(f)]
    return faiss.read_index(path), chunks


def retrieve(question: str, k: int = TOP_K) -> list[tuple[float, Chunk]]:
    index, chunks = load()
    if not chunks or k <= 0:
        return []
    scores, ids = index.search(embed([question]), min(k, len(chunks)))
    return [(float(s), chunks[i]) for s, i in zip(scores[0], ids[0]) if i >= 0 and s >= MIN_SCORE]


def sources() -> set[str]:
    return {c.source for c in load()[1]}


# ── grounded answer ──

REFUSAL = {"answer": "That information is not in the Kaveri Exports documents.",
           "citations": [], "answer_days": None, "refused": True}


class DocAssistant:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()
        with open(PROMPT, encoding="utf-8") as f:
            self.system = f.read()

    def query(self, question: str, k: int = TOP_K) -> dict:
        hits = retrieve(question, k)
        if not hits or hits[0][0] < MIN_SCORE:
            return dict(REFUSAL, retrieved=[])
        context = "\n\n---\n\n".join(
            f"Source: {c.source} (page {c.page})\n{c.text}" for _score, c in hits)
        reply = self.client.chat([
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"Document extracts:\n{context}\n\nQuestion: {question}"}],
            stream=False)
        out = parse_json(reply.content)
        if not isinstance(out, dict):
            return dict(REFUSAL, retrieved=sorted({c.source for _s, c in hits}))
        retrieved = {c.source for _s, c in hits}
        cited = [os.path.basename(str(c)) for c in out.get("citations") or []]
        cited = [c for c in dict.fromkeys(cited) if c in retrieved]     # never cite what we did not read
        refused = bool(out.get("refused")) or not cited
        if refused:
            return dict(REFUSAL, retrieved=sorted(retrieved))
        days = out.get("answer_days")
        try:
            days = int(days) if days is not None else None
        except (TypeError, ValueError):
            days = None
        return {"answer": str(out.get("answer", "")), "citations": cited, "answer_days": days,
                "refused": False, "retrieved": sorted(retrieved)}


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        print(f"indexed {build()} chunks")
    elif sys.argv[1:2] == ["ask"]:
        print(json.dumps(DocAssistant().query(" ".join(sys.argv[2:])), indent=2))
