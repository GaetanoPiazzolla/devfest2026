"""Caricamento del dataset MultiHop-RAG, filtro dominio e chunking."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel

from src.config import (
    ALLOWED_CATEGORIES,
    CHUNK_TARGET_WORDS,
    DATASET_SEED,
    HANDWRITTEN_QUERIES_PATH,
    RAW_DIR,
)

class DocumentRecord(BaseModel):
    doc_id: str
    title: str
    author: str | None = None
    source: str
    published_at: str
    category: str
    url: str
    body: str


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    published_at: str
    category: str
    url: str
    index: int
    text: str
    embedding: list[float] | None = None


class EvidenceItem(BaseModel):
    title: str = ""
    author: str | None = None
    url: str
    source: str = ""
    category: str = ""
    published_at: str = ""
    fact: str


class QueryItem(BaseModel):
    query_id: str
    query: str
    answer: str
    question_type: str
    evidence_list: list[EvidenceItem] = []
    cypher_gold: str | None = None


def load_tech_business_corpus() -> list[DocumentRecord]:
    """I 253 articoli di tecnologia e business."""
    raw = json.loads((RAW_DIR / "corpus.json").read_text(encoding="utf-8"))
    kept = [item for item in raw if item.get("category") in ALLOWED_CATEGORIES]
    return [DocumentRecord(doc_id=f"doc_{i:03d}", **item) for i, item in enumerate(kept)]


def chunk_text(text: str, max_words: int = CHUNK_TARGET_WORDS) -> list[str]:
    """Divide il testo in chunk da ~max_words parole tagliando solo a fine frase."""
    stripped = text.strip()
    if not stripped:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", stripped)
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        words = len(s.split())
        if current and current_words + words > max_words:
            chunks.append(" ".join(current))
            current = [s]
            current_words = words
        else:
            current.append(s)
            current_words += words

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_corpus(
    docs: Iterable[DocumentRecord],
    max_words: int = CHUNK_TARGET_WORDS,
) -> list[ChunkRecord]:
    """Trasforma una lista di articoli in ChunkRecord senza sovrapposizione."""
    chunks: list[ChunkRecord] = []
    for doc in docs:
        for idx, text in enumerate(chunk_text(doc.body, max_words=max_words)):
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc.doc_id}_c{idx:03d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source=doc.source,
                    published_at=doc.published_at,
                    category=doc.category,
                    url=doc.url,
                    index=idx,
                    text=text,
                )
            )
    return chunks


def _to_query_items(raw_items: list[dict], prefix: str) -> list[QueryItem]:
    items: list[QueryItem] = []
    for idx, q in enumerate(raw_items):
        ev = [EvidenceItem(**e) for e in q.get("evidence_list", [])]
        items.append(
            QueryItem(
                query_id=q.get("query_id") or f"{prefix}_{idx:04d}",
                query=q["query"],
                answer=q["answer"],
                question_type=q["question_type"],
                evidence_list=ev,
                cypher_gold=q.get("cypher_gold"),
            )
        )
    return items


def load_all_tech_business_queries(
    queries_path: Path = RAW_DIR / "queries.json",
) -> list[QueryItem]:
    """Carica le 1.381 domande i cui fatti appartengono tutti a tech/business."""
    raw = json.loads(queries_path.read_text(encoding="utf-8"))
    filtered = [
        q
        for q in raw
        if q.get("evidence_list")
        and all(e.get("category") in ALLOWED_CATEGORIES for e in q["evidence_list"])
    ]
    return _to_query_items(filtered, prefix="tb")


def load_dev_queries() -> list[QueryItem]:
    """Le 100 domande di prova."""
    raw = json.loads((RAW_DIR / "queries_dev.json").read_text(encoding="utf-8"))
    return _to_query_items(raw, prefix="dev")


def load_test_retrieval_queries(
    queries_path: Path = RAW_DIR / "queries.json",
    dev_path: Path = RAW_DIR / "queries_dev.json",
) -> list[QueryItem]:
    """Restituisce le 1.281 domande del benchmark di ricerca (escluse le 100 di prova)."""
    dev_texts = {q["query"] for q in json.loads(dev_path.read_text(encoding="utf-8"))}
    all_tb = load_all_tech_business_queries(queries_path)
    return [q for q in all_tb if q.query not in dev_texts]


def load_test_answer_queries(
    queries_path: Path = RAW_DIR / "queries.json",
    dev_path: Path = RAW_DIR / "queries_dev.json",
    per_type: int = 50,
    seed: int = DATASET_SEED,
) -> list[QueryItem]:
    """Campiona 200 domande (50 per tipo + 50 null_query) per il giro di risposta."""
    rng = random.Random(seed)
    test_tb = load_test_retrieval_queries(queries_path, dev_path)
    selected: list[QueryItem] = []

    for qtype in ("inference_query", "comparison_query", "temporal_query"):
        pool = [q for q in test_tb if q.question_type == qtype]
        selected.extend(rng.sample(pool, min(per_type, len(pool))))

    null_pool = load_null_queries(queries_path)
    selected.extend(rng.sample(null_pool, min(per_type, len(null_pool))))
    return selected


def load_null_queries(queries_path: Path = RAW_DIR / "queries.json") -> list[QueryItem]:
    """Le null_query non hanno articoli associati: non si filtrano per area."""
    raw = json.loads(queries_path.read_text(encoding="utf-8"))
    return _to_query_items(
        [q for q in raw if q.get("question_type") == "null_query"], prefix="null"
    )


def load_handwritten_queries(*question_types: str) -> list[QueryItem]:
    """Domande scritte a mano (casi 0, 3 e 4), tutte o solo dei tipi indicati."""
    raw = json.loads(HANDWRITTEN_QUERIES_PATH.read_text(encoding="utf-8"))
    items = _to_query_items(raw, prefix="hw")
    return [q for q in items if not question_types or q.question_type in question_types]


def known_sources() -> list[str]:
    return sorted({d.source for d in load_tech_business_corpus()})


def all_benchmark_query_texts() -> list[str]:
    """Tutte le domande usate da benchmark e demo, per precalcolarne vettori e testate."""
    queries = (
        load_dev_queries()
        + load_handwritten_queries()
        + load_all_tech_business_queries()
        + load_test_answer_queries()
    )
    return list(dict.fromkeys(q.query for q in queries))
