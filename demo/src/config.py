"""Configurazione centralizzata della demo (parametri congelabili e costanti)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import neo4j
from dotenv import load_dotenv

DEMO_DIR = Path(__file__).resolve().parent.parent
load_dotenv(DEMO_DIR / ".env")

# SOURCE_FILTER=0: niente filtro per testata (self-querying), risultati in "no_source_filter"
SOURCE_FILTER: bool = os.getenv("SOURCE_FILTER", "1") != "0"

DATA_DIR = DEMO_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
SCHEMA_BASE_PATH = DATA_DIR / "schema_base.json"
SCHEMA_PATH = DATA_DIR / "schema.json"

EVALS_DIR = DEMO_DIR / "evals"
HANDWRITTEN_QUERIES_PATH = DATA_DIR / "queries_handwritten.json"
RESULTS_DIR = EVALS_DIR / ("" if SOURCE_FILTER else "no_source_filter")

CHUNKS_CACHE_PATH = CACHE_DIR / "chunks.json"
EXTRACTIONS_CACHE_PATH = CACHE_DIR / "extractions.jsonl"
ENTITY_VECTORS_CACHE_PATH = CACHE_DIR / "entity_vectors.npz"
ENTITY_RESOLUTION_CACHE_PATH = CACHE_DIR / "entity_resolution.json"
RELATION_VECTORS_CACHE_PATH = CACHE_DIR / "relation_vectors.npz"
QUERY_CACHE_PATH = CACHE_DIR / "queries.json"
BUILD_COST_CACHE_PATH = CACHE_DIR / "build_cost.json"
OFFLINE_CACHE_PATH = CACHE_DIR / "offline_responses.json"

# I 5 parametri regolabili
TOP_K: int = 5
RERANK_CANDIDATES: int = 30
GRAPH_TOP_K: int = 8
GRAPH_MAX_HOPS: int = 2
# Strade / Somiglianza / Penalità: sulle domande di prova Strade e Penalità peggiorano la ricerca
GRAPH_SCORE_WEIGHTS: tuple[float, float, float] = (0.0, 1.0, 0.0)

# Scelte fisse
MAX_CHUNKS_PER_ARTICLE: int = 2
CHUNK_TARGET_WORDS: int = 200
UNFILTERED_GRAPH_MAX_CHUNKS: int = 30
# "preserve_seeds" (default) o "unified" (classifica unica sul voto del grafo)
GRAPH_RANKING_MODE: str = os.getenv("GRAPH_RANKING_MODE", "preserve_seeds")
GRAPH_EXPANSION_CANDIDATES: int = 120
# Sistemi 6 e 7: valori di default di HippoRAG 2, non regolati sulle nostre domande
PAGERANK_TOP_FACTS: int = 5
PAGERANK_PASSAGE_WEIGHT: float = 0.05
PAGERANK_DAMPING: float = 0.5

# Unione dei doppioni: soglia e vicini per la generazione dei candidati (alta recall,
# la precisione la dà il giudizio dell'LLM)
ER_CANDIDATE_MIN_COSINE: float = 0.80
ER_CANDIDATE_TOP_K: int = 5

# Modelli e database
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_LLM_MODEL: str = os.getenv("GEMINI_LLM_MODEL", "gemini-3.8-flash")
GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIM: int = 768
# Estrazione e classificazione: ragionamento al minimo ammesso da gemini-3.8-flash
BULK_THINKING_LEVEL: str = "LOW"
LLM_CONCURRENCY: int = 8
RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "graphrag2026")
NEO4J_FULLTEXT_INDEX: str = "chunk_fulltext"

# Prezzi USD per milione di token (14 novembre 2026)
LLM_INPUT_COST_PER_M: float = 0.75
LLM_OUTPUT_COST_PER_M: float = 3.75
EMBEDDING_COST_PER_M: float = 0.20

ALLOWED_CATEGORIES: frozenset[str] = frozenset({"technology", "business"})
DATASET_SEED: int = 42


def tunable_snapshot() -> dict[str, object]:
    """Valori in uso, salvati accanto ai risultati per renderli riproducibili."""
    return {
        "SOURCE_FILTER": SOURCE_FILTER,
        "TOP_K": TOP_K,
        "RERANK_CANDIDATES": RERANK_CANDIDATES,
        "GRAPH_TOP_K": GRAPH_TOP_K,
        "GRAPH_MAX_HOPS": GRAPH_MAX_HOPS,
        "GRAPH_SCORE_WEIGHTS": list(GRAPH_SCORE_WEIGHTS),
        "GRAPH_RANKING_MODE": GRAPH_RANKING_MODE,
        "MAX_CHUNKS_PER_ARTICLE": MAX_CHUNKS_PER_ARTICLE,
        "PAGERANK": [PAGERANK_TOP_FACTS, PAGERANK_PASSAGE_WEIGHT, PAGERANK_DAMPING],
        "GEMINI_LLM_MODEL": GEMINI_LLM_MODEL,
        "GEMINI_EMBEDDING_MODEL": GEMINI_EMBEDDING_MODEL,
        "RERANKER_MODEL": RERANKER_MODEL,
    }


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, data: Any, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")


def load_schema() -> dict[str, Any]:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Manca {SCHEMA_PATH}: esegui prima make schema.")
    schema = read_json(SCHEMA_PATH)
    # I nomi dei tipi finiscono interpolati nel Cypher
    for key in ("entity_types", "relation_types"):
        bad = [t["name"] for t in schema[key] if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t["name"])]
        if bad:
            raise ValueError(f"Nomi non validi in {key}: {bad}")
    return schema


def neo4j_driver() -> neo4j.Driver:
    return neo4j.GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
