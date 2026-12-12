"""Server MCP con i tre strumenti per interrogare il Knowledge Graph (FastMCP 4.x)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any

from fastmcp import FastMCP
from pydantic import BaseModel, Field

from src.retrievers import (
    BaseSystemRetriever,
    RetrievalContext,
    RetrievedChunk,
    answer_from_chunks,
    build_all_systems,
    pack_answer,
    text2cypher,
)


class GraphRAGResponse(BaseModel):
    answer: str = Field(description="Risposta sintetizzata con citazioni [n], oppure INSUFFICIENT_CONTEXT.")
    latency_ms: float = Field(description="Latenza totale di retrieval e generazione in millisecondi.")
    input_tokens: int = Field(description="Token in ingresso inviati all'LLM.")
    output_tokens: int = Field(description="Token generati dall'LLM.")
    mentioned_sources: list[str] = Field(description="Testate riconosciute nella domanda e usate come filtro.")
    chunks: list[RetrievedChunk] = Field(
        description="Gli 8 chunk recuperati (5 dal RAG ottimizzato + 3 dal PageRank) con hop_paths nel grafo."
    )


class Text2CypherResponse(BaseModel):
    answer: str = Field(description="Risposta in linguaggio naturale calcolata sulle righe estratte da Neo4j.")
    cypher_query: str = Field(description="Query Cypher di sola lettura generata ed eseguita su Neo4j.")
    rows: list[dict[str, Any]] = Field(description="Righe restituite dall'esecuzione della query Cypher.")
    latency_ms: float = Field(description="Latenza totale in millisecondi.")


mcp = FastMCP(
    name="devfest-2026-graphrag",
    instructions=(
        "Strumenti per interrogare il Knowledge Graph di notizie tech/business su Neo4j. "
        "Usa get_graph_schema per ispezionare nodi e relazioni, search_graphrag per "
        "domande su fatti sparsi, confronti o catene multi-hop, e search_text2cypher per "
        "domande di conteggio, aggregazione o incrocio sull'intero grafo."
    ),
)


@lru_cache(maxsize=1)
def _pipeline() -> tuple[RetrievalContext, BaseSystemRetriever]:
    ctx = RetrievalContext()
    return ctx, build_all_systems(ctx)["graphrag_pagerank_ottimizzato"]


@mcp.tool
def get_graph_schema() -> str:
    """Restituisce lo schema testuale del Knowledge Graph: etichette dei nodi, tipi di relazione con direzione ed entità principali."""
    return _pipeline()[0].schema_description


@mcp.tool
def search_graphrag(
    query: Annotated[
        str,
        Field(
            min_length=1,
            description="Domanda in linguaggio naturale su fatti specifici, fatti sparsi tra articoli, confronti tra testate o catene multi-hop.",
        ),
    ],
) -> GraphRAGResponse:
    """Cerca nei testi e nel grafo (GraphRAG con PageRank + RAG ottimizzato, 8 chunk) e risponde citando le fonti [n]. Per fatti sparsi, confronti e catene. Output: answer, chunks (con title, source, url, text, score, from_graph, hop_paths), mentioned_sources, input_tokens, output_tokens, latency_ms."""
    out = _pipeline()[1].retrieve(query)
    return GraphRAGResponse(**pack_answer(out, answer_from_chunks(query, out.chunks)))


@mcp.tool
def search_text2cypher(
    question: Annotated[
        str,
        Field(
            min_length=1,
            description="Domanda globale di conteggio, classifica, aggregazione o incrocio strutturato sull'intero Knowledge Graph.",
        ),
    ],
) -> Text2CypherResponse:
    """Traduce una domanda di conteggio o incrocio in una query Cypher di sola lettura su Neo4j e sintetizza la risposta. Output: answer, cypher_query, rows, latency_ms."""
    res = text2cypher(_pipeline()[0], question)
    return Text2CypherResponse(
        answer=res.answer,
        cypher_query=res.cypher_query or "",
        rows=res.cypher_rows or [],
        latency_ms=res.latency_ms,
    )


if __name__ == "__main__":
    _pipeline()
    mcp.run(transport="http", host="127.0.0.1", port=8765)
