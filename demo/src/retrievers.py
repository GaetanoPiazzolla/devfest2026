"""I sette sistemi di ricerca a confronto, Text2Cypher e generazione delle risposte."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from functools import cached_property
from typing import Any

import neo4j
import numpy as np
from pydantic import BaseModel

from src.config import (
    GRAPH_EXPANSION_CANDIDATES,
    GRAPH_MAX_HOPS,
    GRAPH_RANKING_MODE,
    GRAPH_SCORE_WEIGHTS,
    GRAPH_TOP_K,
    MAX_CHUNKS_PER_ARTICLE,
    NEO4J_FULLTEXT_INDEX,
    PAGERANK_DAMPING,
    PAGERANK_PASSAGE_WEIGHT,
    PAGERANK_TOP_FACTS,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    SOURCE_FILTER,
    TOP_K,
    UNFILTERED_GRAPH_MAX_CHUNKS,
    load_schema,
    neo4j_driver,
)
from src.llm import generate, llm_cost_usd, usage_tokens
from src.queries import QueryCache

_CHUNK_FIELDS = "{ .id, .doc_id, .title, .source, .url, .text }"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    url: str
    text: str
    score: float = 0.0
    hop_paths: list[str] = []
    from_graph: bool = False


class RetrievalOutput(BaseModel):
    system_name: str
    query: str
    mentioned_sources: list[str]
    chunks: list[RetrievedChunk]
    latency_ms: float


class GraphCandidate(BaseModel):
    chunk: RetrievedChunk
    seed_entities: set[str]
    cosine_sim: float
    bridge_doc_freq: int
    hop_paths: list[str]


class GeneratedAnswer(BaseModel):
    answer: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cypher_query: str | None = None
    cypher_rows: list[dict[str, Any]] | None = None


# ---------------------------------------------------------------------------
# Funzioni pure (testate offline)
# ---------------------------------------------------------------------------


def lucene_query(text: str) -> str:
    """Solo parole, in minuscolo: niente operatori Lucene (AND/OR/NOT, :, ", ...)."""
    return " ".join(re.findall(r"\w+", text.lower()))


def apply_per_article_limit(
    chunks: list[RetrievedChunk],
    top_k: int,
    max_per_article: int = MAX_CHUNKS_PER_ARTICLE,
    kept: list[RetrievedChunk] | None = None,
) -> list[RetrievedChunk]:
    """Ordine dato, senza doppioni, max N chunk per articolo; i `kept` restano in testa e contano nel limite."""
    selected: list[RetrievedChunk] = list(kept or [])
    per_doc: dict[str, int] = defaultdict(int)
    seen: set[str] = {c.chunk_id for c in selected}
    for c in selected:
        per_doc[c.doc_id] += 1
    for c in chunks:
        if len(selected) >= top_k:
            break
        if c.chunk_id in seen or per_doc[c.doc_id] >= max_per_article:
            continue
        selected.append(c)
        seen.add(c.chunk_id)
        per_doc[c.doc_id] += 1
    return selected


Weights = tuple[float, float, float]


def graph_vote(paths: float, similarity: float, penalty: float, weights: Weights = GRAPH_SCORE_WEIGHTS) -> float:
    """Voto = Strade + Somiglianza - Penalità, ognuna con il suo peso."""
    w_paths, w_sim, w_hub = weights
    return w_paths * paths + w_sim * similarity - w_hub * penalty


def score_graph_candidates(
    candidates: list[GraphCandidate], total_docs: int, weights: Weights = GRAPH_SCORE_WEIGHTS
) -> list[RetrievedChunk]:
    """Ordina per voto i chunk raggiunti attraverso il grafo."""
    max_paths = max((len(c.seed_entities) for c in candidates), default=1)
    scored = [
        c.chunk.model_copy(
            update={
                "score": graph_vote(
                    paths=len(c.seed_entities) / max_paths,
                    similarity=max(0.0, min(1.0, c.cosine_sim)),
                    penalty=min(1.0, c.bridge_doc_freq / total_docs),
                    weights=weights,
                ),
                "hop_paths": c.hop_paths,
                "from_graph": True,
            }
        )
        for c in candidates
    ]
    return sorted(scored, key=lambda c: (-c.score, c.chunk_id))


def combine_seed_and_graph_chunks(
    seeds: list[RetrievedChunk], graph_chunks: list[RetrievedChunk], mode: str = GRAPH_RANKING_MODE
) -> list[RetrievedChunk]:
    """Seed tutti in testa e grafo a riempire (default) oppure classifica unica sul voto."""
    if mode == "unified":
        pool = sorted(seeds + graph_chunks, key=lambda c: (-c.score, c.chunk_id))
        return apply_per_article_limit(pool, GRAPH_TOP_K)
    # Il limite per articolo non toglie mai un seed già trovato
    return apply_per_article_limit(graph_chunks, GRAPH_TOP_K, kept=seeds)


def min_max(values: np.ndarray) -> np.ndarray:
    """Porta i valori tra 0 e 1; se sono tutti uguali valgono 1."""
    lo, hi = float(values.min()), float(values.max())
    return (values - lo) / (hi - lo) if hi > lo else np.ones_like(values)


def personalized_pagerank(
    targets: np.ndarray,
    origins: np.ndarray,
    weights: np.ndarray,
    reset: np.ndarray,
    damping: float = PAGERANK_DAMPING,
    iterations: int = 50,
) -> np.ndarray:
    """Punteggio di ogni nodo: a ogni passo si segue un arco (probabilità `damping`) o si riparte dai nodi di `reset`."""
    n = len(reset)
    reset = reset / reset.sum()
    out_weight = np.bincount(origins, weights=weights, minlength=n)
    step = weights / out_weight[origins]
    score = reset.copy()
    for _ in range(iterations):
        moved = np.bincount(targets, weights=step * score[origins], minlength=n)
        # Un nodo senza archi riparte dai nodi di partenza
        score = (1 - damping) * reset + damping * (moved + score[out_weight == 0].sum() * reset)
    return score


# ---------------------------------------------------------------------------
# Contesto condiviso
# ---------------------------------------------------------------------------


class PageRankIndex:
    """Grafo in memoria dei sistemi 6 e 7: entità e chunk sono nodi, relazioni e citazioni sono archi."""

    def __init__(self, driver: neo4j.Driver) -> None:
        chunks = driver.execute_query(
            "MATCH (c:Chunk) RETURN c.id AS id, c.source AS source, c.embedding AS emb ORDER BY id"
        ).records
        mentions = driver.execute_query(
            "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) RETURN c.id AS chunk, e.id AS entity"
        ).records
        facts = driver.execute_query(
            """
            MATCH (a:Entity)-[r]->(b:Entity) WHERE r.embedding IS NOT NULL
            RETURN a.id AS src, b.id AS tgt, a.name + " —" + type(r) + "→ " + b.name AS label,
                   size(r.chunk_ids) AS support, r.embedding AS emb
            ORDER BY src, tgt, label
            """
        ).records
        if not facts:
            raise RuntimeError("Mancano i vettori delle relazioni: esegui `make relation-vectors load-cache`.")

        entity_ids = sorted({m["entity"] for m in mentions} | {f[k] for f in facts for k in ("src", "tgt")})
        entity_at = {e: i for i, e in enumerate(entity_ids)}
        self.n_entities = len(entity_ids)
        self.chunk_ids: list[str] = [c["id"] for c in chunks]
        chunk_at = {c: self.n_entities + i for i, c in enumerate(self.chunk_ids)}
        self.chunk_sources = np.array([c["source"] for c in chunks])
        self.chunk_vectors = self._unit([c["emb"] for c in chunks])
        self.fact_vectors = self._unit([f["emb"] for f in facts])
        self.fact_labels: list[str] = [f["label"] for f in facts]
        self.fact_entities = np.array([[entity_at[f["src"]], entity_at[f["tgt"]]] for f in facts])

        mention_pairs = np.array([[chunk_at[m["chunk"]], entity_at[m["entity"]]] for m in mentions])
        self.entity_chunks = np.bincount(mention_pairs[:, 1], minlength=self.n_entities)
        self.chunk_entities: dict[int, set[int]] = defaultdict(set)
        for chunk, entity in mention_pairs:
            self.chunk_entities[int(chunk) - self.n_entities].add(int(entity))
        # Archi nei due versi: una citazione pesa 1, una relazione quanti chunk la sostengono
        a = np.concatenate([mention_pairs[:, 0], self.fact_entities[:, 0]])
        b = np.concatenate([mention_pairs[:, 1], self.fact_entities[:, 1]])
        w = np.concatenate([np.ones(len(mention_pairs)), [float(f["support"]) for f in facts]])
        self.targets, self.origins, self.weights = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([w, w])

    @staticmethod
    def _unit(vectors: list[list[float]]) -> np.ndarray:
        m = np.asarray(vectors, dtype=np.float32)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)

    def rank(self, qvec: list[float], sources: list[str], k: int) -> list[dict[str, Any]]:
        """I k chunk con il punteggio più alto, con i fatti del grafo che li hanno portati su."""
        q = np.asarray(qvec, dtype=np.float32)
        q /= np.linalg.norm(q)
        allowed = np.isin(self.chunk_sources, sources) if sources else np.ones(len(self.chunk_ids), dtype=bool)
        if not allowed.any():
            return []
        # 1. I fatti del grafo più simili alla domanda
        fact_scores = min_max(self.fact_vectors @ q)
        top_facts = np.argsort(-fact_scores)[:PAGERANK_TOP_FACTS]
        # 2. Le loro entità sono i punti di partenza: pesano meno se citate in tanti chunk
        votes: dict[int, list[float]] = defaultdict(list)
        for f in top_facts:
            for e in self.fact_entities[f]:
                votes[int(e)].append(fact_scores[f] / max(1, self.entity_chunks[e]))
        seeds = sorted(((float(np.mean(v)), e) for e, v in votes.items()), reverse=True)[:PAGERANK_TOP_FACTS]
        reset = np.zeros(self.n_entities + len(self.chunk_ids))
        for weight, e in seeds:
            reset[e] = weight
        # 3. Anche ogni chunk è un punto di partenza, in proporzione alla somiglianza con la domanda
        sims = self.chunk_vectors @ q
        reset[self.n_entities :][allowed] = min_max(sims[allowed]) * PAGERANK_PASSAGE_WEIGHT
        # 4. Il punteggio si propaga lungo gli archi
        scores = personalized_pagerank(self.targets, self.origins, self.weights, reset)[self.n_entities :]
        scores[~allowed] = -1.0
        by_similarity = set(np.argsort(-np.where(allowed, sims, -1.0))[:k].tolist())
        seed_entities = {e for _, e in seeds}
        return [
            {
                "chunk_id": self.chunk_ids[i],
                "score": float(scores[i]),
                "hop_paths": [
                    self.fact_labels[f]
                    for f in top_facts
                    if set(self.fact_entities[f].tolist()) & seed_entities & self.chunk_entities[i]
                ][:3],
                # Senza grafo questo chunk non sarebbe tra i primi k
                "from_graph": i not in by_similarity,
            }
            for i in np.argsort(-scores)[:k].tolist()
        ]



def _to_chunk(node: dict[str, Any], score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=node["id"], score=score, **{k: node[k] for k in node if k != "id"})


def load_reranker() -> Any:
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(RERANKER_MODEL)
    reranker.predict([("warm up", "warm up")])
    return reranker


class RetrievalContext:
    """Connessione a Neo4j, cache delle domande e reranker locale (caricato subito)."""

    def __init__(self) -> None:
        self.driver = neo4j_driver()
        rec = self.driver.execute_query(
            """
            MATCH (c:Chunk)
            RETURN collect(DISTINCT c.source) AS sources, count(DISTINCT c.doc_id) AS docs, count(c) AS chunks
            """
        ).records[0]
        if not rec["chunks"]:
            raise RuntimeError("Neo4j è vuoto: esegui `make load-cache`.")
        self.total_docs: int = rec["docs"]
        self.total_chunks: int = rec["chunks"]
        self.queries = QueryCache(rec["sources"])
        present = {r[0] for r in self.driver.execute_query("CALL db.relationshipTypes()").records}
        self.relation_types = "|".join(
            r["name"] for r in load_schema()["relation_types"] if r["name"] in present
        )
        self.reranker = load_reranker()

    @cached_property
    def pagerank_index(self) -> PageRankIndex:
        return PageRankIndex(self.driver)

    def close(self) -> None:
        self.queries.save()
        self.driver.close()

    def vector_search(self, qvec: list[float], sources: list[str], k: int) -> list[RetrievedChunk]:
        # Ricerca esatta: con 2.400 chunk costa poco e tratta allo stesso modo filtro e non filtro
        res = self.driver.execute_query(
            f"""
            MATCH (c:Chunk)
            WHERE size($sources) = 0 OR c.source IN $sources
            WITH c, vector.similarity.cosine(c.embedding, $qvec) AS score
            ORDER BY score DESC, c.id
            LIMIT $k
            RETURN c {_CHUNK_FIELDS} AS node, score
            """,
            sources=sources,
            qvec=qvec,
            k=k,
        )
        return [_to_chunk(r["node"], r["score"]) for r in res.records]

    def fulltext_search(self, query: str, sources: list[str], k: int) -> list[RetrievedChunk]:
        terms = lucene_query(query)
        if not terms:
            return []
        res = self.driver.execute_query(
            f"""
            MATCH (c:Chunk)
              SEARCH c IN (FULLTEXT INDEX {NEO4J_FULLTEXT_INDEX} FOR $terms LIMIT $fetch) SCORE AS score
            WHERE size($sources) = 0 OR c.source IN $sources
            RETURN c {_CHUNK_FIELDS} AS node, score
            ORDER BY score DESC, c.id
            LIMIT $k
            """,
            terms=terms,
            sources=sources,
            # Il filtro per testata agisce dopo il LIMIT interno: con il filtro si prende tutto
            fetch=self.total_chunks if sources else k,
            k=k,
        )
        return [_to_chunk(r["node"], r["score"]) for r in res.records]

    def cosine_of(self, chunk_ids: list[str], qvec: list[float]) -> dict[str, float]:
        res = self.driver.execute_query(
            """
            MATCH (c:Chunk) WHERE c.id IN $ids
            RETURN c.id AS id, vector.similarity.cosine(c.embedding, $qvec) AS sim
            """,
            ids=chunk_ids,
            qvec=qvec,
        )
        return {r["id"]: r["sim"] for r in res.records}

    @cached_property
    def schema_description(self) -> str:
        """Descrizione del grafo per Text2Cypher e per lo strumento MCP get_graph_schema."""
        schema = load_schema()
        top = self.driver.execute_query(
            "MATCH (e:Entity) RETURN e.name AS name, e.type AS type, e.doc_freq AS docs "
            "ORDER BY docs DESC LIMIT 20"
        ).records
        return "\n".join(
            [
                "Nodes:",
                "- (:Document {id, title, source, url, published_at, category})",
                "- (:Chunk {id, doc_id, title, source, url, published_at, text, index})",
                "- (:Entity {id, name, type, aliases, description, doc_freq}), always with one of: "
                + ", ".join(f":{e['name']}" for e in schema["entity_types"]),
                "",
                "Structural relationships:",
                "- (:Chunk)-[:FROM_DOCUMENT]->(:Document)",
                "- (:Chunk)-[:NEXT_CHUNK]->(:Chunk)",
                "- (:Chunk)-[:MENTIONS]->(:Entity)",
                "",
                "Domain relationships (:Entity)-[r]->(:Entity), with properties {fact, chunk_ids}:",
                *(f"- :{r['name']} — {r['description']}" for r in schema["relation_types"]),
                "",
                "Most cited entities (name, label, articles):",
                *(f"- {r['name']} (:{r['type']}, {r['docs']})" for r in top),
            ]
        )


# ---------------------------------------------------------------------------
# I 7 sistemi
# ---------------------------------------------------------------------------


class BaseSystemRetriever:
    system_name: str

    def __init__(self, ctx: RetrievalContext) -> None:
        self.ctx = ctx
        self._last: tuple[Any, list[RetrievedChunk], float] | None = None

    def retrieve(self, query: str) -> RetrievalOutput:
        t0 = time.perf_counter()
        sources = self.ctx.queries.detect_sources(query) if SOURCE_FILTER else []
        qvec = self.ctx.queries.embed(query)
        prepare_ms = (time.perf_counter() - t0) * 1000
        chunks, search_ms = self.timed_search(query, qvec, sources)
        return RetrievalOutput(
            system_name=self.system_name,
            query=query,
            mentioned_sources=sources,
            chunks=chunks,
            latency_ms=round(prepare_ms + search_ms, 1),
        )

    def timed_search(self, query: str, qvec: list[float], sources: list[str]) -> tuple[list[RetrievedChunk], float]:
        """Risultato e tempo della ricerca; l'ultima domanda resta in memoria per i sistemi costruiti sopra."""
        if self._last is None or self._last[0] != query:
            t0 = time.perf_counter()
            chunks = self.search(query, qvec, sources)
            self._last = (query, chunks, (time.perf_counter() - t0) * 1000)
        return self._last[1], self._last[2]

    def search(self, query: str, qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        raise NotImplementedError

    def more(self, qvec: list[float], sources: list[str], k: int) -> list[RetrievedChunk]:
        """L'ultima ricerca portata a k chunk, senza grafo."""
        raise NotImplementedError


class NaiveRAGRetriever(BaseSystemRetriever):
    """Sistema 1: solo somiglianza tra vettori, nessun limite per articolo."""

    system_name = "RAG base"

    def search(self, query: str, qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        return self.ctx.vector_search(qvec, sources, TOP_K)

    def more(self, qvec: list[float], sources: list[str], k: int) -> list[RetrievedChunk]:
        return self.ctx.vector_search(qvec, sources, k)


class OptimizedRAGRetriever(BaseSystemRetriever):
    """Sistema 2: vettori + parole chiave, cross-encoder, max 2 chunk per articolo."""

    system_name = "RAG ottimizzato"

    def search(self, query: str, qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        # Metà candidati per ricerca; l'ordine lo decide solo il reranker
        half = RERANK_CANDIDATES // 2
        found = self.ctx.vector_search(qvec, sources, half) + self.ctx.fulltext_search(query, sources, half)
        candidates = list({c.chunk_id: c for c in found}.values())
        self._reranked: list[RetrievedChunk] = []
        if not candidates:
            return []
        scores = self.ctx.reranker.predict([(query, c.text) for c in candidates])
        self._reranked = sorted(
            (c.model_copy(update={"score": float(s)}) for c, s in zip(candidates, scores)),
            key=lambda c: (-c.score, c.chunk_id),
        )
        return apply_per_article_limit(self._reranked, TOP_K)

    def more(self, qvec: list[float], sources: list[str], k: int) -> list[RetrievedChunk]:
        # Stessi candidati già riordinati: il reranker non gira due volte
        return apply_per_article_limit(self._reranked, k)


class _OnTopOf(BaseSystemRetriever):
    """Sistema costruito su un altro: tempo = ricerca di partenza + espansione nel grafo."""

    def __init__(self, ctx: RetrievalContext, base: BaseSystemRetriever, system_name: str) -> None:
        super().__init__(ctx)
        self.base = base
        self.system_name = system_name

    def timed_search(self, query: str, qvec: list[float], sources: list[str]) -> tuple[list[RetrievedChunk], float]:
        seeds, base_ms = self.base.timed_search(query, qvec, sources)
        t0 = time.perf_counter()
        chunks = self.expand(seeds, qvec, sources) if seeds else []
        return chunks, base_ms + (time.perf_counter() - t0) * 1000

    def expand(self, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        raise NotImplementedError


class SameBudgetRetriever(_OnTopOf):
    """Controllo senza grafo: la ricerca di partenza portata a GRAPH_TOP_K chunk."""

    def expand(self, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        return self.base.more(qvec, sources, GRAPH_TOP_K)


class UnfilteredGraphRetriever(_OnTopOf):
    """Sistema 3: tutti i vicini a un passo nel grafo, senza punteggio."""

    def expand(self, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        res = self.ctx.driver.execute_query(
            f"""
            MATCH (seed:Chunk)-[:MENTIONS]->(e:Entity)
            WHERE seed.id IN $seed_ids
            MATCH (e)-[*0..1]-(:Entity)<-[:MENTIONS]-(cand:Chunk)
            WHERE NOT cand.id IN $seed_ids
              AND (size($sources) = 0 OR cand.source IN $sources)
            WITH cand, min(e.name) AS via
            RETURN cand {_CHUNK_FIELDS} AS node, via
            ORDER BY cand.id
            LIMIT $limit
            """,
            seed_ids=[s.chunk_id for s in seeds],
            sources=sources,
            limit=UNFILTERED_GRAPH_MAX_CHUNKS - len(seeds),
        )
        return seeds + [
            _to_chunk(r["node"], 0.0).model_copy(
                update={"from_graph": True, "hop_paths": [f"vicino di {r['via']}"]}
            )
            for r in res.records
        ]


# Un candidato per riga: le strade si contano prima del LIMIT, il coseno si calcola una volta
_PER_CANDIDATE = f"""
    WITH cand, collect(DISTINCT seed_entity) AS seed_entities, min(bridge_df) AS bridge_df,
         collect(DISTINCT hop_path)[..3] AS hop_paths
    WITH cand, seed_entities, bridge_df, hop_paths,
         vector.similarity.cosine(cand.embedding, $qvec) AS cosine_sim
    ORDER BY cosine_sim DESC, cand.id
    LIMIT $limit
    RETURN cand {_CHUNK_FIELDS} AS node, seed_entities, bridge_df, hop_paths, cosine_sim
"""


class GraphRAGRetriever(_OnTopOf):
    """Sistemi 4 e 5: espansione nel grafo con voto anti-rumore."""

    def _candidates(self, match: str, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]):
        return self.ctx.driver.execute_query(
            f"""
            MATCH (seed:Chunk)-[:MENTIONS]->(e1:Entity)
            WHERE seed.id IN $seed_ids
            WITH DISTINCT e1
            {match}
            WHERE NOT cand.id IN $seed_ids
              AND (size($sources) = 0 OR cand.source IN $sources)
            {_PER_CANDIDATE}
            """,
            seed_ids=[s.chunk_id for s in seeds],
            sources=sources,
            qvec=qvec,
            limit=GRAPH_EXPANSION_CANDIDATES,
        ).records

    def expand(self, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        # Mossa A: la stessa entità in altri chunk, anche degli articoli dei seed (casi 1 e 2)
        rows = self._candidates(
            """
            MATCH (e1)<-[:MENTIONS]-(cand:Chunk)
            WITH cand, e1.name AS seed_entity, e1.doc_freq AS bridge_df,
                 e1.name + " (stessa entità, altro chunk)" AS hop_path
            """,
            seeds, qvec, sources,
        )  # fmt: skip
        # Mossa B: entità collegate (caso 3); la più generica del percorso decide la penalità
        if self.ctx.relation_types:
            rows += self._candidates(
                f"""
                MATCH p = ANY SHORTEST (e1)-[:{self.ctx.relation_types}]-{{1,{GRAPH_MAX_HOPS}}}(e2:Entity)
                WHERE e2 <> e1
                MATCH (e2)<-[:MENTIONS]-(cand:Chunk)
                WITH cand, e1.name AS seed_entity,
                     reduce(m = 0, n IN nodes(p) | CASE WHEN n.doc_freq > m THEN n.doc_freq ELSE m END) AS bridge_df,
                     reduce(s = "", r IN relationships(p) |
                       s + CASE WHEN s = "" THEN "" ELSE " · " END
                         + startNode(r).name + " —" + type(r) + "→ " + endNode(r).name) AS hop_path
                """,
                seeds, qvec, sources,
            )  # fmt: skip

        merged: dict[str, GraphCandidate] = {}
        for r in rows:
            cand = merged.get(r["node"]["id"])
            if cand is None:
                merged[r["node"]["id"]] = GraphCandidate(
                    chunk=_to_chunk(r["node"], r["cosine_sim"]),
                    seed_entities=set(r["seed_entities"]),
                    cosine_sim=r["cosine_sim"],
                    bridge_doc_freq=r["bridge_df"],
                    hop_paths=r["hop_paths"],
                )
            else:
                cand.seed_entities.update(r["seed_entities"])
                # La strada più specifica decide la penalità
                cand.bridge_doc_freq = min(cand.bridge_doc_freq, r["bridge_df"])
                cand.hop_paths += r["hop_paths"]
        graph_chunks = score_graph_candidates(list(merged.values()), self.ctx.total_docs)

        if GRAPH_RANKING_MODE == "unified":
            # Stessa formula anche per i seed: raggiunti direttamente, nessuna entità ponte
            sims = self.ctx.cosine_of([s.chunk_id for s in seeds], qvec)
            seeds = [s.model_copy(update={"score": graph_vote(1.0, sims[s.chunk_id], 0.0)}) for s in seeds]
        return combine_seed_and_graph_chunks(seeds, graph_chunks)


class PageRankGraphRetriever(BaseSystemRetriever):
    """Sistema 7: la domanda sceglie i fatti del grafo e un PageRank personalizzato porta il punteggio ai chunk."""

    system_name = "GraphRAG con PageRank"

    def search(self, query: str, qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        return apply_per_article_limit(self.ranked(qvec, sources), GRAPH_TOP_K)

    def ranked(self, qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        """I chunk in ordine di punteggio, prima del limite per articolo."""
        # Margine per il limite di chunk per articolo
        ranked = self.ctx.pagerank_index.rank(qvec, sources, GRAPH_TOP_K * 5)
        res = self.ctx.driver.execute_query(
            f"MATCH (c:Chunk) WHERE c.id IN $ids RETURN c {_CHUNK_FIELDS} AS node",
            ids=[r["chunk_id"] for r in ranked],
        )
        nodes = {r["node"]["id"]: r["node"] for r in res.records}
        return [
            _to_chunk(nodes[r["chunk_id"]], r["score"]).model_copy(
                update={"hop_paths": r["hop_paths"], "from_graph": r["from_graph"]}
            )
            for r in ranked
        ]


class PageRankOnTopRetriever(_OnTopOf):
    """Sistema 6: i chunk della ricerca di partenza in testa, i posti rimanenti al PageRank del sistema 7."""

    def __init__(self, ctx: RetrievalContext, base: BaseSystemRetriever, graph: PageRankGraphRetriever, system_name: str) -> None:
        super().__init__(ctx, base, system_name)
        self.graph = graph

    def expand(self, seeds: list[RetrievedChunk], qvec: list[float], sources: list[str]) -> list[RetrievedChunk]:
        added = [c.model_copy(update={"from_graph": True}) for c in self.graph.ranked(qvec, sources)]
        return apply_per_article_limit(added, GRAPH_TOP_K, kept=seeds)


def build_all_systems(ctx: RetrievalContext) -> dict[str, BaseSystemRetriever]:
    s1 = NaiveRAGRetriever(ctx)
    s2 = OptimizedRAGRetriever(ctx)
    s7 = PageRankGraphRetriever(ctx)
    return {
        "rag_base": s1,
        "rag_base_pari_chunk": SameBudgetRetriever(ctx, s1, f"RAG base, {GRAPH_TOP_K} chunk"),
        "rag_ottimizzato": s2,
        "rag_ottimizzato_pari_chunk": SameBudgetRetriever(ctx, s2, f"RAG ottimizzato, {GRAPH_TOP_K} chunk"),
        "grafo_senza_filtri": UnfilteredGraphRetriever(ctx, s1, "Grafo senza filtri"),
        "graphrag": GraphRAGRetriever(ctx, s1, "GraphRAG"),
        "graphrag_ottimizzato": GraphRAGRetriever(ctx, s2, "GraphRAG + RAG ottimizzato"),
        "graphrag_pagerank_ottimizzato": PageRankOnTopRetriever(ctx, s2, s7, "GraphRAG con PageRank + RAG ottimizzato"),
        "graphrag_pagerank": s7,
    }


# ---------------------------------------------------------------------------
# Risposta vincolata ai testi e Text2Cypher (caso 4)
# ---------------------------------------------------------------------------


def _generated(text: str, responses: list[Any], t0: float, **extra: Any) -> GeneratedAnswer:
    in_tok = sum(usage_tokens(r)[0] for r in responses)
    out_tok = sum(usage_tokens(r)[1] for r in responses)
    return GeneratedAnswer(
        answer=text.strip(),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=round(llm_cost_usd(in_tok, out_tok), 6),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        **extra,
    )


def format_passages(chunks: list[RetrievedChunk]) -> str:
    """I passaggi come li vede l'LLM: testata, titolo, percorso nel grafo e testo."""
    return "\n\n".join(
        f"[{i}] {c.source} — {c.title}"
        + (f"\n[Percorso nel grafo: {'; '.join(c.hop_paths)}]" if c.hop_paths else "")
        + f"\n{c.text}"
        for i, c in enumerate(chunks, 1)
    )


def answer_from_chunks(query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
    """Risposta basata solo sui testi recuperati; altrimenti INSUFFICIENT_CONTEXT."""
    t0 = time.perf_counter()
    context = format_passages(chunks)
    resp = generate(
        "Answer the question using ONLY the numbered passages below; never use prior "
        "knowledge. If they are not enough to answer with certainty, reply exactly "
        "INSUFFICIENT_CONTEXT. Be concise, answer in the language of the question and cite "
        "passages as [n].\n\n"
        f"Question: {query}\n\nPassages:\n{context}"
    )
    return _generated(resp.text or "", [resp], t0)


def pack_answer(out: RetrievalOutput, ans: GeneratedAnswer) -> dict[str, Any]:
    """Formato unico per pagina Streamlit, modalità offline e MCP."""
    return {
        "answer": ans.answer,
        "latency_ms": round(out.latency_ms + ans.latency_ms, 1),
        "input_tokens": ans.input_tokens,
        "output_tokens": ans.output_tokens,
        "mentioned_sources": out.mentioned_sources,
        "chunks": [c.model_dump() for c in out.chunks],
    }


def text2cypher(ctx: RetrievalContext, question: str) -> GeneratedAnswer:
    """Domanda → Cypher in transazione di sola lettura → risposta; un tentativo di correzione."""
    t0 = time.perf_counter()
    prompt = (
        "Translate the question into ONE read-only Cypher query for Neo4j 2026.\n"
        "Return only the query, no markdown.\n"
        "- Match entity names case-insensitively and through aliases, e.g. "
        "WHERE any(a IN e.aliases WHERE toLower(a) = toLower('OpenAI')).\n"
        "- Domain relationships have a direction: respect the descriptions.\n"
        "- Return readable names, not ids. Limit lists to 50 rows.\n\n"
        f"Graph schema:\n{ctx.schema_description}\n\nQuestion: {question}"
    )
    responses: list[Any] = []
    error = ""
    for _ in range(2):
        responses.append(generate(prompt + error))
        cypher = re.sub(r"^```(?:cypher)?\s*|\s*```$", "", (responses[-1].text or "").strip())
        try:
            # Transazione READ: Neo4j rifiuta qualunque scrittura
            res = ctx.driver.execute_query(neo4j.Query(cypher, timeout=15), routing_=neo4j.RoutingControl.READ)
            break
        except neo4j.exceptions.Neo4jError as exc:
            error = f"\n\nYour previous query failed:\n{cypher}\n-> {exc.message}\nFix it."
    else:
        raise RuntimeError(f"Text2Cypher fallito: {error}")

    rows = [r.data() for r in res.records][:50]
    responses.append(
        generate(
            "Answer the question using only these query results; if they are empty, say so.\n\n"
            f"Question: {question}\nCypher:\n{cypher}\n"
            f"Results (JSON):\n{json.dumps(rows, ensure_ascii=False, default=str)}"
        )
    )
    return _generated(responses[-1].text or "", responses, t0, cypher_query=cypher, cypher_rows=rows)
