"""Costruzione del Knowledge Graph in 5 passi, con ogni chiamata a Gemini salvata in data/cache/."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from typing import Any, Literal

import neo4j
import numpy as np
from pydantic import BaseModel, Field, create_model

from src.config import (
    BUILD_COST_CACHE_PATH,
    CHUNKS_CACHE_PATH,
    DATASET_SEED,
    ENTITY_RESOLUTION_CACHE_PATH,
    EXTRACTIONS_CACHE_PATH,
    NEO4J_FULLTEXT_INDEX,
    RELATION_VECTORS_CACHE_PATH,
    SCHEMA_BASE_PATH,
    SCHEMA_PATH,
    load_schema,
    neo4j_driver,
    read_json,
    write_json,
)
from src.dataset import ChunkRecord, chunk_corpus, load_tech_business_corpus
from src.entity_resolution import build_groups, entity_vectors, group_id, resolve_entities
from src.llm import (
    embed_texts,
    embedding_cost_usd,
    format_document_for_embedding,
    generate,
    generate_many,
    json_config,
    llm_cost_usd,
    usage_tokens,
)


def _update_cost_report(section: str, data: dict[str, Any]) -> None:
    write_json(BUILD_COST_CACHE_PATH, {**read_json(BUILD_COST_CACHE_PATH, {}), section: data}, indent=2)


def _load_chunks() -> list[ChunkRecord]:
    if not CHUNKS_CACHE_PATH.exists():
        raise FileNotFoundError(f"Manca {CHUNKS_CACHE_PATH}: esegui prima il passo chunks.")
    chunks = [ChunkRecord(**r) for r in read_json(CHUNKS_CACHE_PATH)]
    expected = len(chunk_corpus(load_tech_business_corpus()))
    if len(chunks) < expected:
        raise RuntimeError(f"Vettori incompleti ({len(chunks)}/{expected}): rilancia il passo chunks.")
    return chunks


# ---------------------------------------------------------------------------
# Passo 1 — Identificare lo schema (data/schema.json)
# ---------------------------------------------------------------------------


class _TypeSpec(BaseModel):
    name: str
    description: str


class _DiscoveredSchema(BaseModel):
    entity_types: list[_TypeSpec]
    relation_types: list[_TypeSpec]


def discover_schema(sample_size: int = 25) -> dict[str, Any]:
    """Affina lo schema base su ~25 articoli a campione (mai sulle domande)."""
    base = read_json(SCHEMA_BASE_PATH)
    docs = load_tech_business_corpus()
    sample = random.Random(DATASET_SEED).sample(docs, sample_size)
    articles = "\n\n---\n\n".join(
        f"TITLE: {d.title}\nSOURCE: {d.source}\nBODY:\n{d.body[:1800]}" for d in sample
    )
    prompt = (
        "You design the schema of a knowledge graph of technology, business and finance news.\n"
        f"Starting schema:\n{json.dumps(base, indent=2, ensure_ascii=False)}\n\n"
        f"Read these {len(sample)} sample articles and return the consolidated schema: keep the "
        "existing types, add only types that recur in the articles (e.g. legal matters), "
        "at most 8 entity types and 12 relation types. CamelCase for entity types, "
        "UPPER_SNAKE_CASE for relation types. Keep descriptions short.\n\n"
        f"{articles}"
    )
    t0 = time.perf_counter()
    resp = generate(prompt, json_config(_DiscoveredSchema))
    write_json(SCHEMA_PATH, _DiscoveredSchema.model_validate_json(resp.text).model_dump(), indent=2)
    schema = load_schema()  # valida i nomi proposti dal modello

    in_tok, out_tok = usage_tokens(resp)
    _update_cost_report(
        "schema_discovery",
        {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": round(llm_cost_usd(in_tok, out_tok), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
    )
    return schema


# ---------------------------------------------------------------------------
# Passo 2 — Spezzare gli articoli in chunk e calcolare i vettori
# ---------------------------------------------------------------------------


def build_chunks_and_embeddings() -> list[ChunkRecord]:
    """Crea i chunk e ne calcola i vettori, riusando quelli già in cache."""
    chunks = chunk_corpus(load_tech_business_corpus())
    cached = {r["chunk_id"]: r["embedding"] for r in read_json(CHUNKS_CACHE_PATH, [])}
    missing = [c for c in chunks if c.chunk_id not in cached]
    t0 = time.perf_counter()
    tokens = 0
    # A blocchi, salvando ogni volta: se la quota si esaurisce non si ripaga il già fatto
    for start in range(0, len(missing), 200):
        block = missing[start : start + 200]
        vecs, used = embed_texts(
            [format_document_for_embedding(c.title, c.text) for c in block],
            desc=f"Vettori chunk {start + len(block)}/{len(missing)}",
        )
        tokens += used
        cached.update((c.chunk_id, v) for c, v in zip(block, vecs))
        for c in chunks:
            c.embedding = cached.get(c.chunk_id)
        write_json(CHUNKS_CACHE_PATH, [c.model_dump() for c in chunks if c.embedding])
    if missing:
        _update_cost_report(
            "chunk_embeddings",
            {
                "chunks": len(chunks),
                "embedded_this_run": len(missing),
                "tokens": tokens,
                "cost_usd": round(embedding_cost_usd(tokens), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
        )
    return chunks


# ---------------------------------------------------------------------------
# Passo 3 — Estrarre entità e relazioni dai chunk (cache incrementale jsonl)
# ---------------------------------------------------------------------------


def extraction_model(schema: dict[str, Any]) -> type[BaseModel]:
    """Modello di output con i tipi dello schema come enum: Gemini non può uscirne."""
    ent_type = Literal[tuple(t["name"] for t in schema["entity_types"])]  # type: ignore[valid-type]
    rel_type = Literal[tuple(t["name"] for t in schema["relation_types"])]  # type: ignore[valid-type]
    entity = create_model(
        "Entity",
        name=(str, Field(description="Most complete name used in the passage")),
        type=(ent_type, ...),
        description=(str, Field(description="One sentence: who or what it is, from the passage")),
    )
    relation = create_model(
        "Relation",
        source=(str, Field(description="Name of an extracted entity")),
        type=(rel_type, ...),
        target=(str, Field(description="Name of an extracted entity")),
        fact=(str, Field(description="Sentence of the passage that states the relation")),
    )
    return create_model("ChunkExtraction", entities=(list[entity], []), relations=(list[relation], []))


def _types_block(items: list[dict[str, str]]) -> str:
    return "\n".join(f"- {t['name']}: {t['description']}" for t in items)


def build_extraction_prompt(chunk: ChunkRecord, schema: dict[str, Any]) -> str:
    return (
        "Extract the entities and relations explicitly stated in this news passage.\n"
        "Rules:\n"
        "- Name each entity with the most complete form used in the passage "
        "(\"Sam Bankman-Fried\", not \"Bankman-Fried\", if both appear). Never invent names; "
        "skip pronouns and generic nouns (\"the company\").\n"
        "- The description says who or what the entity is (role, sector, country), using only "
        "the passage. It is used later to tell apart entities with similar names.\n"
        "- A relation's source and target must be names from your entity list.\n"
        "- Do not extract the news outlet that published the article as an entity.\n\n"
        f"Entity types:\n{_types_block(schema['entity_types'])}\n\n"
        f"Relation types:\n{_types_block(schema['relation_types'])}\n\n"
        f"Article: {chunk.title} ({chunk.source}, {chunk.published_at[:10]})\n"
        f"Passage:\n{chunk.text}"
    )


def _load_extractions() -> dict[str, dict[str, Any]]:
    if not EXTRACTIONS_CACHE_PATH.exists():
        return {}
    with EXTRACTIONS_CACHE_PATH.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {r["chunk_id"]: r for r in rows}


def _clean_extraction(parsed: BaseModel) -> tuple[list[dict], list[dict]]:
    entities, names = [], set()
    for e in parsed.entities:
        name = " ".join(e.name.split())
        if name and name not in names:
            names.add(name)
            entities.append({"name": name, "type": e.type, "description": e.description.strip()})
    relations = [
        {
            "source": " ".join(r.source.split()),
            "type": r.type,
            "target": " ".join(r.target.split()),
            "fact": r.fact.strip(),
        }
        for r in parsed.relations
    ]
    relations = [
        r for r in relations
        if r["source"] in names and r["target"] in names and r["source"] != r["target"]
    ]  # fmt: skip
    return entities, relations


def extract_entities_and_relations() -> dict[str, Any]:
    """Una chiamata structured-output per chunk, salvata subito su extractions.jsonl."""
    schema = load_schema()
    model = extraction_model(schema)
    chunks = _load_chunks()
    done = _load_extractions()

    def store(chunk: ChunkRecord, resp: Any) -> None:
        entities, relations = _clean_extraction(model.model_validate_json(resp.text))
        in_tok, out_tok = usage_tokens(resp)
        row = {
            "chunk_id": chunk.chunk_id,
            "entities": entities,
            "relations": relations,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thoughts_tokens": resp.usage_metadata.thoughts_token_count or 0,
        }
        with EXTRACTIONS_CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[chunk.chunk_id] = row

    t0 = time.perf_counter()
    failed = asyncio.run(
        generate_many(
            [c for c in chunks if c.chunk_id not in done],
            lambda c: build_extraction_prompt(c, schema),
            json_config(model),
            store,
            desc="Estrazione",
        )
    )
    if failed:
        print(f"{failed} chunk falliti: rilancia lo stesso passo per completarli.")

    rows = [done[c.chunk_id] for c in chunks if c.chunk_id in done]
    in_tok = sum(r["input_tokens"] for r in rows)
    out_tok = sum(r["output_tokens"] for r in rows)
    summary = {
        "chunks_extracted": len(rows),
        "chunks_total": len(chunks),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "of_which_thoughts_tokens": sum(r["thoughts_tokens"] for r in rows),
        "cost_usd": round(llm_cost_usd(in_tok, out_tok), 4),
        "last_run_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _update_cost_report("extraction", summary)
    return summary


# ---------------------------------------------------------------------------
# Passo 4a — Vettori delle entità, usati per trovare i possibili doppioni
# ---------------------------------------------------------------------------


def embed_entities() -> dict[str, Any]:
    """Calcola i vettori dei gruppi di nomi mancanti in data/cache/entity_vectors.npz."""
    t0 = time.perf_counter()
    groups = build_groups(_load_extractions())
    _, tokens = entity_vectors(groups)
    summary = {
        "name_groups": len(groups),
        "tokens_this_run": tokens,
        "cost_usd_this_run": round(embedding_cost_usd(tokens), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if tokens:
        _update_cost_report("entity_embeddings", summary)
    return summary


# ---------------------------------------------------------------------------
# Passo 4c — Vettori delle relazioni (sistemi 6 e 7: la domanda si confronta con i fatti del grafo)
# ---------------------------------------------------------------------------


def _read_relation_vectors() -> dict[str, np.ndarray]:
    if not RELATION_VECTORS_CACHE_PATH.exists():
        return {}
    with np.load(RELATION_VECTORS_CACHE_PATH, allow_pickle=False) as npz:
        return dict(zip(npz["texts"].tolist(), npz["vectors"]))


def _cached_relation_rows() -> dict[str, list[dict]]:
    schema = load_schema()
    return prepare_graph_rows(
        _load_extractions(), read_json(ENTITY_RESOLUTION_CACHE_PATH), {t["name"] for t in schema["relation_types"]}
    )[2]


def embed_relations(block: int = 200) -> dict[str, Any]:
    """Calcola i vettori delle relazioni mancanti in data/cache/relation_vectors.npz."""
    t0 = time.perf_counter()
    texts = list(dict.fromkeys(row["text"] for rows in _cached_relation_rows().values() for row in rows))
    cache = _read_relation_vectors()
    missing = [t for t in texts if t not in cache]
    tokens = 0
    # A blocchi, salvando ogni volta: se la quota si esaurisce non si ripaga il già fatto
    for start in range(0, len(missing), block):
        part = missing[start : start + block]
        vecs, used = embed_texts(part, desc=f"Vettori relazioni {start + len(part)}/{len(missing)}")
        tokens += used
        cache.update((t, np.asarray(v, dtype=np.float32)) for t, v in zip(part, vecs))
        np.savez(
            RELATION_VECTORS_CACHE_PATH,
            texts=np.array(list(cache)),
            vectors=np.array(list(cache.values()), dtype=np.float32),
        )
    summary = {
        "relations": len(texts),
        "tokens_this_run": tokens,
        "cost_usd_this_run": round(embedding_cost_usd(tokens), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if tokens:
        _update_cost_report("relation_embeddings", summary)
    return summary


# ---------------------------------------------------------------------------
# Passo 5 — Caricare tutto in Neo4j dai file in cache (0 chiamate a Gemini)
# ---------------------------------------------------------------------------


def _create_indexes(driver: neo4j.Driver) -> None:
    for stmt in (
        "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
        "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.name)",
        "CREATE INDEX chunk_source_idx IF NOT EXISTS FOR (c:Chunk) ON (c.source)",
        # Analizzatore inglese: toglie le stopword e riduce le parole alla radice
        f"CREATE FULLTEXT INDEX {NEO4J_FULLTEXT_INDEX} IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}",
    ):
        driver.execute_query(stmt)
    driver.execute_query("CALL db.awaitIndexes(300)")


def relation_text(rtype: str, src: str, tgt: str, facts: list[str]) -> str:
    """Testo da cui si calcola il vettore di una relazione: la tripla e la frase dell'articolo."""
    return format_document_for_embedding(f"{src} {rtype.replace('_', ' ').lower()} {tgt}", " ".join(facts[:2]))


def prepare_graph_rows(
    extractions: dict[str, dict[str, Any]],
    resolution: dict[str, Any],
    relation_types: set[str],
) -> tuple[list[dict], list[dict], dict[str, list[dict]]]:
    """Traduce le estrazioni nelle righe da caricare, usando le entità risolte."""
    group_to_entity: dict[str, str] = resolution["group_to_entity"]
    entities = resolution["entities"]
    mentions: set[tuple[str, str]] = set()
    rels: dict[tuple[str, str, str], dict[str, Any]] = {}

    for chunk_id, row in extractions.items():
        local: dict[str, str] = {}
        for ent in row["entities"]:
            eid = group_to_entity.get(group_id(ent["type"], ent["name"]))
            if eid:
                local[ent["name"]] = eid
                mentions.add((chunk_id, eid))
        for r in row["relations"]:
            src, tgt = local.get(r["source"]), local.get(r["target"])
            if not src or not tgt or src == tgt or r["type"] not in relation_types:
                continue
            item = rels.setdefault(
                (r["type"], src, tgt), {"src": src, "tgt": tgt, "facts": [], "chunk_ids": []}
            )
            if r["fact"] and r["fact"] not in item["facts"]:
                item["facts"].append(r["fact"])
            if chunk_id not in item["chunk_ids"]:
                item["chunk_ids"].append(chunk_id)

    entity_rows = [{"id": eid, **data} for eid, data in entities.items()]
    mention_rows = [{"chunk_id": c, "entity_id": e} for c, e in sorted(mentions)]
    rel_rows: dict[str, list[dict]] = {}
    for (rtype, _, _), item in rels.items():
        rel_rows.setdefault(rtype, []).append(
            {
                "src": item["src"],
                "tgt": item["tgt"],
                "fact": " | ".join(item["facts"][:3]),
                "chunk_ids": item["chunk_ids"],
                "text": relation_text(rtype, entities[item["src"]]["name"], entities[item["tgt"]]["name"], item["facts"]),
            }
        )
    return entity_rows, mention_rows, rel_rows


def load_cache_to_neo4j() -> dict[str, int]:
    """Ricrea il grafo da zero dai file in cache."""
    if not ENTITY_RESOLUTION_CACHE_PATH.exists():
        raise FileNotFoundError("Manca entity_resolution.json: esegui prima il passo resolve.")
    schema = load_schema()
    chunks = _load_chunks()
    extractions = _load_extractions()
    resolution = read_json(ENTITY_RESOLUTION_CACHE_PATH)
    entity_types = {t["name"] for t in schema["entity_types"]}
    entity_rows, mention_rows, rel_rows = prepare_graph_rows(
        extractions, resolution, {t["name"] for t in schema["relation_types"]}
    )

    docs: dict[str, dict[str, Any]] = {}
    for c in chunks:
        docs.setdefault(
            c.doc_id,
            {
                "id": c.doc_id, "title": c.title, "source": c.source, "url": c.url,
                "published_at": c.published_at, "category": c.category,
            },
        )  # fmt: skip
    ordered = sorted(chunks, key=lambda c: (c.doc_id, c.index))
    next_edges = [
        {"a": a.chunk_id, "b": b.chunk_id}
        for a, b in zip(ordered, ordered[1:])
        if a.doc_id == b.doc_id
    ]

    driver = neo4j_driver()
    try:
        driver.execute_query("MATCH (n) DETACH DELETE n")
        driver.execute_query(f"DROP INDEX {NEO4J_FULLTEXT_INDEX} IF EXISTS")
        _create_indexes(driver)
        driver.execute_query(
            "UNWIND $rows AS row MERGE (d:Document {id: row.id}) SET d += row",
            rows=list(docs.values()),
        )
        chunk_rows = [c.model_dump(exclude={"category"}) for c in chunks]
        for start in range(0, len(chunk_rows), 400):
            driver.execute_query(
                """
                UNWIND $rows AS row
                MATCH (d:Document {id: row.doc_id})
                MERGE (c:Chunk {id: row.chunk_id})
                SET c.doc_id = row.doc_id, c.title = row.title, c.source = row.source,
                    c.url = row.url, c.published_at = row.published_at, c.text = row.text,
                    c.index = row.index, c.embedding = row.embedding
                MERGE (c)-[:FROM_DOCUMENT]->(d)
                """,
                rows=chunk_rows[start : start + 400],
            )
        driver.execute_query(
            """
            UNWIND $rows AS row
            MATCH (a:Chunk {id: row.a}), (b:Chunk {id: row.b})
            MERGE (a)-[:NEXT_CHUNK]->(b)
            """,
            rows=next_edges,
        )
        for etype in entity_types:
            driver.execute_query(
                f"""
                UNWIND $rows AS row
                MERGE (e:Entity:{etype} {{id: row.id}})
                SET e.name = row.name, e.type = row.type, e.aliases = row.aliases,
                    e.description = row.description
                """,
                rows=[r for r in entity_rows if r["type"] == etype],
            )
        for start in range(0, len(mention_rows), 2000):
            driver.execute_query(
                """
                UNWIND $rows AS row
                MATCH (c:Chunk {id: row.chunk_id}), (e:Entity {id: row.entity_id})
                MERGE (c)-[:MENTIONS]->(e)
                """,
                rows=mention_rows[start : start + 2000],
            )
        relation_vectors = _read_relation_vectors()
        for rtype, rows in rel_rows.items():
            # Senza vettore la relazione resta nel grafo, ma i sistemi 6 e 7 non possono partire da lì
            for row in rows:
                vec = relation_vectors.get(row.pop("text"))
                row["embedding"] = None if vec is None else vec.tolist()
            driver.execute_query(
                f"""
                UNWIND $rows AS row
                MATCH (a:Entity {{id: row.src}}), (b:Entity {{id: row.tgt}})
                MERGE (a)-[r:{rtype}]->(b)
                SET r.fact = row.fact, r.chunk_ids = row.chunk_ids, r.embedding = row.embedding
                """,
                rows=rows,
            )
        # Quanti articoli citano ogni entità: serve alla penalità del GraphRAG
        driver.execute_query(
            """
            MATCH (e:Entity)
            OPTIONAL MATCH (e)<-[:MENTIONS]-(c:Chunk)
            WITH e, count(DISTINCT c.doc_id) AS df
            SET e.doc_freq = df
            """
        )
    finally:
        driver.close()

    return {
        "documents": len(docs),
        "chunks": len(chunks),
        "entities": len(entity_rows),
        "mentions": len(mention_rows),
        "relations": sum(len(r) for r in rel_rows.values()),
        "relation_vectors": sum(1 for rows in rel_rows.values() for r in rows if r["embedding"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Costruzione del Knowledge Graph (5 passi).")
    parser.add_argument(
        "--step",
        choices=["schema", "chunks", "extract", "entity-vectors", "resolve", "relation-vectors", "load"],
        required=True,
    )
    args = parser.parse_args()
    step = args.step

    if step == "schema":
        s = discover_schema()
        print(f"Passo 1 (schema): {len(s['entity_types'])} entità, {len(s['relation_types'])} relazioni")
    elif step == "chunks":
        print(f"Passo 2 (chunk + vettori): {len(build_chunks_and_embeddings())} chunk")
    elif step == "extract":
        print("Passo 3 (estrazione):", json.dumps(extract_entities_and_relations(), indent=2))
    elif step == "entity-vectors":
        print("Passo 4a (vettori entità):", json.dumps(embed_entities(), indent=2))
    elif step == "resolve":
        stats = resolve_entities(_load_extractions())
        _update_cost_report("entity_resolution", stats)
        print("Passo 4b (doppioni):", json.dumps(stats, indent=2))
    elif step == "relation-vectors":
        print("Passo 4c (vettori relazioni):", json.dumps(embed_relations(), indent=2))
    else:
        print("Passo 5 (Neo4j):", load_cache_to_neo4j())


if __name__ == "__main__":
    main()
