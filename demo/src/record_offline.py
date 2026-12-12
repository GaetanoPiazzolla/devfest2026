"""Registra risposte vere (RAG ottimizzato a 8 chunk contro sistema 6, il 7 sulle catene, Text2Cypher) per --offline."""

from __future__ import annotations

from typing import Any

from src.config import OFFLINE_CACHE_PATH, write_json
from src.dataset import load_dev_queries, load_handwritten_queries
from src.retrievers import RetrievalContext, answer_from_chunks, build_all_systems, pack_answer, text2cypher

CASE_LABELS = {
    "single_fact": "Caso 0 — Fatto singolo",
    "inference_query": "Caso 1 — Fatti sparsi",
    "comparison_query": "Caso 2 — Confronto tra testate",
    "chain_query": "Caso 3 — Anello mancante",
}
CASE_ORDER = tuple(CASE_LABELS)
FEATURED_COMPARISON_PREFIXES = (
    "Which company, frequently mentioned in articles by TechCrunch and The Verge",
    "Which company's assets were taken over by the logistics firm that bought Deliverr from Shopify?",
    "Who has taken legal action against the AI lab created in 2021 by a group of about 15 engineers",
)
FEATURED_TEXT2CYPHER_PREFIXES = (
    "Which investors invested in more than one organization in the archive?",
    "Which organizations in the knowledge graph have both received investments and faced lawsuits",
)
DATASET_QUERIES_PER_TYPE = 2
LIVE_SYSTEMS = ("rag_ottimizzato_pari_chunk", "graphrag_pagerank_ottimizzato")
CHAIN_EXTRA_SYSTEM = "graphrag_pagerank"


def _prefix_rank(query: str, prefixes: tuple[str, ...]) -> int:
    return next((i for i, p in enumerate(prefixes) if query.startswith(p)), len(prefixes))


def _outcome_tier(entry: dict[str, Any]) -> int:
    rag_ans = entry.get("rag_ottimizzato_pari_chunk", {}).get("answer", "")
    graph_ans = entry.get("graphrag_pagerank_ottimizzato", {}).get("answer", "")
    if not rag_ans and not graph_ans:
        return 0
    rag_ok = not rag_ans.startswith("INSUFFICIENT_CONTEXT")
    graph_ok = not graph_ans.startswith("INSUFFICIENT_CONTEXT")
    if graph_ok and not rag_ok:
        return 0
    if graph_ok and rag_ok:
        return 1
    return 2 if rag_ok else 3


def order_comparison_presets(presets: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    case_index = {qtype: idx for idx, qtype in enumerate(CASE_ORDER)}
    ordered = sorted(
        enumerate(presets.items()),
        key=lambda item: (
            case_index.get(item[1][1].get("question_type", ""), len(CASE_ORDER)),
            _prefix_rank(item[1][1].get("query", ""), FEATURED_COMPARISON_PREFIXES),
            _outcome_tier(item[1][1]),
            item[0],
        ),
    )
    return {label: entry for _, (label, entry) in ordered}


def order_text2cypher_queries(queries: list[str]) -> list[str]:
    ordered = sorted(
        enumerate(queries),
        key=lambda item: (_prefix_rank(item[1], FEATURED_TEXT2CYPHER_PREFIXES), item[0]),
    )
    return [q for _, q in ordered]


def main() -> None:
    dev = load_dev_queries()
    by_type = {
        "single_fact": load_handwritten_queries("single_fact"),
        "inference_query": [q for q in dev if q.question_type == "inference_query"][:DATASET_QUERIES_PER_TYPE],
        "comparison_query": [q for q in dev if q.question_type == "comparison_query"][:DATASET_QUERIES_PER_TYPE],
        "chain_query": load_handwritten_queries("chain_query"),
    }
    questions = [q for qtype in CASE_ORDER for q in by_type[qtype]]

    ctx = RetrievalContext()
    try:
        systems = build_all_systems(ctx)
        comparisons: dict[str, dict[str, Any]] = {}
        text2cypher_map: dict[str, Any] = {}
        for q in questions:
            entry: dict[str, Any] = {"query": q.query, "expected_answer": q.answer, "question_type": q.question_type}
            keys = LIVE_SYSTEMS + ((CHAIN_EXTRA_SYSTEM,) if q.question_type == "chain_query" else ())
            for key in keys:
                out = systems[key].retrieve(q.query)
                entry[key] = pack_answer(out, answer_from_chunks(q.query, out.chunks))
            comparisons[f"{CASE_LABELS[q.question_type]}: {q.query[:80]}"] = entry
            print("registrata:", q.query[:80])
        t2c_queries = order_text2cypher_queries([q.query for q in load_handwritten_queries("counting_query")])
        for query_text in t2c_queries:
            text2cypher_map[query_text] = text2cypher(ctx, query_text).model_dump()
            print("registrata (Text2Cypher):", query_text[:80])
    finally:
        ctx.close()
    data = {"comparisons": order_comparison_presets(comparisons), "text2cypher": text2cypher_map}
    write_json(OFFLINE_CACHE_PATH, data, indent=1)
    print(f"{len(data['comparisons'])} confronti e {len(data['text2cypher'])} Text2Cypher in {OFFLINE_CACHE_PATH}")


if __name__ == "__main__":
    main()
