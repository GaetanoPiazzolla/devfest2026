"""Test automatici offline per dataset, chunking, scoring GraphRAG, metriche e file di demo."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from src.config import (
    CACHE_DIR,
    DATA_DIR,
    DEMO_DIR,
    EVALS_DIR,
    OFFLINE_CACHE_PATH,
    RESULTS_DIR,
    SCHEMA_PATH,
    SOURCE_FILTER,
    load_schema,
)
from src.dataset import (
    all_benchmark_query_texts,
    chunk_corpus,
    chunk_text,
    known_sources,
    load_all_tech_business_queries,
    load_dev_queries,
    load_handwritten_queries,
    load_tech_business_corpus,
    load_test_answer_queries,
    load_test_retrieval_queries,
)
from src import queries
from src.entity_resolution import (
    build_groups,
    candidate_pairs,
    cluster,
    group_id,
    normalize_name,
)
from src.evaluate import (
    _row_set,
    _split_queries,
    aggregate_retrieval_results,
    compute_retrieval_metrics,
    render_markdown_summary,
    source_filter_excludes_evidence,
)
from src.kg_builder import extraction_model, prepare_graph_rows
from src.mcp_server import mcp
from src.queries import QueryCache
from src.retrievers import (
    GraphCandidate,
    RetrievedChunk,
    apply_per_article_limit,
    combine_seed_and_graph_chunks,
    lucene_query,
    min_max,
    personalized_pagerank,
    score_graph_candidates,
)

needs_schema = pytest.mark.skipif(not SCHEMA_PATH.exists(), reason="manca data/schema.json: make schema")
needs_answers = pytest.mark.skipif(
    not (EVALS_DIR / "answers.md").exists(), reason="manca evals/answers.md: make eval-answers"
)


def test_dataset_counts_and_disjoint_splits() -> None:
    docs = load_tech_business_corpus()
    assert len(docs) == 253
    assert {d.category for d in docs} == {"technology", "business"}

    all_tb = load_all_tech_business_queries()
    dev = load_dev_queries()
    test_ret = load_test_retrieval_queries()
    test_ans = load_test_answer_queries()

    assert len(all_tb) == 1381
    assert len(dev) == 100
    assert len(test_ret) == 1281
    assert {q.query for q in dev}.isdisjoint({q.query for q in test_ret})
    assert len(test_ans) == 200


def test_cache_and_results_paths() -> None:
    assert CACHE_DIR == DATA_DIR / "cache"
    assert RESULTS_DIR == (EVALS_DIR if SOURCE_FILTER else EVALS_DIR / "no_source_filter")


def test_splits_add_handwritten_and_all_queries_are_precomputed() -> None:
    hw = load_handwritten_queries("single_fact", "chain_query")
    dev = _split_queries("dev", load_test_retrieval_queries)
    test = _split_queries("test", load_test_retrieval_queries)
    assert len(dev) == 100 + len(hw)
    assert len(test) == 1281 + len(hw)

    # make queries deve coprire ogni domanda che eval, demo e record-offline possono usare
    texts = all_benchmark_query_texts()
    assert len(texts) == len(set(texts))
    needed = dev + test + load_test_answer_queries() + load_handwritten_queries()
    assert {q.query for q in needed} <= set(texts)


@pytest.mark.skipif(shutil.which("make") is None, reason="make non installato")
def test_eval_answers_runs_on_test_split() -> None:
    out = subprocess.run(
        ["make", "-n", "eval-answers"], cwd=DEMO_DIR, capture_output=True, text=True, check=True
    ).stdout
    assert "--mode answers --split test" in out


def test_sentence_chunking_keeps_all_facts_intact() -> None:
    docs = load_tech_business_corpus()
    chunks = chunk_corpus(docs)
    by_url: dict[str, list[str]] = {}
    for ch in chunks:
        by_url.setdefault(ch.url, []).append(" ".join(ch.text.split()))

    all_tb = load_all_tech_business_queries()
    split_count = 0
    for q in all_tb:
        for ev in q.evidence_list:
            fact = " ".join(ev.fact.split())
            if not any(fact in text for text in by_url[ev.url]):
                split_count += 1
    assert split_count == 0
    assert chunk_text("") == []


def test_source_detection_is_constrained_and_cached(tmp_path, monkeypatch) -> None:
    sources = known_sources()
    assert len(sources) == 21
    calls: list[str] = []

    def fake_generate(prompt: str, config: object) -> SimpleNamespace:
        calls.append(prompt)
        return SimpleNamespace(
            text=json.dumps({"sources": ["TechCrunch"]}),
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=5, thoughts_token_count=0
            ),
        )

    monkeypatch.setattr(queries, "QUERY_CACHE_PATH", tmp_path / "q.json")
    monkeypatch.setattr(queries, "generate", fake_generate)
    cache = QueryCache(sources)

    q = "What did tech-crunch report about OpenAI?"
    assert cache.detect_sources(q) == ["TechCrunch"]
    assert cache.detect_sources(q) == ["TechCrunch"]
    assert len(calls) == 1 and "- TechCrunch" in calls[0]

    cache.save()
    assert QueryCache(sources).sources[q] == ["TechCrunch"]
    # Se cambia l'elenco delle testate, la cache vecchia si butta
    assert QueryCache(sources[:-1]).sources == {}

    # Un nome fuori elenco non passa la validazione
    with pytest.raises(ValidationError):
        cache._model.model_validate_json(json.dumps({"sources": ["Tech Crunch"]}))


def test_source_filter_ceiling_diagnostic() -> None:
    q = load_dev_queries()[0]
    gold = sorted({e.source for e in q.evidence_list})
    assert source_filter_excludes_evidence(q, []) is False
    assert source_filter_excludes_evidence(q, gold) is False
    assert source_filter_excludes_evidence(q, ["Revyuh Media"]) is True


def test_entity_name_normalization() -> None:
    assert normalize_name("OpenAI Inc.", "Organization") == normalize_name("OpenAI", "Organization")
    assert normalize_name("The Walt Disney Company", "Organization") == "walt disney"
    assert normalize_name("Microsoft Corp.", "Organization") == "microsoft"
    assert normalize_name("Google’s", "Organization") == "google"
    # Le forme legali si tolgono solo alle organizzazioni
    assert normalize_name("Co", "Person") == "co"
    assert group_id("Person", "Sam  Bankman-Fried") == "Person::sam bankman fried"
    # Sigle e soprannomi NON si risolvono per regola: è compito del passo con l'LLM
    assert normalize_name("SBF", "Person") != normalize_name("Sam Bankman-Fried", "Person")


def test_entity_groups_candidates_and_clusters() -> None:
    extractions = {
        "c1": {"entities": [
            {"name": "OpenAI", "type": "Organization", "description": "AI lab"},
            {"name": "Sam Bankman-Fried", "type": "Person", "description": "FTX founder"},
        ]},
        "c2": {"entities": [
            {"name": "OpenAI Inc.", "type": "Organization", "description": "AI lab"},
            {"name": "SBF", "type": "Person", "description": "FTX founder on trial"},
            {"name": "OpenAI", "type": "Product", "description": "wrongly typed"},
        ]},
    }  # fmt: skip
    groups = build_groups(extractions)
    assert groups["Organization::openai"].mentions == 2
    assert groups["Organization::openai"].name in {"OpenAI", "OpenAI Inc."}
    assert set(groups) == {
        "Organization::openai", "Person::sam bankman fried", "Person::sbf", "Product::openai",
    }  # fmt: skip

    gids = ["Person::sam bankman fried", "Person::sbf", "Product::openai", "Person::other"]
    types = ["Person", "Person", "Product", "Person"]
    vecs = np.array([[1.0, 0.0], [0.95, 0.05], [1.0, 0.0], [0.0, 1.0]])
    pairs = candidate_pairs(gids, types, vecs, min_cosine=0.8, top_k=2)
    # Solo stesso tipo e sopra soglia
    assert pairs == {"Person::sam bankman fried": ["Person::sbf"]}

    roots = cluster(["a", "b", "c", "d"], {"a||b": True, "b||c": True, "c||d": False})
    assert roots["a"] == roots["b"] == roots["c"] != roots["d"]
    # Un "no" esplicito blocca la fusione per transitività (Alphabet—X—Google)
    roots = cluster(["a", "b", "c"], {"a||b": True, "a||c": False, "b||c": True})
    assert roots["a"] == roots["b"] != roots["c"]


def test_graph_rows_use_resolved_entities() -> None:
    extractions = {
        "c1": {
            "entities": [
                {"name": "Microsoft", "type": "Organization", "description": ""},
                {"name": "Activision", "type": "Organization", "description": ""},
            ],
            "relations": [
                {"source": "Microsoft", "type": "ACQUIRED", "target": "Activision", "fact": "f1"}
            ],
        },
        "c2": {
            "entities": [
                {"name": "Microsoft Corp.", "type": "Organization", "description": ""},
                {"name": "Activision Blizzard", "type": "Organization", "description": ""},
            ],
            "relations": [
                {"source": "Microsoft Corp.", "type": "ACQUIRED", "target": "Activision Blizzard", "fact": "f2"},
                {"source": "Activision Blizzard", "type": "NOT_IN_SCHEMA", "target": "Microsoft Corp.", "fact": "x"},
            ],
        },
    }
    resolution = {
        "group_to_entity": {
            "Organization::microsoft": "Organization::microsoft",
            "Organization::activision": "Organization::activision blizzard",
            "Organization::activision blizzard": "Organization::activision blizzard",
        },
        "entities": {
            "Organization::microsoft": {"name": "Microsoft", "type": "Organization", "aliases": ["Microsoft", "Microsoft Corp."], "description": ""},
            "Organization::activision blizzard": {"name": "Activision Blizzard", "type": "Organization", "aliases": ["Activision", "Activision Blizzard"], "description": ""},
        },
    }
    entities, mentions, rels = prepare_graph_rows(extractions, resolution, {"ACQUIRED"})
    assert len(entities) == 2
    assert len(mentions) == 4
    assert list(rels) == ["ACQUIRED"]
    (edge,) = rels["ACQUIRED"]
    assert edge["chunk_ids"] == ["c1", "c2"]
    assert edge["fact"] == "f1 | f2"


def test_personalized_pagerank_follows_edges_from_the_seed() -> None:
    # Catena 0-1-2-3 e un nodo isolato (4): si parte dal nodo 0
    targets, origins = np.array([0, 1, 1, 2, 2, 3]), np.array([1, 0, 2, 1, 3, 2])
    score = personalized_pagerank(targets, origins, np.ones(6), np.array([1.0, 0, 0, 0, 0]))
    assert score.sum() == pytest.approx(1.0)
    assert score[0] > score[1] > score[2] > score[3] > score[4] == 0
    # Un arco più pesante porta più punteggio da quella parte
    star_t, star_o = np.array([0, 1, 0, 2]), np.array([1, 0, 2, 0])
    heavy = personalized_pagerank(star_t, star_o, np.array([3.0, 3.0, 1.0, 1.0]), np.array([1.0, 0, 0]))
    assert heavy[1] > heavy[2]
    assert min_max(np.array([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
    assert min_max(np.array([3.0, 3.0])).tolist() == [1.0, 1.0]


@needs_schema
def test_extraction_model_enforces_schema() -> None:
    model = extraction_model(load_schema())
    ok = model.model_validate_json(
        json.dumps({
            "entities": [{"name": "OpenAI", "type": "Organization", "description": "AI lab"}],
            "relations": [],
        })
    )
    assert ok.entities[0].type == "Organization"
    with pytest.raises(ValidationError):
        model.model_validate_json(
            json.dumps({"entities": [{"name": "X", "type": "Company", "description": ""}], "relations": []})
        )


def test_per_article_limit_and_graph_scoring() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            doc_id="doc_a" if i < 4 else "doc_b",
            title="Title",
            source="TechCrunch",
            url="https://example.com",
            text=f"text {i}",
            score=10.0 - i,
        )
        for i in range(6)
    ]
    limited = apply_per_article_limit(chunks, top_k=5, max_per_article=2)
    assert [c.chunk_id for c in limited] == ["c0", "c1", "c4", "c5"]

    cand_specific = GraphCandidate(
        chunk=RetrievedChunk(
            chunk_id="g1",
            doc_id="doc_x",
            title="X",
            source="The Verge",
            url="https://example.com/x",
            text="specific target",
        ),
        seed_entities={"OpenAI", "Anthropic"},
        cosine_sim=0.8,
        bridge_doc_freq=5,
        hop_paths=["OpenAI —[FOUNDED]→ Anthropic"],
    )
    cand_hub = GraphCandidate(
        chunk=RetrievedChunk(
            chunk_id="g2",
            doc_id="doc_y",
            title="Y",
            source="Wired",
            url="https://example.com/y",
            text="generic hub",
        ),
        seed_entities={"United States"},
        cosine_sim=0.8,
        bridge_doc_freq=125,
        hop_paths=["United States (stessa entità)"],
    )
    scored = score_graph_candidates([cand_hub, cand_specific], total_docs=250, weights=(1.0, 1.0, 1.0))
    assert scored[0].chunk_id == "g1"
    # g1: strade=2/2=1.0, sim=0.8, penalita=5/250=0.02 -> 1.78
    assert scored[0].score == pytest.approx(1.78, abs=1e-4)
    # g2: strade=1/2=0.5, sim=0.8, penalita=125/250=0.5 -> 0.8
    assert scored[1].score == pytest.approx(0.8, abs=1e-4)

    # Pesi in uso (0 / 1 / 0): conta solo la somiglianza
    cand_hub.cosine_sim = 0.9
    by_similarity = score_graph_candidates([cand_specific, cand_hub], total_docs=250)
    assert [(c.chunk_id, c.score) for c in by_similarity] == [("g2", pytest.approx(0.9)), ("g1", pytest.approx(0.8))]


def test_combine_seed_and_graph_modes() -> None:
    seeds = [
        RetrievedChunk(
            chunk_id=f"s{i}",
            doc_id=f"d{i // 2}",
            title="S",
            source="TechCrunch",
            url="u",
            text="seed",
            score=0.5,
        )
        for i in range(5)
    ]
    graph = [
        RetrievedChunk(
            chunk_id="g_dup_doc0",
            doc_id="d0",  # d0 ha già 2 seed -> deve essere saltato
            title="G0",
            source="The Verge",
            url="u0",
            text="g0",
            score=1.9,
            from_graph=True,
        ),
        RetrievedChunk(
            chunk_id="g_new_1",
            doc_id="d10",
            title="G10",
            source="The Verge",
            url="u10",
            text="g10",
            score=1.8,
            from_graph=True,
        ),
        RetrievedChunk(
            chunk_id="g_new_2",
            doc_id="d11",
            title="G11",
            source="Wired",
            url="u11",
            text="g11",
            score=1.4,
            from_graph=True,
        ),
    ]

    preserved = combine_seed_and_graph_chunks(seeds, graph, mode="preserve_seeds")
    assert [c.chunk_id for c in preserved] == ["s0", "s1", "s2", "s3", "s4", "g_new_1", "g_new_2"]

    unified = combine_seed_and_graph_chunks(seeds, graph, mode="unified")
    assert [c.chunk_id for c in unified] == ["g_dup_doc0", "g_new_1", "g_new_2", "s0", "s2", "s3", "s4"]

    # Il RAG base non ha limite per articolo: i suoi seed restano tutti, il limite vale per i chunk aggiunti
    same_doc = [s.model_copy(update={"doc_id": "d0"}) for s in seeds]
    kept = combine_seed_and_graph_chunks(same_doc, graph, mode="preserve_seeds")
    assert [c.chunk_id for c in kept] == ["s0", "s1", "s2", "s3", "s4", "g_new_1", "g_new_2"]


def test_text2cypher_row_comparison() -> None:
    gold = [{"name": "OpenAI", "n": 3}, {"name": "Google", "n": 1}]
    # Nomi e ordine delle colonne diversi, 3 contro 3.0: stesse righe
    pred = [{"articles": 1.0, "org": "google"}, {"articles": 3, "org": "OpenAI "}]
    assert _row_set(gold) == _row_set(pred)
    assert _row_set(gold) != _row_set([{"name": "OpenAI", "n": 1}, {"name": "Google", "n": 3}])


def test_lucene_query() -> None:
    q = 'Did "OpenAI" (2023): acquire AND partner / with Anthropic?'
    assert lucene_query(q) == "did openai 2023 acquire and partner with anthropic"
    assert lucene_query("?!") == ""


def test_retrieval_metrics_and_markdown_table() -> None:
    queries = load_dev_queries()
    q = queries[0]
    retrieved = [
        RetrievedChunk(
            chunk_id="hit_0",
            doc_id="d0",
            title="t",
            source="TechCrunch",
            url="u",
            text=q.evidence_list[0].fact + " extra text",
        ),
        RetrievedChunk(
            chunk_id="miss_1",
            doc_id="d1",
            title="t1",
            source="TechCrunch",
            url="u1",
            text="completely unrelated chunk",
        ),
    ]
    m = compute_retrieval_metrics(q, retrieved)
    expected_recall = 1.0 / len(q.evidence_list)
    assert m["evidence_recall"] == pytest.approx(expected_recall)
    assert m["all_hops_hit"] == (1.0 if len(q.evidence_list) == 1 else 0.0)
    assert m["context_precision"] == pytest.approx(0.5)

    agg = aggregate_retrieval_results(
        [{"question_type": q.question_type, "latency_ms": 12.0, "filter_excludes_evidence": 0.0, **m}]
    )
    md = render_markdown_summary({"RAG base": agg})
    assert "| RAG base |" in md and f"**{q.question_type}**" in md


@needs_answers
def test_cost_columns_are_escaped_in_markdown_and_plain_in_app() -> None:
    from app import LOWER_IS_BETTER, _markdown_table

    lines = (EVALS_DIR / "answers.md").read_text(encoding="utf-8").splitlines()
    table = [line for line in lines if line.startswith("|")][:2]
    assert "Costo risposta (\\$)" in table[0]
    columns = set(_markdown_table(table).columns)
    assert {"Costo risposta ($)", "Costo giudice ($)"} <= columns & LOWER_IS_BETTER


@needs_schema
def test_schema_handwritten_queries_and_offline_valid() -> None:
    schema = load_schema()
    assert 5 <= len(schema["entity_types"]) <= 8
    assert 6 <= len(schema["relation_types"]) <= 12

    docs_by_url = {d.url: d for d in load_tech_business_corpus()}
    chunks_by_url: dict[str, list[str]] = {}
    for ch in chunk_corpus(docs_by_url.values()):
        chunks_by_url.setdefault(ch.url, []).append(" ".join(ch.text.split()))

    handwritten = load_handwritten_queries()
    assert len(handwritten) >= 6
    for q in handwritten:
        if q.question_type in ("single_fact", "chain_query"):
            assert q.evidence_list
            for ev in q.evidence_list:
                assert ev.url in docs_by_url
                norm_fact = " ".join(ev.fact.split())
                assert any(norm_fact in ctext for ctext in chunks_by_url[ev.url])
        elif q.question_type == "counting_query":
            assert q.cypher_gold and "RETURN" in q.cypher_gold

    # Le risposte offline devono venire da esecuzioni vere (make record-offline): ogni chunk esiste
    if OFFLINE_CACHE_PATH.exists():
        from src.record_offline import CASE_ORDER, order_comparison_presets, order_text2cypher_queries

        recorded = json.loads(OFFLINE_CACHE_PATH.read_text(encoding="utf-8"))
        assert list(recorded["comparisons"]) == list(order_comparison_presets(recorded["comparisons"]))
        qtypes = [entry["question_type"] for entry in recorded["comparisons"].values()]
        assert qtypes == sorted(qtypes, key=CASE_ORDER.index)
        first_chain = next(e["query"] for e in recorded["comparisons"].values() if e["question_type"] == "chain_query")
        assert first_chain.startswith("Which company's assets were taken over by the logistics firm")
        assert list(recorded["text2cypher"]) == order_text2cypher_queries(list(recorded["text2cypher"]))
        assert next(iter(recorded["text2cypher"])).startswith("Which investors invested in more than one")

        all_chunk_texts = {" ".join(c.text.split()) for c in chunk_corpus(docs_by_url.values())}
        for entry in recorded["comparisons"].values():
            sides = ["rag_ottimizzato_pari_chunk", "graphrag_pagerank_ottimizzato"]
            if entry.get("question_type") == "chain_query":
                sides.append("graphrag_pagerank")
            for side in sides:
                assert side in entry, "risposte offline non registrate con make record-offline"
                for c in entry[side]["chunks"]:
                    assert " ".join(c["text"].split()) in all_chunk_texts, c["chunk_id"]
    assert mcp.name == "devfest-2026-graphrag"
    tools_by_name = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert "description" in tools_by_name["search_graphrag"].parameters["properties"]["query"]
    assert "description" in tools_by_name["search_text2cypher"].parameters["properties"]["question"]
    assert {"answer", "chunks", "mentioned_sources"} <= set(
        tools_by_name["search_graphrag"].output_schema["properties"]
    )
    assert {"answer", "cypher_query", "rows"} <= set(
        tools_by_name["search_text2cypher"].output_schema["properties"]
    )
