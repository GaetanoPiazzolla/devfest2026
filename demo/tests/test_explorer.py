"""Unit test completi offline per explorer_service e l'app ASGI graph_explorer."""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import neo4j
import neo4j.exceptions
import neo4j.graph as ng
import neo4j.time as nt
import pytest
from starlette.testclient import TestClient

import graph_explorer
from src.config import DEMO_DIR
from src.explorer_service import (
    DEFAULT_EXPAND_LIMIT,
    KNOWN_KINDS,
    BadRequestError,
    NotFoundError,
    ValidationProblemError,
    clean_props,
    edge_to_dto,
    expand_relation,
    list_presets,
    node_relations_summary,
    node_to_dto,
    resolve_node_kind,
    run_custom_cypher,
    search_entities,
    seed_graph,
)


def make_node(
    element_id: str,
    labels: list[str],
    props: dict[str, Any] | None = None,
    *,
    graph: ng.Graph | None = None,
) -> ng.Node:
    g = graph or ng.Graph()
    num_id = abs(hash(element_id)) % 100_000
    return ng.Node(g, element_id, num_id, labels, props or {})


def make_rel(
    element_id: str,
    rel_type: str,
    start_node: ng.Node,
    end_node: ng.Node,
    props: dict[str, Any] | None = None,
) -> ng.Relationship:
    g = start_node.graph
    num_id = abs(hash(element_id)) % 100_000
    rel_cls = type(rel_type, (ng.Relationship,), {})
    rel = rel_cls(g, element_id, num_id, props or {})
    rel._start_node = start_node
    rel._end_node = end_node
    return rel


def make_records(rows: list[dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(records=[neo4j.Record(row) for row in rows])


class FakeDriver:
    """Mock del driver Neo4j che verifica Query(timeout=15) e RoutingControl.READ su ogni chiamata."""

    def __init__(self, handler: Any = None) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed: bool = False

    def execute_query(
        self,
        query_: Any,
        parameters_: dict[str, Any] | None = None,
        routing_: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(query_, neo4j.Query), "Tutte le query devono usare neo4j.Query"
        assert query_.timeout == 15.0, "Tutte le query devono impostare timeout=15"
        assert routing_ == neo4j.RoutingControl.READ, "Tutte le query devono essere READ"

        call_info = {
            "cypher": query_.text,
            "parameters": dict(parameters_ or {}),
            "routing": routing_,
            "kwargs": kwargs,
        }
        self.calls.append(call_info)
        if self.handler is None:
            return make_records([])
        return self.handler(query_.text, dict(parameters_ or {}))

    def close(self) -> None:
        self.closed = True


def _assert_edge_endpoint_invariant(payload: dict[str, Any]) -> None:
    node_ids = {n["id"] for n in payload["nodes"]}
    assert len(node_ids) == len(payload["nodes"]), "I nodi devono essere deduplicati per id"
    for edge in payload["edges"]:
        assert edge["source"] in node_ids, f"source mancante in nodes: {edge}"
        assert edge["target"] in node_ids, f"target mancante in nodes: {edge}"


# ---------------------------------------------------------------------------
# Test DTO, clean_props, tipi temporali Neo4j e kind
# ---------------------------------------------------------------------------


def test_clean_props_removes_embeddings_and_serializes_temporal_types() -> None:
    raw = {
        "name": "Anthropic",
        "embedding": [0.1, 0.2, 0.3],
        "chunk_embedding": [0.4, 0.5],
        "RELATION_EMBEDDING_VEC": [0.9],
        "published_date": nt.Date(2026, 12, 1),
        "updated_at": nt.DateTime(2026, 12, 1, 10, 30, 0),
        "event_time": nt.Time(9, 15, 0),
        "elapsed": nt.Duration(days=2),
        "py_dt": dt.datetime(2026, 5, 10, 8, 0, tzinfo=dt.UTC),
        "nested": {
            "ok": nt.Date(2025, 1, 15),
            "inner_embedding": [1.0, 2.0],
        },
        "tags": ["ai", nt.Date(2024, 6, 1)],
    }
    cleaned = clean_props(raw)
    assert "embedding" not in cleaned
    assert "chunk_embedding" not in cleaned
    assert "RELATION_EMBEDDING_VEC" not in cleaned
    assert cleaned["name"] == "Anthropic"
    assert cleaned["published_date"] == "2026-12-01"
    assert cleaned["updated_at"].startswith("2026-12-01T10:30:00")
    assert cleaned["event_time"].startswith("09:15:00")
    assert cleaned["elapsed"] == "P2D"
    assert cleaned["py_dt"] == "2026-05-10T08:00:00+00:00"
    assert cleaned["nested"] == {"ok": "2025-01-15"}
    assert cleaned["tags"] == ["ai", "2024-06-01"]


@pytest.mark.parametrize(
    ("labels", "props", "expected_kind"),
    [
        (["Document"], {"id": "d1", "source": "TechCrunch", "title": "Short"}, "Document"),
        (["Chunk"], {"id": "doc1_3", "source": "Wired", "text": "hello"}, "Chunk"),
        (["Entity", "Organization"], {"name": "Anthropic", "type": "Organization"}, "Organization"),
        (["Entity", "Person"], {"name": "Dario Amodei"}, "Person"),
        (["Entity"], {"name": "Claude", "type": "Product"}, "Product"),
        (["Entity", "Event"], {"name": "IPO"}, "Event"),
        (["Entity", "Location"], {"name": "San Francisco"}, "Location"),
        (["Entity", "LegalIssue"], {"name": "Antitrust Suit"}, "LegalIssue"),
        (["Entity"], {"name": "Generic Thing"}, "Entity"),
    ],
)
def test_node_to_dto_resolves_all_nine_kinds(
    labels: list[str], props: dict[str, Any], expected_kind: str
) -> None:
    assert expected_kind in KNOWN_KINDS
    assert resolve_node_kind(labels, props) == expected_kind
    node = make_node("4:test:1", labels, {**props, "embedding": [0.1, 0.2]})
    dto = node_to_dto(node, rel_count=12)
    assert dto["id"] == "4:test:1"
    assert dto["kind"] == expected_kind
    assert dto["rel_count"] == 12
    assert "embedding" not in dto["props"]
    if "Entity" in labels and len(labels) > 1:
        assert dto["labels"][-1] == "Entity"


def test_edge_to_dto_strips_embedding() -> None:
    n1 = make_node("4:test:1", ["Entity", "Organization"], {"name": "Google"})
    n2 = make_node("4:test:2", ["Entity", "Organization"], {"name": "Anthropic"}, graph=n1.graph)
    rel = make_rel(
        "5:test:99",
        "INVESTED_IN",
        n1,
        n2,
        {"fact": "Google invested in Anthropic", "embedding": [0.2, 0.8]},
    )
    dto = edge_to_dto(rel)
    assert dto == {
        "id": "5:test:99",
        "source": "4:test:1",
        "target": "4:test:2",
        "type": "INVESTED_IN",
        "props": {"fact": "Google invested in Anthropic"},
    }


# ---------------------------------------------------------------------------
# Test funzioni di servizio (explorer_service.py)
# ---------------------------------------------------------------------------


def test_list_presets_contains_all_expected_chains() -> None:
    presets = list_presets()
    expected = [
        "Anthropic",
        "Flexport",
        "Convoy",
        "Activision Blizzard",
        "Boston Dynamics",
        "Warner Music Group",
        "Stability AI",
        "BlackRock",
        "Reid Hoffman",
        "Cruise",
        "Twitch",
        "Automattic",
        "Sam Bankman-Fried",
        "Google",
    ]
    assert presets == expected


def test_search_entities_orders_by_doc_freq_and_handles_empty() -> None:
    driver = FakeDriver(
        lambda _cypher, params: make_records(
            [
                {
                    "id": "4:db:10",
                    "labels": ["Entity", "Organization"],
                    "name": "Anthropic",
                    "type": "Organization",
                    "doc_freq": 18,
                    "rel_count": 24,
                    "aliases": ["Anthropic PBC"],
                },
                {
                    "id": "4:db:11",
                    "labels": ["Entity", "Product"],
                    "name": "Anthropic Claude",
                    "type": "Product",
                    "doc_freq": 5,
                    "rel_count": 6,
                    "aliases": [],
                },
            ]
        )
    )

    empty = search_entities(driver, "   ")
    assert empty == {"query": "", "results": []}
    assert len(driver.calls) == 0

    res = search_entities(driver, "  Anthropic ", limit=10)
    assert len(driver.calls) == 1
    assert driver.calls[0]["parameters"] == {"q": "Anthropic", "limit": 10}
    assert res["query"] == "Anthropic"
    assert [r["name"] for r in res["results"]] == ["Anthropic", "Anthropic Claude"]
    assert res["results"][0] == {
        "id": "4:db:10",
        "name": "Anthropic",
        "kind": "Organization",
        "doc_freq": 18,
        "rel_count": 24,
        "aliases": ["Anthropic PBC"],
    }


def test_seed_graph_with_and_without_relations_and_errors() -> None:
    g = ng.Graph()
    n_anth = make_node("4:db:1", ["Entity", "Organization"], {"name": "Anthropic"}, graph=g)
    n_goog = make_node("4:db:2", ["Entity", "Organization"], {"name": "Google"}, graph=g)
    r_inv = make_rel("5:db:50", "INVESTED_IN", n_goog, n_anth, {"fact": "invested $2B"})

    def handler(cypher: str, params: dict[str, Any]) -> Any:
        if params.get("entity_name") == "MissingCo" or params.get("node_id") == "4:db:missing":
            return make_records([])
        if "OPTIONAL MATCH" in cypher:
            return make_records(
                [
                    {"n": n_anth, "n_rel_count": 9, "r": r_inv, "m": n_goog, "m_rel_count": 14},
                ]
            )
        return make_records([{"n": n_anth, "n_rel_count": 9}])

    driver = FakeDriver(handler)

    seeded = seed_graph(driver, entity_name="Anthropic", with_relations=True, limit=25)
    assert seeded["focus_node_id"] == "4:db:1"
    assert len(seeded["nodes"]) == 2
    assert len(seeded["edges"]) == 1
    _assert_edge_endpoint_invariant(seeded)

    # Se sia node_id sia entity_name sono forniti (es. click ricerca UI), usa node_id
    seeded_both = seed_graph(driver, node_id="4:db:1", entity_name="Anthropic", with_relations=False)
    assert seeded_both["focus_node_id"] == "4:db:1"
    assert len(seeded_both["nodes"]) == 1
    assert seeded_both["edges"] == []
    assert "node_id" in driver.calls[-1]["parameters"]

    with pytest.raises(ValidationProblemError):
        seed_graph(driver, node_id="", entity_name=None)

    with pytest.raises(NotFoundError):
        seed_graph(driver, entity_name="MissingCo")


def test_node_relations_summary_strict_sorting_by_type_not_direction() -> None:
    # Restituisce righe intenzionalmente fuori ordine per verificare l'ordinamento canonico
    # rel_type ASC, direction DESC ('out' prima di 'in'), target_kind ASC
    driver = FakeDriver(
        lambda _cypher, _params: make_records(
            [
                {"rel_type": "PARTNERED_WITH", "direction": "in", "target_kind": "Organization", "total": 3, "missing": 2},
                {"rel_type": "ACQUIRED", "direction": "in", "target_kind": "Organization", "total": 1, "missing": 1},
                {"rel_type": "ACQUIRED", "direction": "out", "target_kind": "Product", "total": 2, "missing": 0},
                {"rel_type": "ACQUIRED", "direction": "out", "target_kind": "Organization", "total": 4, "missing": 3},
                {"rel_type": "INVESTED_IN", "direction": "in", "target_kind": "Person", "total": 2, "missing": 2},
            ]
        )
    )

    summary = node_relations_summary(driver, "4:db:1", ["5:db:10", "5:db:11"])
    assert summary["node_id"] == "4:db:1"
    assert summary["total_rels"] == 12
    assert summary["missing_rels"] == 8

    ordered_keys = [(r["rel_type"], r["direction"], r["target_kind"]) for r in summary["relations"]]
    assert ordered_keys == [
        ("ACQUIRED", "out", "Organization"),
        ("ACQUIRED", "out", "Product"),
        ("ACQUIRED", "in", "Organization"),
        ("INVESTED_IN", "in", "Person"),
        ("PARTNERED_WITH", "in", "Organization"),
    ]


def test_node_relations_summary_isolated_and_not_found() -> None:
    def handler(_cypher: str, params: dict[str, Any]) -> Any:
        if params["node_id"] == "4:db:isolated":
            return make_records(
                [{"rel_type": None, "direction": None, "target_kind": None, "total": 0, "missing": 0}]
            )
        return make_records([])

    driver = FakeDriver(handler)
    isolated = node_relations_summary(driver, "4:db:isolated", [])
    assert isolated == {"node_id": "4:db:isolated", "total_rels": 0, "missing_rels": 0, "relations": []}

    with pytest.raises(NotFoundError):
        node_relations_summary(driver, "4:db:404", [])


def test_expand_relation_handles_truncation_and_invariant() -> None:
    g = ng.Graph()
    anchor = make_node("4:db:1", ["Entity", "Organization"], {"name": "Flexport"}, graph=g)
    m1 = make_node("4:db:2", ["Entity", "Organization"], {"name": "Convoy"}, graph=g)
    m2 = make_node("4:db:3", ["Entity", "Organization"], {"name": "Shopify"}, graph=g)
    m3 = make_node("4:db:4", ["Entity", "Organization"], {"name": "Deliverr"}, graph=g)

    r1 = make_rel("5:db:1", "ACQUIRED", anchor, m1)
    r2 = make_rel("5:db:2", "ACQUIRED", anchor, m2)
    r3 = make_rel("5:db:3", "ACQUIRED", anchor, m3)

    driver = FakeDriver(
        lambda _cypher, params: make_records(
            [
                {"n": anchor, "n_rel_count": 5, "r": r1, "m": m1, "m_rel_count": 3},
                {"n": anchor, "n_rel_count": 5, "r": r2, "m": m2, "m_rel_count": 8},
                {"n": anchor, "n_rel_count": 5, "r": r3, "m": m3, "m_rel_count": 2},
            ][: params["fetch_limit"]]
        )
    )

    # limit=2 -> fetch_limit=3 -> riceve 3 righe -> truncated=True e ritorna solo 2 archi
    out = expand_relation(
        driver,
        node_id="4:db:1",
        rel_type="ACQUIRED",
        direction="out",
        target_kind="Organization",
        present_edge_ids=["5:db:99"],
        limit=2,
    )
    assert out["anchor_node_id"] == "4:db:1"
    assert out["truncated"] is True
    assert len(out["edges"]) == 2
    assert len(out["nodes"]) == 3
    _assert_edge_endpoint_invariant(out)

    # limit=5 -> fetch_limit=6 -> riceve 3 righe -> truncated=False
    out_full = expand_relation(
        driver,
        node_id="4:db:1",
        rel_type="ACQUIRED",
        direction="out",
        target_kind="Organization",
        present_edge_ids=[],
        limit=5,
    )
    assert out_full["truncated"] is False
    assert len(out_full["edges"]) == 3
    _assert_edge_endpoint_invariant(out_full)

    with pytest.raises(ValidationProblemError):
        expand_relation(driver, "4:db:1", "ACQUIRED", "sideways", "Organization", [])

    with pytest.raises(ValidationProblemError):
        expand_relation(driver, "4:db:1", "BAD-TYPE!", "out", "Organization", [])

    with pytest.raises(ValidationProblemError):
        expand_relation(driver, "4:db:1", "ACQUIRED", "out", "UnknownKind", [])


def test_run_custom_cypher_extracts_paths_batches_rel_counts_and_rejects_cypher_errors() -> None:
    g = ng.Graph()
    n1 = make_node("4:db:1", ["Entity", "Organization"], {"name": "Microsoft", "embedding": [0.1]}, graph=g)
    n2 = make_node("4:db:2", ["Entity", "Organization"], {"name": "Activision Blizzard"}, graph=g)
    r1 = make_rel("5:db:10", "ACQUIRED", n1, n2, {"fact": "Microsoft acquired Activision", "embedding": [0.5]})
    path = ng.Path(n1, r1)

    def handler(cypher: str, params: dict[str, Any]) -> Any:
        if "CREATE" in cypher:
            raise neo4j.exceptions.ClientError("Writing in read access mode not allowed.")
        if "COUNT { (n)-[]-() } AS rel_count" in cypher:
            assert set(params["node_ids"]) == {"4:db:1", "4:db:2"}
            return make_records(
                [
                    {"id": "4:db:1", "n": n1, "rel_count": 20},
                    {"id": "4:db:2", "n": n2, "rel_count": 11},
                ]
            )
        if "RETURN count(*)" in cypher:
            return make_records([{"cnt": 42}])
        return make_records([{"p": path}])

    driver = FakeDriver(handler)

    res = run_custom_cypher(driver, "MATCH p=(a)-[:ACQUIRED]->(b) RETURN p LIMIT 5")
    assert res["rows_returned"] == 1
    assert len(res["nodes"]) == 2
    assert len(res["edges"]) == 1
    _assert_edge_endpoint_invariant(res)
    by_id = {n["id"]: n for n in res["nodes"]}
    assert by_id["4:db:1"]["rel_count"] == 20
    assert by_id["4:db:2"]["rel_count"] == 11
    assert "embedding" not in by_id["4:db:1"]["props"]
    assert "embedding" not in res["edges"][0]["props"]

    # Query scalare senza nodi -> nessuna seconda query batch necessaria
    calls_before = len(driver.calls)
    scalar = run_custom_cypher(driver, "MATCH (n) RETURN count(*) AS cnt")
    assert scalar == {"nodes": [], "edges": [], "rows_returned": 1}
    assert len(driver.calls) == calls_before + 1

    # Tentativo di scrittura rifiutato in READ mode -> BadRequestError (400)
    with pytest.raises(BadRequestError):
        run_custom_cypher(driver, "CREATE (x:Test) RETURN x")


# ---------------------------------------------------------------------------
# Test end-to-end sugli endpoint ASGI Starlette (graph_explorer.py)
# ---------------------------------------------------------------------------


def test_starlette_app_endpoints_lifespan_and_error_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    g = ng.Graph()
    n_anth = make_node("4:db:1", ["Entity", "Organization"], {"name": "Anthropic"}, graph=g)
    n_amodei = make_node("4:db:2", ["Entity", "Person"], {"name": "Dario Amodei"}, graph=g)
    r_founded = make_rel("5:db:7", "FOUNDED", n_amodei, n_anth, {"fact": "Co-founded Anthropic"})

    def handler(cypher: str, params: dict[str, Any]) -> Any:
        if "RETURN 1 AS ok" in cypher:
            return make_records([{"ok": 1}])
        if "WHERE toLower(e.name) CONTAINS" in cypher:
            return make_records(
                [
                    {
                        "id": "4:db:1",
                        "labels": ["Entity", "Organization"],
                        "name": "Anthropic",
                        "type": "Organization",
                        "doc_freq": 15,
                        "rel_count": 8,
                        "aliases": ["Anthropic PBC"],
                    }
                ]
            )
        if params.get("entity_name") == "UnknownEntity":
            return make_records([])
        if "CrashMe" in cypher:
            raise RuntimeError("Connessione Bolt persa")
        if "SYNTAX ERROR" in cypher:
            raise neo4j.exceptions.CypherSyntaxError("Invalid input 'SYNTAX'")
        if "RETURN type(r) AS rel_type" in cypher:
            return make_records(
                [
                    {"rel_type": "FOUNDED", "direction": "in", "target_kind": "Person", "total": 2, "missing": 1},
                ]
            )
        if "LIMIT $fetch_limit" in cypher:
            return make_records(
                [
                    {"n": n_anth, "n_rel_count": 8, "r": r_founded, "m": n_amodei, "m_rel_count": 4},
                ]
            )
        if "COUNT { (n)-[]-() } AS rel_count" in cypher:
            return make_records(
                [
                    {"id": "4:db:1", "n": n_anth, "rel_count": 8},
                    {"id": "4:db:2", "n": n_amodei, "rel_count": 4},
                ]
            )
        if "MATCH p=" in cypher:
            return make_records([{"p": ng.Path(n_amodei, r_founded)}])
        return make_records(
            [
                {"n": n_anth, "n_rel_count": 8, "r": r_founded, "m": n_amodei, "m_rel_count": 4},
            ]
        )

    fake_driver = FakeDriver(handler)
    monkeypatch.setattr(graph_explorer, "neo4j_driver", lambda: fake_driver)
    test_app = graph_explorer.create_app()

    with TestClient(test_app) as client:
        assert test_app.state.driver is fake_driver
        assert fake_driver.closed is False

        # Static hosting offline
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "text/html" in r_index.headers["content-type"]

        r_vendor = client.get("/static/vendor/cytoscape.min.js")
        assert r_vendor.status_code == 200

        # GET /api/health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok", "neo4j": True}

        # GET /api/presets
        r_presets = client.get("/api/presets")
        assert r_presets.status_code == 200
        assert r_presets.json()["default_expand_limit"] == DEFAULT_EXPAND_LIMIT == 15
        assert "Anthropic" in r_presets.json()["presets"]

        # GET /api/entities/search
        r_search = client.get("/api/entities/search?q=Anthropic&limit=5")
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["name"] == "Anthropic"

        # POST /api/graph/seed (200)
        r_seed = client.post("/api/graph/seed", json={"entity_name": "Anthropic", "with_relations": True})
        assert r_seed.status_code == 200
        assert r_seed.json()["focus_node_id"] == "4:db:1"
        _assert_edge_endpoint_invariant(r_seed.json())

        # POST /api/graph/relations (200)
        r_rels = client.post("/api/graph/relations", json={"node_id": "4:db:1", "present_edge_ids": []})
        assert r_rels.status_code == 200
        assert r_rels.json()["relations"][0]["rel_type"] == "FOUNDED"

        # POST /api/graph/expand (200)
        r_exp = client.post(
            "/api/graph/expand",
            json={
                "node_id": "4:db:1",
                "rel_type": "FOUNDED",
                "direction": "in",
                "target_kind": "Person",
                "present_edge_ids": [],
                "limit": 15,
            },
        )
        assert r_exp.status_code == 200
        assert r_exp.json()["anchor_node_id"] == "4:db:1"
        assert r_exp.json()["truncated"] is False

        # POST /api/graph/cypher (200)
        r_cypher = client.post("/api/graph/cypher", json={"query": "MATCH p=(a)-[:FOUNDED]->(b) RETURN p"})
        assert r_cypher.status_code == 200
        assert r_cypher.json()["rows_returned"] == 1
        _assert_edge_endpoint_invariant(r_cypher.json())

        # Errori JSON standard: 400 (JSON malformato e Cypher invalida)
        r_400_json = client.post(
            "/api/graph/seed",
            content=b"{bad json",
            headers={"Content-Type": "application/json"},
        )
        assert r_400_json.status_code == 400
        assert set(r_400_json.json()) >= {"error", "detail"}

        r_400_cypher = client.post("/api/graph/cypher", json={"query": "SYNTAX ERROR"})
        assert r_400_cypher.status_code == 400
        assert r_400_cypher.json()["error"] == "cypher_error"

        # 404 (entità non trovata e route inesistente)
        r_404 = client.post("/api/graph/seed", json={"entity_name": "UnknownEntity"})
        assert r_404.status_code == 404
        assert r_404.json()["error"] == "not_found"

        # 422 (validazione parametri)
        r_422 = client.post("/api/graph/seed", json={})
        assert r_422.status_code == 422
        assert r_422.json()["error"] == "validation_error"

        r_422_limit = client.get("/api/entities/search?q=test&limit=abc")
        assert r_422_limit.status_code == 422
        assert r_422_limit.json()["error"] == "validation_error"

        # 500 (errore driver inatteso)
        r_500 = client.post("/api/graph/cypher", json={"query": "MATCH (n) RETURN 'CrashMe'"})
        assert r_500.status_code == 500
        assert r_500.json()["error"] == "internal_error"
        assert "Connessione Bolt persa" in r_500.json()["detail"]

    # Alla chiusura del lifespan il driver viene chiuso
    assert fake_driver.closed is True
    assert test_app.state.driver is None


@pytest.mark.skipif(shutil.which("make") is None, reason="make non installato")
def test_makefile_explorer_target() -> None:
    out = subprocess.run(
        ["make", "-n", "explorer"], cwd=DEMO_DIR, capture_output=True, text=True, check=True
    ).stdout
    assert "uv run python graph_explorer.py" in out


def test_api_expand_all_endpoint() -> None:
    g = ng.Graph()
    n_anth = make_node("4:db:1", ["Entity", "Organization"], {"name": "Anthropic"}, graph=g)
    n_c1 = make_node("4:db:2", ["Chunk"], {"id": "c1", "source": "TC", "text": "testo"}, graph=g)
    n_p1 = make_node("4:db:3", ["Entity", "Person"], {"name": "Dario Amodei"}, graph=g)
    r1 = make_rel("5:db:10", "MENTIONS", n_c1, n_anth)
    r2 = make_rel("5:db:11", "FOUNDED", n_p1, n_anth)

    def handler(_cypher: str, params: dict[str, Any]) -> Any:
        assert params["node_id"] == "4:db:1"
        assert params["present_edge_ids"] == ["5:db:99"]
        return make_records(
            [
                {"n": n_anth, "n_rel_count": 3, "r": r1, "m": n_c1, "m_rel_count": 1},
                {"n": n_anth, "n_rel_count": 3, "r": r2, "m": n_p1, "m_rel_count": 2},
            ]
        )

    test_app = graph_explorer.create_app(driver_factory=lambda: FakeDriver(handler))
    with TestClient(test_app) as client:
        res = client.post(
            "/api/graph/expand-all",
            json={"node_id": "4:db:1", "present_edge_ids": ["5:db:99"], "limit": 10},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["anchor_node_id"] == "4:db:1"
        assert len(body["nodes"]) == 3
        assert len(body["edges"]) == 2
        assert body["truncated"] is False
        _assert_edge_endpoint_invariant(body)


def test_api_graph_schema_endpoint() -> None:
    calls = {"n": 0}

    def handler(cypher: str, _params: dict[str, Any]) -> Any:
        calls["n"] += 1
        if "MATCH (a)-[r]->(b)" in cypher:
            return make_records(
                [
                    {"src": "Chunk", "rel_type": "MENTIONS", "tgt": "Organization", "cnt": 120},
                    {"src": "Organization", "rel_type": "ACQUIRED", "tgt": "Organization", "cnt": 8},
                ]
            )
        return make_records(
            [
                {"kind": "Chunk", "cnt": 250},
                {"kind": "Organization", "cnt": 45},
            ]
        )

    test_app = graph_explorer.create_app(driver_factory=lambda: FakeDriver(handler))
    with TestClient(test_app) as client:
        res = client.get("/api/graph/schema")
        assert res.status_code == 200
        body = res.json()
        assert body["node_types"] == 2
        assert body["relation_patterns"] == 2
        assert len(body["nodes"]) == 2
        assert len(body["edges"]) == 2
        _assert_edge_endpoint_invariant(body)
        chunk_node = next(n for n in body["nodes"] if n["kind"] == "Chunk")
        assert chunk_node["rel_count"] == 1
        org_node = next(n for n in body["nodes"] if n["kind"] == "Organization")
        # 1 incoming (MENTIONS) + 2 (self-loop ACQUIRED counts on both src and tgt) = 3
        assert org_node["rel_count"] == 3
