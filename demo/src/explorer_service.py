"""Servizio backend per il Graph Explorer interattivo (query Neo4j read-only e DTO canonici)."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypedDict

import neo4j
import neo4j.exceptions
import neo4j.graph

DEFAULT_EXPAND_LIMIT: int = 15
DEFAULT_SEED_LIMIT: int = 25
DEFAULT_SEARCH_LIMIT: int = 20
MAX_LIMIT: int = 200
QUERY_TIMEOUT_SECONDS: float = 15.0

KNOWN_KINDS: tuple[str, ...] = (
    "Document",
    "Chunk",
    "Organization",
    "Person",
    "Product",
    "Event",
    "Location",
    "LegalIssue",
    "Entity",
)

SPECIFIC_ENTITY_KINDS: tuple[str, ...] = (
    "Organization",
    "Person",
    "Product",
    "Event",
    "Location",
    "LegalIssue",
)

PRESET_ENTITIES: tuple[str, ...] = (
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
)

_REL_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Espressione Cypher canonica per risolvere il kind di un nodo `m` in modo coerente con Python
_CYPHER_KIND_EXPR = """CASE
  WHEN 'Document' IN labels({alias}) THEN 'Document'
  WHEN 'Chunk' IN labels({alias}) THEN 'Chunk'
  WHEN 'Organization' IN labels({alias}) OR {alias}.type = 'Organization' THEN 'Organization'
  WHEN 'Person' IN labels({alias}) OR {alias}.type = 'Person' THEN 'Person'
  WHEN 'Product' IN labels({alias}) OR {alias}.type = 'Product' THEN 'Product'
  WHEN 'Event' IN labels({alias}) OR {alias}.type = 'Event' THEN 'Event'
  WHEN 'Location' IN labels({alias}) OR {alias}.type = 'Location' THEN 'Location'
  WHEN 'LegalIssue' IN labels({alias}) OR {alias}.type = 'LegalIssue' THEN 'LegalIssue'
  ELSE 'Entity'
END"""


class NodeDTO(TypedDict):
    id: str
    labels: list[str]
    kind: str
    display_name: str
    rel_count: int
    props: dict[str, Any]


class EdgeDTO(TypedDict):
    id: str
    source: str
    target: str
    type: str
    props: dict[str, Any]


class ExplorerError(Exception):
    """Errore strutturato del servizio Graph Explorer mappabile su status HTTP."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, detail: str, *, error_code: str | None = None, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code


class BadRequestError(ExplorerError):
    status_code = 400
    error_code = "bad_request"


class NotFoundError(ExplorerError):
    status_code = 404
    error_code = "not_found"


class ValidationProblemError(ExplorerError):
    status_code = 422
    error_code = "validation_error"


def _serialize_value(value: Any) -> Any:
    """Serializza tipi temporali Neo4j/Python in stringhe ISO e pulisce collezioni annidate."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    iso_format = getattr(value, "iso_format", None)
    if callable(iso_format):
        return str(iso_format())
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(k): _serialize_value(v)
            for k, v in value.items()
            if "embedding" not in str(k).lower()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_serialize_value(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _serialize_value(tolist())
    return str(value)


def clean_props(raw_props: Mapping[str, Any]) -> dict[str, Any]:
    """Rimuove qualsiasi chiave contenente 'embedding' e serializza i valori."""
    return {
        str(k): _serialize_value(v)
        for k, v in raw_props.items()
        if "embedding" not in str(k).lower()
    }


def resolve_node_kind(labels: Iterable[str], props: Mapping[str, Any]) -> str:
    """Determina il kind canonico tra i 9 tipi supportati."""
    label_set = set(labels)
    if "Document" in label_set:
        return "Document"
    if "Chunk" in label_set:
        return "Chunk"
    etype = props.get("type")
    if isinstance(etype, str) and etype in SPECIFIC_ENTITY_KINDS:
        return etype
    for specific in SPECIFIC_ENTITY_KINDS:
        if specific in label_set:
            return specific
    return "Entity"


def format_display_name(kind: str, props: Mapping[str, Any]) -> str:
    """Costruisce un nome leggibile e compatto per il nodo."""
    if kind == "Document":
        src = str(props.get("source") or "Doc")
        title = str(props.get("title") or props.get("id") or "")
        if not title:
            return src
        return f"{src}: {title[:28]}…" if len(title) > 28 else f"{src}: {title}"
    if kind == "Chunk":
        src = str(props.get("source") or "Chunk")
        cid = str(props.get("id") or "")
        if not cid:
            return src
        short_id = cid.split("_")[-1] if "_" in cid else cid[-8:]
        return f"{src} #{short_id}"
    return str(props.get("name") or props.get("title") or props.get("id") or "Nodo")


def node_to_dto(node: Any, rel_count: int = 0) -> NodeDTO:
    """Converte un nodo Neo4j nel DTO canonico NodeDTO."""
    nid = str(node.element_id)
    labels = sorted((str(lbl) for lbl in node.labels), key=lambda lbl: (lbl == "Entity", lbl))
    props = clean_props(dict(node))
    kind = resolve_node_kind(labels, props)
    return {
        "id": nid,
        "labels": labels,
        "kind": kind,
        "display_name": format_display_name(kind, props),
        "rel_count": max(0, int(rel_count)),
        "props": props,
    }


def edge_to_dto(rel: Any) -> EdgeDTO | None:
    """Converte una relazione Neo4j nel DTO canonico EdgeDTO."""
    if rel.start_node is None or rel.end_node is None:
        return None
    return {
        "id": str(rel.element_id),
        "source": str(rel.start_node.element_id),
        "target": str(rel.end_node.element_id),
        "type": str(rel.type),
        "props": clean_props(dict(rel)),
    }


def _normalize_limit(limit: Any, *, default: int, allow_zero: bool = False) -> int:
    if limit is None:
        return default
    if isinstance(limit, bool):
        raise ValidationProblemError("Il parametro 'limit' deve essere un intero.")
    try:
        parsed = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValidationProblemError("Il parametro 'limit' deve essere un intero valido.") from exc
    min_val = 0 if allow_zero else 1
    if parsed < min_val:
        raise ValidationProblemError(f"Il parametro 'limit' deve essere >= {min_val}.")
    return min(parsed, MAX_LIMIT)


def _normalize_id_list(values: Any, *, field_name: str = "present_edge_ids") -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationProblemError(f"Il campo '{field_name}' deve essere una lista di stringhe.")
    seen: dict[str, None] = {}
    for item in values:
        if not isinstance(item, str):
            raise ValidationProblemError(f"Tutti gli elementi di '{field_name}' devono essere stringhe.")
        trimmed = item.strip()
        if trimmed:
            seen.setdefault(trimmed, None)
    return list(seen)


def _execute_read(driver: neo4j.Driver, cypher: str, parameters: dict[str, Any] | None = None) -> Any:
    """Esegue una query Neo4j in sola lettura con timeout di 15s."""
    try:
        return driver.execute_query(
            neo4j.Query(cypher, timeout=QUERY_TIMEOUT_SECONDS),
            parameters_=parameters or {},
            routing_=neo4j.RoutingControl.READ,
        )
    except (neo4j.exceptions.CypherSyntaxError, neo4j.exceptions.ClientError) as exc:
        msg = getattr(exc, "message", None) or str(exc)
        raise BadRequestError(msg, error_code="cypher_error") from exc


def _merge_graph_records(records: Iterable[Any]) -> tuple[list[NodeDTO], list[EdgeDTO]]:
    """Costruisce liste deduplicate di NodeDTO ed EdgeDTO garantendo l'invariante sugli estremi."""
    nodes_by_id: dict[str, NodeDTO] = {}
    edges_by_id: dict[str, EdgeDTO] = {}

    for rec in records:
        n = rec.get("n")
        if n is not None:
            n_dto = node_to_dto(n, int(rec.get("n_rel_count") or 0))
            nodes_by_id[n_dto["id"]] = n_dto

        m = rec.get("m")
        if m is not None:
            m_dto = node_to_dto(m, int(rec.get("m_rel_count") or 0))
            nodes_by_id[m_dto["id"]] = m_dto

        r = rec.get("r")
        if r is not None:
            e_dto = edge_to_dto(r)
            if e_dto is not None:
                # Garantisce l'invariante anche se uno degli estremi non era in n/m espliciti
                if e_dto["source"] not in nodes_by_id:
                    nodes_by_id[e_dto["source"]] = node_to_dto(r.start_node, 0)
                if e_dto["target"] not in nodes_by_id:
                    nodes_by_id[e_dto["target"]] = node_to_dto(r.end_node, 0)
                edges_by_id[e_dto["id"]] = e_dto

    return list(nodes_by_id.values()), list(edges_by_id.values())


def check_health(driver: neo4j.Driver) -> dict[str, Any]:
    """Verifica che il driver Neo4j risponda in sola lettura."""
    _execute_read(driver, "RETURN 1 AS ok")
    return {"status": "ok", "neo4j": True}


def list_presets() -> list[str]:
    """Restituisce l'elenco ordinato dei preset multi-hop per la demo."""
    return list(PRESET_ENTITIES)


def search_entities(driver: neo4j.Driver, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict[str, Any]:
    """Cerca nodi :Entity per nome o alias, ordinati per doc_freq DESC."""
    if not isinstance(query, str):
        raise ValidationProblemError("Il parametro 'query' deve essere una stringa.")
    norm_limit = _normalize_limit(limit, default=DEFAULT_SEARCH_LIMIT)
    q = query.strip()
    if not q:
        return {"query": "", "results": []}

    cypher = """
    MATCH (e:Entity)
    WHERE toLower(e.name) CONTAINS toLower($q)
       OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS toLower($q))
    WITH e,
         coalesce(e.doc_freq, 0) AS doc_freq,
         CASE
           WHEN toLower(e.name) = toLower($q) THEN 0
           WHEN toLower(e.name) STARTS WITH toLower($q) THEN 1
           ELSE 2
         END AS match_rank
    RETURN elementId(e) AS id,
           labels(e) AS labels,
           e.name AS name,
           e.type AS type,
           doc_freq,
           COUNT { (e)-[]-() } AS rel_count,
           coalesce(e.aliases, []) AS aliases
    ORDER BY doc_freq DESC, match_rank ASC, name ASC
    LIMIT $limit
    """
    res = _execute_read(driver, cypher, {"q": q, "limit": norm_limit})
    results: list[dict[str, Any]] = []
    for rec in res.records:
        raw_labels = [str(lbl) for lbl in (rec.get("labels") or [])]
        raw_type = rec.get("type")
        kind = resolve_node_kind(raw_labels, {"type": raw_type})
        results.append(
            {
                "id": str(rec["id"]),
                "name": str(rec.get("name") or ""),
                "kind": kind,
                "doc_freq": int(rec.get("doc_freq") or 0),
                "rel_count": int(rec.get("rel_count") or 0),
                "aliases": [str(a) for a in (rec.get("aliases") or [])],
            }
        )
    return {"query": q, "results": results}


def seed_graph(
    driver: neo4j.Driver,
    node_id: str | None = None,
    entity_name: str | None = None,
    with_relations: bool = True,
    limit: int = DEFAULT_SEED_LIMIT,
) -> dict[str, Any]:
    """Carica un nodo iniziale (per elementId o nome entità) con o senza le sue relazioni."""
    if node_id is not None and not isinstance(node_id, str):
        raise ValidationProblemError("Il campo 'node_id' deve essere una stringa.")
    if entity_name is not None and not isinstance(entity_name, str):
        raise ValidationProblemError("Il campo 'entity_name' deve essere una stringa.")
    if not isinstance(with_relations, bool):
        raise ValidationProblemError("Il campo 'with_relations' deve essere un booleano.")

    clean_node_id = (node_id or "").strip()
    clean_entity_name = (entity_name or "").strip()
    if not clean_node_id and not clean_entity_name:
        raise ValidationProblemError("Specificare almeno 'node_id' oppure 'entity_name'.")

    norm_limit = _normalize_limit(limit, default=DEFAULT_SEED_LIMIT, allow_zero=True)
    expand = with_relations and norm_limit > 0

    if clean_node_id:
        if expand:
            cypher = """
            MATCH (n)
            WHERE elementId(n) = $node_id
            OPTIONAL MATCH (n)-[r]-(m)
            WHERE (NOT 'Entity' IN labels(n)) OR ('Entity' IN labels(m))
            RETURN n, COUNT { (n)-[]-() } AS n_rel_count,
                   r,
                   m, CASE WHEN m IS NOT NULL THEN COUNT { (m)-[]-() } ELSE 0 END AS m_rel_count
            LIMIT $limit
            """
            params: dict[str, Any] = {"node_id": clean_node_id, "limit": norm_limit}
        else:
            cypher = """
            MATCH (n)
            WHERE elementId(n) = $node_id
            RETURN n, COUNT { (n)-[]-() } AS n_rel_count
            LIMIT 1
            """
            params = {"node_id": clean_node_id}
        res = _execute_read(driver, cypher, params)
        if not res.records:
            raise NotFoundError(f"Nodo non trovato: {clean_node_id}")
    else:
        if expand:
            cypher = """
            MATCH (n:Entity)
            WHERE toLower(n.name) = toLower($entity_name)
               OR any(a IN coalesce(n.aliases, []) WHERE toLower(a) = toLower($entity_name))
            WITH n,
                 CASE WHEN toLower(n.name) = toLower($entity_name) THEN 0 ELSE 1 END AS match_rank
            ORDER BY match_rank ASC, coalesce(n.doc_freq, 0) DESC, n.name ASC
            LIMIT 1
            OPTIONAL MATCH (n)-[r]-(m:Entity)
            RETURN n, COUNT { (n)-[]-() } AS n_rel_count,
                   r,
                   m, CASE WHEN m IS NOT NULL THEN COUNT { (m)-[]-() } ELSE 0 END AS m_rel_count
            LIMIT $limit
            """
            params = {"entity_name": clean_entity_name, "limit": norm_limit}
        else:
            cypher = """
            MATCH (n:Entity)
            WHERE toLower(n.name) = toLower($entity_name)
               OR any(a IN coalesce(n.aliases, []) WHERE toLower(a) = toLower($entity_name))
            WITH n,
                 CASE WHEN toLower(n.name) = toLower($entity_name) THEN 0 ELSE 1 END AS match_rank
            ORDER BY match_rank ASC, coalesce(n.doc_freq, 0) DESC, n.name ASC
            LIMIT 1
            RETURN n, COUNT { (n)-[]-() } AS n_rel_count
            """
            params = {"entity_name": clean_entity_name}
        res = _execute_read(driver, cypher, params)
        if not res.records:
            raise NotFoundError(f"Entità non trovata: {clean_entity_name}")

    focus_node = res.records[0]["n"]
    focus_node_id = str(focus_node.element_id)
    nodes, edges = _merge_graph_records(res.records)
    return {
        "focus_node_id": focus_node_id,
        "nodes": nodes,
        "edges": edges,
    }


def node_relations_summary(
    driver: neo4j.Driver,
    node_id: str,
    present_edge_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Raggruppa le relazioni di un nodo per (rel_type, direction, target_kind) calcolando total e missing."""
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValidationProblemError("Il campo 'node_id' è obbligatorio.")
    clean_node_id = node_id.strip()
    present_ids = _normalize_id_list(present_edge_ids, field_name="present_edge_ids")

    kind_expr = _CYPHER_KIND_EXPR.format(alias="m")
    cypher = f"""
    MATCH (n)
    WHERE elementId(n) = $node_id
    OPTIONAL MATCH (n)-[r]-(m)
    WITH n, r, m,
         CASE
           WHEN r IS NULL THEN NULL
           WHEN startNode(r) = n THEN 'out'
           ELSE 'in'
         END AS direction,
         CASE
           WHEN m IS NULL THEN NULL
           ELSE {kind_expr}
         END AS target_kind
    RETURN type(r) AS rel_type,
           direction,
           target_kind,
           count(DISTINCT r) AS total,
           count(DISTINCT CASE WHEN r IS NOT NULL AND NOT elementId(r) IN $present_edge_ids THEN r END) AS missing
    ORDER BY rel_type ASC, direction DESC, target_kind ASC
    """
    res = _execute_read(driver, cypher, {"node_id": clean_node_id, "present_edge_ids": present_ids})
    if not res.records:
        raise NotFoundError(f"Nodo non trovato: {clean_node_id}")

    relations: list[dict[str, Any]] = []
    for rec in res.records:
        rel_type = rec.get("rel_type")
        if rel_type is None:
            continue
        direction = str(rec.get("direction") or "out")
        if direction not in ("out", "in"):
            direction = "out"
        target_kind = str(rec.get("target_kind") or "Entity")
        total = int(rec.get("total") or 0)
        missing = max(0, min(total, int(rec.get("missing") or 0)))
        relations.append(
            {
                "rel_type": str(rel_type),
                "direction": direction,
                "target_kind": target_kind,
                "total": total,
                "missing": missing,
            }
        )

    # Ordine canonico rigoroso: rel_type ASC, direction DESC ('out' prima di 'in'), target_kind ASC
    relations.sort(
        key=lambda item: (
            item["rel_type"],
            0 if item["direction"] == "out" else 1,
            item["target_kind"],
        )
    )

    total_rels = sum(item["total"] for item in relations)
    missing_rels = sum(item["missing"] for item in relations)
    return {
        "node_id": clean_node_id,
        "total_rels": total_rels,
        "missing_rels": missing_rels,
        "relations": relations,
    }


def expand_relation(
    driver: neo4j.Driver,
    node_id: str,
    rel_type: str,
    direction: str,
    target_kind: str,
    present_edge_ids: Sequence[str] | None = None,
    limit: int = DEFAULT_EXPAND_LIMIT,
) -> dict[str, Any]:
    """Espande fino a `limit` archi mancanti per (rel_type, direction, target_kind)."""
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValidationProblemError("Il campo 'node_id' è obbligatorio.")
    if not isinstance(rel_type, str) or not _REL_TYPE_RE.fullmatch(rel_type.strip()):
        raise ValidationProblemError("Il campo 'rel_type' non è un tipo di relazione valido.")
    if direction not in ("out", "in"):
        raise ValidationProblemError("Il campo 'direction' deve essere 'out' oppure 'in'.")
    if not isinstance(target_kind, str) or target_kind.strip() not in KNOWN_KINDS:
        raise ValidationProblemError(f"Il campo 'target_kind' deve essere uno tra: {', '.join(KNOWN_KINDS)}.")

    clean_node_id = node_id.strip()
    clean_rel_type = rel_type.strip()
    clean_target_kind = target_kind.strip()
    present_ids = _normalize_id_list(present_edge_ids, field_name="present_edge_ids")
    norm_limit = _normalize_limit(limit, default=DEFAULT_EXPAND_LIMIT)
    fetch_limit = norm_limit + 1

    pattern = "(n)-[r]->(m)" if direction == "out" else "(n)<-[r]-(m)"
    kind_expr = _CYPHER_KIND_EXPR.format(alias="m")
    cypher = f"""
    MATCH (n)
    WHERE elementId(n) = $node_id
    OPTIONAL MATCH {pattern}
    WHERE type(r) = $rel_type
      AND NOT elementId(r) IN $present_edge_ids
      AND ({kind_expr}) = $target_kind
    RETURN n, COUNT {{ (n)-[]-() }} AS n_rel_count,
           r,
           m, CASE WHEN m IS NOT NULL THEN COUNT {{ (m)-[]-() }} ELSE 0 END AS m_rel_count
    LIMIT $fetch_limit
    """
    res = _execute_read(
        driver,
        cypher,
        {
            "node_id": clean_node_id,
            "rel_type": clean_rel_type,
            "present_edge_ids": present_ids,
            "target_kind": clean_target_kind,
            "fetch_limit": fetch_limit,
        },
    )
    if not res.records:
        raise NotFoundError(f"Nodo non trovato: {clean_node_id}")

    records = list(res.records)
    rel_records = [rec for rec in records if rec.get("r") is not None]
    truncated = len(rel_records) > norm_limit
    if truncated:
        records = rel_records[:norm_limit]

    anchor_node_id = str(res.records[0]["n"].element_id)
    nodes, edges = _merge_graph_records(records)
    return {
        "anchor_node_id": anchor_node_id,
        "nodes": nodes,
        "edges": edges,
        "truncated": truncated,
    }


def expand_all_relations(
    driver: neo4j.Driver,
    node_id: str,
    present_edge_ids: Sequence[str] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Espande tutte le relazioni mancanti di un nodo (fino a `limit` archi) in un'unica chiamata."""
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValidationProblemError("Il campo 'node_id' è obbligatorio.")

    clean_node_id = node_id.strip()
    present_ids = _normalize_id_list(present_edge_ids, field_name="present_edge_ids")
    norm_limit = _normalize_limit(limit, default=50)
    fetch_limit = norm_limit + 1

    cypher = """
    MATCH (n)
    WHERE elementId(n) = $node_id
    OPTIONAL MATCH (n)-[r]-(m)
    WHERE NOT elementId(r) IN $present_edge_ids
    RETURN n, COUNT { (n)-[]-() } AS n_rel_count,
           r,
           m, CASE WHEN m IS NOT NULL THEN COUNT { (m)-[]-() } ELSE 0 END AS m_rel_count
    LIMIT $fetch_limit
    """
    res = _execute_read(
        driver,
        cypher,
        {
            "node_id": clean_node_id,
            "present_edge_ids": present_ids,
            "fetch_limit": fetch_limit,
        },
    )
    if not res.records:
        raise NotFoundError(f"Nodo non trovato: {clean_node_id}")

    records = list(res.records)
    rel_records = [rec for rec in records if rec.get("r") is not None]
    truncated = len(rel_records) > norm_limit
    if truncated:
        records = rel_records[:norm_limit]

    anchor_node_id = str(res.records[0]["n"].element_id)
    nodes, edges = _merge_graph_records(records)
    return {
        "anchor_node_id": anchor_node_id,
        "nodes": nodes,
        "edges": edges,
        "truncated": truncated,
    }


def get_graph_schema(driver: neo4j.Driver) -> dict[str, Any]:
    """Restituisce lo schema aggregato del grafo (MetaGraph + tipi di entità) come NodeDTO/EdgeDTO."""
    kind_expr = _CYPHER_KIND_EXPR.format(alias="n")
    src_expr = _CYPHER_KIND_EXPR.format(alias="a")
    tgt_expr = _CYPHER_KIND_EXPR.format(alias="b")

    nodes_cypher = f"""
    MATCH (n)
    WITH ({kind_expr}) AS kind, count(n) AS cnt
    RETURN kind, cnt
    ORDER BY cnt DESC, kind ASC
    """
    rels_cypher = f"""
    MATCH (a)-[r]->(b)
    WITH ({src_expr}) AS src, type(r) AS rel_type, ({tgt_expr}) AS tgt, count(*) AS cnt
    RETURN src, rel_type, tgt, cnt
    ORDER BY cnt DESC, rel_type ASC
    """

    node_records = _execute_read(driver, nodes_cypher).records
    rel_records = _execute_read(driver, rels_cypher).records

    degree_by_kind: dict[str, int] = {}
    edges: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()

    for rec in rel_records:
        src = str(rec["src"])
        tgt = str(rec["tgt"])
        rel_type = str(rec["rel_type"])
        cnt = int(rec["cnt"])
        seen_kinds.add(src)
        seen_kinds.add(tgt)
        degree_by_kind[src] = degree_by_kind.get(src, 0) + 1
        degree_by_kind[tgt] = degree_by_kind.get(tgt, 0) + 1
        edges.append(
            {
                "id": f"schema_edge:{src}:{rel_type}:{tgt}",
                "source": f"schema_node:{src}",
                "target": f"schema_node:{tgt}",
                "type": rel_type,
                "props": {
                    "count": cnt,
                    "source_kind": src,
                    "target_kind": tgt,
                },
            }
        )

    counts_by_kind: dict[str, int] = {}
    for rec in node_records:
        kind = str(rec["kind"])
        counts_by_kind[kind] = int(rec["cnt"])
        seen_kinds.add(kind)

    nodes: list[dict[str, Any]] = []
    for kind in sorted(seen_kinds, key=lambda k: (-counts_by_kind.get(k, 0), k)):
        cnt = counts_by_kind.get(kind, 0)
        labels = ["Schema", "Entity", kind] if kind not in ("Document", "Chunk", "Entity") else ["Schema", kind]
        nodes.append(
            {
                "id": f"schema_node:{kind}",
                "labels": labels,
                "kind": kind,
                "display_name": f"{kind} ({cnt})",
                "rel_count": degree_by_kind.get(kind, 0),
                "props": {
                    "kind": kind,
                    "nodes_count": cnt,
                    "schema_relations": degree_by_kind.get(kind, 0),
                },
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "node_types": len(nodes),
        "relation_patterns": len(edges),
    }


def _is_graph_node(obj: Any) -> bool:
    return isinstance(obj, neo4j.graph.Node) or (
        hasattr(obj, "element_id") and hasattr(obj, "labels") and not hasattr(obj, "start_node")
    )


def _is_graph_relationship(obj: Any) -> bool:
    return isinstance(obj, neo4j.graph.Relationship) or (
        hasattr(obj, "element_id") and hasattr(obj, "start_node") and hasattr(obj, "end_node") and hasattr(obj, "type")
    )


def _is_graph_path(obj: Any) -> bool:
    return isinstance(obj, neo4j.graph.Path) or (hasattr(obj, "nodes") and hasattr(obj, "relationships"))


def _store_raw_node(raw_nodes: dict[str, Any], node: Any) -> None:
    nid = str(node.element_id)
    existing = raw_nodes.get(nid)
    if existing is None:
        raw_nodes[nid] = node
        return
    # Preferisce l'istanza con label/proprietà idratate rispetto a un endpoint guscio vuoto
    existing_has_data = bool(getattr(existing, "labels", None)) or bool(dict(existing))
    new_has_data = bool(getattr(node, "labels", None)) or bool(dict(node))
    if new_has_data and not existing_has_data:
        raw_nodes[nid] = node


def _collect_graph_objects(value: Any, raw_nodes: dict[str, Any], raw_rels: dict[str, Any]) -> None:
    if value is None:
        return
    if _is_graph_node(value):
        _store_raw_node(raw_nodes, value)
        return
    if _is_graph_relationship(value):
        if value.start_node is not None and value.end_node is not None:
            raw_rels[str(value.element_id)] = value
            _store_raw_node(raw_nodes, value.start_node)
            _store_raw_node(raw_nodes, value.end_node)
        return
    if _is_graph_path(value):
        for n in value.nodes:
            _store_raw_node(raw_nodes, n)
        for r in value.relationships:
            if r.start_node is not None and r.end_node is not None:
                raw_rels[str(r.element_id)] = r
                _store_raw_node(raw_nodes, r.start_node)
                _store_raw_node(raw_nodes, r.end_node)
        return
    if isinstance(value, Mapping):
        for nested in value.values():
            _collect_graph_objects(nested, raw_nodes, raw_rels)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for nested in value:
            _collect_graph_objects(nested, raw_nodes, raw_rels)


def run_custom_cypher(driver: neo4j.Driver, query: str) -> dict[str, Any]:
    """Esegue una query Cypher read-only, estrae Node/Relationship/Path e calcola rel_count in batch."""
    if not isinstance(query, str) or not query.strip():
        raise ValidationProblemError("Il campo 'query' non può essere vuoto.")
    cypher = query.strip()

    res = _execute_read(driver, cypher)
    rows_returned = len(res.records)

    raw_nodes: dict[str, Any] = {}
    raw_rels: dict[str, Any] = {}
    for rec in res.records:
        for val in rec.values():
            _collect_graph_objects(val, raw_nodes, raw_rels)

    if not raw_nodes:
        return {"nodes": [], "edges": [], "rows_returned": rows_returned}

    batch_res = _execute_read(
        driver,
        """
        MATCH (n)
        WHERE elementId(n) IN $node_ids
        RETURN elementId(n) AS id, n, COUNT { (n)-[]-() } AS rel_count
        """,
        {"node_ids": list(raw_nodes)},
    )
    rel_counts: dict[str, int] = {}
    for rec in batch_res.records:
        nid = str(rec["id"])
        rel_counts[nid] = int(rec.get("rel_count") or 0)
        hydrated = rec.get("n")
        if hydrated is not None and _is_graph_node(hydrated):
            _store_raw_node(raw_nodes, hydrated)

    nodes: list[NodeDTO] = [
        node_to_dto(node, rel_counts.get(nid, 0))
        for nid, node in raw_nodes.items()
    ]
    nodes_ids = {n["id"] for n in nodes}

    edges: list[EdgeDTO] = []
    for rel in raw_rels.values():
        e_dto = edge_to_dto(rel)
        if e_dto is not None and e_dto["source"] in nodes_ids and e_dto["target"] in nodes_ids:
            edges.append(e_dto)

    return {
        "nodes": nodes,
        "edges": edges,
        "rows_returned": rows_returned,
    }
