"""Unione dei doppioni: normalizzazione, candidati per embedding, giudizio LLM, union-find."""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel

from src.config import (
    ENTITY_RESOLUTION_CACHE_PATH,
    ENTITY_VECTORS_CACHE_PATH,
    ER_CANDIDATE_MIN_COSINE,
    ER_CANDIDATE_TOP_K,
    read_json,
    write_json,
)
from src.llm import (
    embed_texts,
    embedding_cost_usd,
    generate_many,
    json_config,
    llm_cost_usd,
    usage_tokens,
)

_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "ltd",
    "limited", "plc", "lp", "llp", "gmbh", "ag", "sa", "nv", "bv",
}  # fmt: skip


def normalize_name(name: str, etype: str) -> str:
    """Chiave di confronto: maiuscole, punteggiatura, articolo e forma legale non contano."""
    s = unicodedata.normalize("NFKC", name).casefold().replace("’", "'")
    s = re.sub(r"'s\b", "", s).replace("&", " and ")
    tokens = re.sub(r"[^\w]+", " ", s).split()
    if tokens and tokens[0] == "the" and len(tokens) > 1:
        tokens = tokens[1:]
    if etype == "Organization":
        while len(tokens) > 1 and tokens[-1] in _LEGAL_SUFFIXES:
            tokens = tokens[:-1]
    return " ".join(tokens)


def group_id(etype: str, name: str) -> str:
    return f"{etype}::{normalize_name(name, etype)}"


@dataclass
class EntityGroup:
    """Tutte le menzioni con la stessa chiave normalizzata."""

    gid: str
    etype: str
    surfaces: Counter = field(default_factory=Counter)
    descriptions: Counter = field(default_factory=Counter)

    @property
    def name(self) -> str:
        return self.surfaces.most_common(1)[0][0]

    @property
    def mentions(self) -> int:
        return sum(self.surfaces.values())

    def top_descriptions(self, n: int = 3) -> list[str]:
        return [d for d, _ in self.descriptions.most_common(n)]

    def profile(self) -> str:
        return f"{self.etype}: {self.name}. " + " ".join(self.top_descriptions())


def build_groups(extractions: dict[str, dict[str, Any]]) -> dict[str, EntityGroup]:
    groups: dict[str, EntityGroup] = {}
    for row in extractions.values():
        for ent in row.get("entities", []):
            name = " ".join(ent["name"].split())
            gid = group_id(ent["type"], name)
            if not gid.split("::", 1)[1]:
                continue
            g = groups.setdefault(gid, EntityGroup(gid=gid, etype=ent["type"]))
            g.surfaces[name] += 1
            if desc := (ent.get("description") or "").strip():
                g.descriptions[desc] += 1
    return groups


def _read_vector_cache() -> dict[str, tuple[str, np.ndarray]]:
    if not ENTITY_VECTORS_CACHE_PATH.exists():
        return {}
    with np.load(ENTITY_VECTORS_CACHE_PATH, allow_pickle=False) as npz:
        return {g: (p, v) for g, p, v in zip(npz["gids"].tolist(), npz["profiles"].tolist(), npz["vectors"])}


def _write_vector_cache(cache: dict[str, tuple[str, np.ndarray]]) -> None:
    ENTITY_VECTORS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    gids = list(cache)
    np.savez(
        ENTITY_VECTORS_CACHE_PATH,
        gids=np.array(gids),
        profiles=np.array([cache[g][0] for g in gids]),
        vectors=np.array([cache[g][1] for g in gids], dtype=np.float32),
    )


def entity_vectors(groups: dict[str, EntityGroup], block: int = 200) -> tuple[np.ndarray, int]:
    """Vettori dei gruppi nell'ordine di `groups`, riusando la cache; restituisce anche i token spesi."""
    cache = _read_vector_cache()
    # Un gruppo si ricalcola anche se il suo profilo (nome o descrizioni) è cambiato
    missing = [g for g in groups if g not in cache or cache[g][0] != groups[g].profile()]
    tokens = 0
    # A blocchi, salvando ogni volta: se la quota si esaurisce non si ripaga il già fatto
    for start in range(0, len(missing), block):
        part = missing[start : start + block]
        vecs, used = embed_texts(
            [groups[g].profile() for g in part], desc=f"Vettori entità {start + len(part)}/{len(missing)}"
        )
        tokens += used
        cache.update((g, (groups[g].profile(), np.asarray(v, dtype=np.float32))) for g, v in zip(part, vecs))
        _write_vector_cache(cache)
    return np.stack([cache[g][1] for g in groups]), tokens


def candidate_pairs(
    gids: list[str],
    types: list[str],
    vectors: np.ndarray,
    min_cosine: float = ER_CANDIDATE_MIN_COSINE,
    top_k: int = ER_CANDIDATE_TOP_K,
) -> dict[str, list[str]]:
    """Per ogni gruppo, i vicini più simili dello stesso tipo (blocking ad alta recall)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    by_type: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(types):
        by_type[t].append(i)

    pairs: dict[str, set[str]] = defaultdict(set)
    for idx in by_type.values():
        if len(idx) < 2:
            continue
        sub = unit[idx]
        sims = sub @ sub.T
        np.fill_diagonal(sims, -1.0)
        k = min(top_k, len(idx) - 1)
        nearest = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, cols in enumerate(nearest):
            for col in cols:
                if sims[row, col] < min_cosine:
                    continue
                a, b = sorted((gids[idx[row]], gids[idx[col]]))
                pairs[a].add(b)
    return {a: sorted(bs) for a, bs in pairs.items()}


class _Matches(BaseModel):
    same_as: list[int]


_MATCH_PROMPT = """Entity resolution for a news knowledge graph.

Decide which candidates are the SAME real-world {etype} as the anchor, only written
differently: abbreviation, nickname, spelling, missing first name, legal form
(e.g. "SBF" = "Sam Bankman-Fried", "OpenAI" = "OpenAI Inc.").

They are NOT the same when they are related but distinct: parent company and subsidiary
(Alphabet vs Google), a company and its product, a person and their company, two people
sharing a surname, an institution and one of its bodies (European Union vs European
Commission), an old and a new organization. If unsure, they are not the same.

Anchor: {anchor}

Candidates:
{candidates}

Return the numbers of the candidates that are the same entity as the anchor."""


def _describe(g: EntityGroup) -> str:
    aliases = ", ".join(s for s, _ in g.surfaces.most_common(4))
    descs = " / ".join(g.top_descriptions()) or "no description"
    return f"{g.name} (written as: {aliases}) — {descs}"


def _judge_pairs(
    groups: dict[str, EntityGroup],
    pairs: dict[str, list[str]],
    decisions: dict[str, bool],
) -> tuple[int, int]:
    """Chiede a Gemini solo le coppie senza decisione in cache; restituisce i token usati."""
    todo = {a: [b for b in bs if f"{a}||{b}" not in decisions] for a, bs in pairs.items()}
    todo = {a: bs for a, bs in todo.items() if bs}
    tokens = [0, 0]

    def prompt(anchor: str) -> str:
        listing = "\n".join(f"{i}. {_describe(groups[c])}" for i, c in enumerate(todo[anchor], 1))
        g = groups[anchor]
        return _MATCH_PROMPT.format(etype=g.etype, anchor=_describe(g), candidates=listing)

    def store(anchor: str, resp: Any) -> None:
        same = set(_Matches.model_validate_json(resp.text).same_as)
        for i, c in enumerate(todo[anchor], 1):
            decisions[f"{anchor}||{c}"] = i in same
        in_tok, out_tok = usage_tokens(resp)
        tokens[0] += in_tok
        tokens[1] += out_tok

    asyncio.run(generate_many(todo, prompt, json_config(_Matches), store, desc="Giudizio doppioni"))
    return tokens[0], tokens[1]


def cluster(gids: list[str], decisions: dict[str, bool]) -> dict[str, str]:
    """Union-find sui sì; un no tra due gruppi impedisce di fonderli per transitività."""
    root = {g: g for g in gids}
    members = {g: {g} for g in gids}
    refused = {frozenset(k.split("||")) for k, same in decisions.items() if not same}

    for key, same in decisions.items():
        a, b = key.split("||")
        if not same or a not in root or b not in root or root[a] == root[b]:
            continue
        ra, rb = root[a], root[b]
        if any(frozenset((x, y)) in refused for x in members[ra] for y in members[rb]):
            continue
        for g in members.pop(rb):
            root[g] = ra
            members[ra].add(g)
    return root


def resolve_entities(extractions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Produce la mappa menzione -> entità in data/cache/entity_resolution.json."""
    t0 = time.perf_counter()
    decisions: dict[str, bool] = read_json(ENTITY_RESOLUTION_CACHE_PATH, {}).get("decisions", {})

    groups = build_groups(extractions)
    if not groups:
        raise RuntimeError("Nessuna entità estratta: esegui prima il passo extract.")
    gids = list(groups)
    vectors, emb_tokens = entity_vectors(groups)
    pairs = candidate_pairs(gids, [groups[g].etype for g in gids], vectors)
    in_tok, out_tok = _judge_pairs(groups, pairs, decisions)

    root_of = cluster(gids, decisions)
    members: dict[str, list[str]] = defaultdict(list)
    for g, root in root_of.items():
        members[root].append(g)

    entities: dict[str, dict[str, Any]] = {}
    group_to_entity: dict[str, str] = {}
    for gs in members.values():
        # Il nome più citato dà nome e id all'entità
        canon = max(gs, key=lambda g: (groups[g].mentions, g))
        entities[canon] = {
            "name": groups[canon].name,
            "type": groups[canon].etype,
            "aliases": sorted({s for g in gs for s in groups[g].surfaces}),
            "description": (groups[canon].top_descriptions(1) or [""])[0],
        }
        group_to_entity.update((g, canon) for g in gs)

    stats = {
        "name_groups": len(groups),
        "candidate_pairs": sum(len(bs) for bs in pairs.values()),
        "entities": len(entities),
        "cost_usd_this_run": round(llm_cost_usd(in_tok, out_tok) + embedding_cost_usd(emb_tokens), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    write_json(
        ENTITY_RESOLUTION_CACHE_PATH,
        {"stats": stats, "decisions": decisions, "group_to_entity": group_to_entity, "entities": entities},
        indent=1,
    )
    return stats
