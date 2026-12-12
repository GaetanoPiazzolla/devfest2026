"""Vettore e testate citate di ogni domanda (self-querying con output vincolato), in cache."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, create_model

from src.config import (
    EMBEDDING_DIM,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_LLM_MODEL,
    QUERY_CACHE_PATH,
    read_json,
    write_json,
)
from src.llm import (
    embed_texts,
    embedding_cost_usd,
    format_query_for_embedding,
    generate,
    generate_many,
    json_config,
    llm_cost_usd,
    usage_tokens,
)

_SOURCE_PROMPT = """You extract metadata filters from a question about a news archive.

Return the news outlets that the question explicitly attributes information to
("according to X", "as reported by X", "the X article"). Map each one to the exact name
in the list below, tolerating abbreviations, misspellings, hyphens and case
(e.g. "CNBC" -> "Cnbc | World Business News Leader", "tech-crunch" -> "TechCrunch").

Do NOT return an outlet when:
- the question excludes it ("reported by some, not TechCrunch");
- the words are not the outlet ("Fortune 500 company", "the age of AI", "wired headphones").
Return an empty list if no outlet is named.

Known outlets:
{sources}

Question: {question}"""


def _sources_model(sources: list[str]) -> type[BaseModel]:
    name_type = Literal[tuple(sources)]  # type: ignore[valid-type]
    return create_model("MentionedSources", sources=(list[name_type], ...))


class QueryCache:
    """Vettori e testate delle domande, persistiti in data/cache/queries.json."""

    def __init__(self, known_sources: list[str]) -> None:
        # Se cambiano testate o modelli, la cache vecchia non vale più
        self.key = {
            "sources": sorted(known_sources),
            "models": [GEMINI_LLM_MODEL, GEMINI_EMBEDDING_MODEL, EMBEDDING_DIM],
        }
        self._model = _sources_model(self.key["sources"])
        self._config = json_config(self._model)
        data = read_json(QUERY_CACHE_PATH, {})
        if data.get("key") != self.key:
            data = {}
        self.embeddings: dict[str, list[float]] = data.get("embeddings", {})
        self.sources: dict[str, list[str]] = data.get("sources", {})
        self.cost: dict[str, float] = data.get("cost", {"llm_usd": 0.0, "embedding_usd": 0.0})
        self._dirty = False

    def save(self) -> None:
        if self._dirty:
            write_json(
                QUERY_CACHE_PATH,
                {"key": self.key, "sources": self.sources, "embeddings": self.embeddings, "cost": self.cost},
            )
            self._dirty = False

    def embed(self, query: str) -> list[float]:
        if query not in self.embeddings:
            self._embed_batch([query])
        return self.embeddings[query]

    def detect_sources(self, query: str) -> list[str]:
        if query not in self.sources:
            self._store_sources(query, generate(self._prompt(query), self._config))
        return self.sources[query]

    def _embed_batch(self, queries: list[str]) -> None:
        vecs, tokens = embed_texts([format_query_for_embedding(q) for q in queries])
        self.embeddings.update(zip(queries, vecs))
        self.cost["embedding_usd"] += embedding_cost_usd(tokens)
        self._dirty = True

    def _prompt(self, query: str) -> str:
        return _SOURCE_PROMPT.format(
            sources="\n".join(f"- {s}" for s in self.key["sources"]), question=query
        )

    def _store_sources(self, query: str, resp: Any) -> None:
        found = set(self._model.model_validate_json(resp.text).sources)
        self.sources[query] = [s for s in self.key["sources"] if s in found]
        self.cost["llm_usd"] += llm_cost_usd(*usage_tokens(resp))
        self._dirty = True

    def precompute(self, queries: list[str]) -> None:
        """Calcola in parallelo ciò che manca, così il benchmark gira senza chiamate."""
        if missing := [q for q in queries if q not in self.embeddings]:
            self._embed_batch(missing)
        asyncio.run(
            generate_many(
                [q for q in queries if q not in self.sources],
                self._prompt,
                self._config,
                self._store_sources,
                desc="Testate citate",
            )
        )
        self.save()


def main() -> None:
    from src.dataset import all_benchmark_query_texts, known_sources

    cache = QueryCache(known_sources())
    queries = all_benchmark_query_texts()
    cache.precompute(queries)
    with_filter = sum(1 for q in queries if cache.sources.get(q))
    print(
        f"{len(queries)} domande, {with_filter} con almeno una testata. "
        f"Costo cumulato: LLM {cache.cost['llm_usd']:.3f} $, "
        f"embedding {cache.cost['embedding_usd']:.3f} $"
    )


if __name__ == "__main__":
    main()
