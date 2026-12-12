"""Client Gemini condiviso: retry, token e costi, embedding, chiamate in parallelo."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from functools import lru_cache
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types
from tqdm.asyncio import tqdm

from src.config import (
    BULK_THINKING_LEVEL,
    EMBEDDING_COST_PER_M,
    EMBEDDING_DIM,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_LLM_MODEL,
    LLM_CONCURRENCY,
    LLM_INPUT_COST_PER_M,
    LLM_OUTPUT_COST_PER_M,
)

T = TypeVar("T")


_CLIENT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _new_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY non impostata: configura demo/.env.")
    return genai.Client(api_key=GEMINI_API_KEY)


def get_genai_client() -> genai.Client:
    # Senza lock, thread paralleli creano più client: quello scartato, chiudendosi, chiude la connessione condivisa
    with _CLIENT_LOCK:
        return _new_client()


# Quota al minuto (429) e sovraccarico (5xx): attese crescenti, circa 4 minuti in tutto
_RETRY_DELAYS_S = (4, 8, 16, 32, 60, 60, 60)


def _wait_before_retry(exc: errors.APIError, attempt: int) -> int:
    """Secondi da aspettare, annunciati a schermo; rilancia l'errore se non ha senso riprovare."""
    if exc.code not in (429, 500, 503, 504) or attempt >= len(_RETRY_DELAYS_S):
        raise exc
    delay = _RETRY_DELAYS_S[attempt]
    tqdm.write(f"Gemini {exc.code} {exc.status}: riprovo tra {delay} s ({attempt + 1}/{len(_RETRY_DELAYS_S)})")
    return delay


def _call(fn: Callable[..., T], **kwargs: Any) -> T:
    for attempt in range(len(_RETRY_DELAYS_S) + 1):
        try:
            return fn(**kwargs)
        except errors.APIError as exc:
            time.sleep(_wait_before_retry(exc, attempt))


async def _acall(fn: Callable[..., Awaitable[T]], **kwargs: Any) -> T:
    for attempt in range(len(_RETRY_DELAYS_S) + 1):
        try:
            return await fn(**kwargs)
        except errors.APIError as exc:
            await asyncio.sleep(_wait_before_retry(exc, attempt))


def json_config(schema: Any, thinking_level: str | None = BULK_THINKING_LEVEL) -> types.GenerateContentConfig:
    """Output JSON vincolato allo schema; thinking_level=None lascia il default del modello."""
    return types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None,
    )


def generate(prompt: str, config: types.GenerateContentConfig | None = None) -> Any:
    return _call(
        get_genai_client().models.generate_content,
        model=GEMINI_LLM_MODEL,
        contents=prompt,
        config=config or types.GenerateContentConfig(temperature=0.0),
    )


async def generate_many(
    items: Iterable[T],
    prompt_of: Callable[[T], str],
    config: types.GenerateContentConfig,
    on_response: Callable[[T, Any], None],
    desc: str,
) -> int:
    """Una chiamata per elemento, in parallelo; restituisce quante sono fallite."""
    client = get_genai_client()
    sem = asyncio.Semaphore(LLM_CONCURRENCY)

    async def _one(item: T) -> bool:
        try:
            async with sem:
                resp = await _acall(
                    client.aio.models.generate_content,
                    model=GEMINI_LLM_MODEL,
                    contents=prompt_of(item),
                    config=config,
                )
            on_response(item, resp)
            return True
        except Exception as exc:  # resta fuori dalla cache: si riprova al prossimo giro
            tqdm.write(f"{desc}: chiamata fallita ({exc})")
            return False

    tasks: list[Awaitable[bool]] = [_one(i) for i in items]
    results = await tqdm.gather(*tasks, desc=desc) if tasks else []
    return results.count(False)


def usage_tokens(resp: Any) -> tuple[int, int]:
    """Token in ingresso e in uscita; il ragionamento si paga come uscita."""
    usage = getattr(resp, "usage_metadata", None)
    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
        getattr(usage, "thoughts_token_count", 0) or 0
    )
    return int(in_tok), int(out_tok)


def llm_cost_usd(in_tok: int, out_tok: int) -> float:
    return (in_tok * LLM_INPUT_COST_PER_M + out_tok * LLM_OUTPUT_COST_PER_M) / 1e6


def embedding_cost_usd(tokens: int) -> float:
    return tokens * EMBEDDING_COST_PER_M / 1e6


# gemini-embedding-2 non ha task_type: il compito si dichiara nel testo
def format_query_for_embedding(query: str) -> str:
    return f"task: search result | query: {query}"


def format_document_for_embedding(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def embed_texts(texts: list[str], desc: str = "Embedding", batch_size: int = 20) -> tuple[list[list[float]], int]:
    """Restituisce i vettori e i token, contati dall'API; batch piccoli per stare nella quota al minuto."""
    client = get_genai_client()
    vectors: list[list[float]] = []
    tokens = 0
    for start in tqdm(range(0, len(texts), batch_size), desc=desc, disable=len(texts) <= batch_size):
        batch = texts[start : start + batch_size]
        resp = _call(
            client.models.embed_content,
            model=GEMINI_EMBEDDING_MODEL,
            # Un Content per testo: una lista di stringhe darebbe un solo vettore aggregato
            contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
        )
        if len(resp.embeddings) != len(batch):
            raise RuntimeError(f"Attesi {len(batch)} vettori, ricevuti {len(resp.embeddings)}")
        vectors.extend(list(e.values) for e in resp.embeddings)
        counted = [e.statistics.token_count for e in resp.embeddings if e.statistics]
        # Se la risposta non porta i token, li chiediamo all'API (una richiesta in più)
        tokens += int(sum(counted)) if len(counted) == len(batch) else _call(
            client.models.count_tokens, model=GEMINI_EMBEDDING_MODEL, contents=batch
        ).total_tokens
    return vectors, tokens
