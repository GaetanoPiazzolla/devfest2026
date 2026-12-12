"""Applicazione ASGI (Starlette + Uvicorn) per il Neo4j Graph Explorer offline multi-hop."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import neo4j
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import DEMO_DIR, neo4j_driver
from src.explorer_service import (
    DEFAULT_EXPAND_LIMIT,
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SEED_LIMIT,
    BadRequestError,
    ExplorerError,
    check_health,
    expand_all_relations,
    expand_relation,
    get_graph_schema,
    list_presets,
    node_relations_summary,
    run_custom_cypher,
    search_entities,
    seed_graph,
)

logger = logging.getLogger(__name__)

STATIC_EXPLORER_DIR = DEMO_DIR / "static" / "explorer"
INDEX_HTML_PATH = STATIC_EXPLORER_DIR / "index.html"

_HTTP_ERROR_NAMES: dict[int, str] = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    422: "validation_error",
    500: "internal_error",
}


def _error_response(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse({"error": error, "detail": detail}, status_code=status_code)


def _get_driver(request: Request) -> neo4j.Driver:
    driver = getattr(request.app.state, "driver", None)
    if driver is None:
        raise ExplorerError("Driver Neo4j non inizializzato.", error_code="driver_unavailable", status_code=500)
    return driver


async def _parse_json_object(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        raise BadRequestError("Corpo JSON mancante.")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BadRequestError(f"JSON non valido: {exc.msg}.") from exc
    if not isinstance(payload, dict):
        raise BadRequestError("Il corpo della richiesta deve essere un oggetto JSON.")
    return payload


def _api_endpoint(handler: Callable[[Request], Awaitable[Response]]) -> Callable[[Request], Awaitable[Response]]:
    async def wrapped(request: Request) -> Response:
        try:
            return await handler(request)
        except ExplorerError as exc:
            return _error_response(exc.status_code, exc.error_code, exc.detail)
        except HTTPException as exc:
            err_code = _HTTP_ERROR_NAMES.get(exc.status_code, "http_error")
            return _error_response(exc.status_code, err_code, str(exc.detail))
        except Exception as exc:
            logger.exception("Errore imprevisto su %s %s", request.method, request.url.path)
            return _error_response(500, "internal_error", str(exc) or "Errore interno del server.")

    return wrapped


async def serve_index(_request: Request) -> Response:
    if not INDEX_HTML_PATH.is_file():
        return _error_response(404, "not_found", "File index.html del Graph Explorer non trovato.")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@_api_endpoint
async def api_health(request: Request) -> Response:
    driver = _get_driver(request)
    data = await run_in_threadpool(check_health, driver)
    return JSONResponse(data)


@_api_endpoint
async def api_presets(_request: Request) -> Response:
    return JSONResponse(
        {
            "default_expand_limit": DEFAULT_EXPAND_LIMIT,
            "presets": list_presets(),
        }
    )


@_api_endpoint
async def api_search_entities(request: Request) -> Response:
    driver = _get_driver(request)
    q = request.query_params.get("q", "")
    raw_limit = request.query_params.get("limit")
    limit: Any = DEFAULT_SEARCH_LIMIT if raw_limit is None else raw_limit
    data = await run_in_threadpool(search_entities, driver, q, limit)
    return JSONResponse(data)


@_api_endpoint
async def api_seed_graph(request: Request) -> Response:
    driver = _get_driver(request)
    payload = await _parse_json_object(request)
    data = await run_in_threadpool(
        seed_graph,
        driver,
        payload.get("node_id"),
        payload.get("entity_name"),
        payload.get("with_relations", True),
        payload.get("limit", DEFAULT_SEED_LIMIT),
    )
    return JSONResponse(data)


@_api_endpoint
async def api_node_relations(request: Request) -> Response:
    driver = _get_driver(request)
    payload = await _parse_json_object(request)
    data = await run_in_threadpool(
        node_relations_summary,
        driver,
        payload.get("node_id"),
        payload.get("present_edge_ids", []),
    )
    return JSONResponse(data)


@_api_endpoint
async def api_expand_relation(request: Request) -> Response:
    driver = _get_driver(request)
    payload = await _parse_json_object(request)
    data = await run_in_threadpool(
        expand_relation,
        driver,
        payload.get("node_id"),
        payload.get("rel_type"),
        payload.get("direction"),
        payload.get("target_kind"),
        payload.get("present_edge_ids", []),
        payload.get("limit", DEFAULT_EXPAND_LIMIT),
    )
    return JSONResponse(data)


@_api_endpoint
async def api_expand_all(request: Request) -> Response:
    driver = _get_driver(request)
    payload = await _parse_json_object(request)
    data = await run_in_threadpool(
        expand_all_relations,
        driver,
        payload.get("node_id"),
        payload.get("present_edge_ids", []),
        payload.get("limit", 50),
    )
    return JSONResponse(data)


@_api_endpoint
async def api_graph_schema(request: Request) -> Response:
    driver = _get_driver(request)
    data = await run_in_threadpool(get_graph_schema, driver)
    return JSONResponse(data)


@_api_endpoint
async def api_run_cypher(request: Request) -> Response:
    driver = _get_driver(request)
    payload = await _parse_json_object(request)
    data = await run_in_threadpool(run_custom_cypher, driver, payload.get("query"))
    return JSONResponse(data)


async def _handle_explorer_error(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ExplorerError)
    return _error_response(exc.status_code, exc.error_code, exc.detail)


async def _handle_http_exception(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    err_code = _HTTP_ERROR_NAMES.get(exc.status_code, "http_error")
    return _error_response(exc.status_code, err_code, str(exc.detail))


async def _handle_unexpected_error(_request: Request, exc: Exception) -> Response:
    return _error_response(500, "internal_error", str(exc) or "Errore interno del server.")


def create_app(driver_factory: Callable[[], neo4j.Driver] | None = None) -> Starlette:
    """Crea l'applicazione ASGI Starlette con lifespan di gestione del driver Neo4j."""

    @asynccontextmanager
    async def lifespan(application: Starlette) -> AsyncIterator[None]:
        factory = driver_factory or neo4j_driver
        driver = factory()
        application.state.driver = driver
        try:
            yield
        finally:
            driver.close()
            application.state.driver = None

    routes = [
        Route("/", endpoint=serve_index, methods=["GET"]),
        Route("/api/health", endpoint=api_health, methods=["GET"]),
        Route("/api/presets", endpoint=api_presets, methods=["GET"]),
        Route("/api/entities/search", endpoint=api_search_entities, methods=["GET"]),
        Route("/api/graph/seed", endpoint=api_seed_graph, methods=["POST"]),
        Route("/api/graph/relations", endpoint=api_node_relations, methods=["POST"]),
        Route("/api/graph/expand", endpoint=api_expand_relation, methods=["POST"]),
        Route("/api/graph/expand-all", endpoint=api_expand_all, methods=["POST"]),
        Route("/api/graph/schema", endpoint=api_graph_schema, methods=["GET"]),
        Route("/api/graph/cypher", endpoint=api_run_cypher, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=STATIC_EXPLORER_DIR, check_dir=False), name="static"),
    ]

    return Starlette(
        debug=False,
        routes=routes,
        lifespan=lifespan,
        exception_handlers={
            ExplorerError: _handle_explorer_error,
            HTTPException: _handle_http_exception,
            Exception: _handle_unexpected_error,
            500: _handle_unexpected_error,
        },
    )


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("EXPLORER_HOST", "127.0.0.1"),
        port=int(os.getenv("EXPLORER_PORT", "8000")),
    )
