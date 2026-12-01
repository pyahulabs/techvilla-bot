"""Punto de entrada de la API (uvicorn app.main:app)."""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response

from app.api import admin, health, webhook
from app.config import get_settings
from app.container import Container, build_container
from app.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(container: Container | None = None) -> FastAPI:
    """Fábrica de la app. Los tests le pasan un Container con dobles."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = container is None
        app.state.container = container or build_container(get_settings())
        settings = app.state.container.settings
        logger.info("app_started", env=settings.app_env, llm_provider=settings.llm_provider)
        yield
        if owned:
            await app.state.container.aclose()

    settings = container.settings if container else get_settings()
    configure_logging(settings.log_level, settings.log_format)
    app = FastAPI(
        title="TechVilla Bot",
        description="Asistente de atención al cliente con LLM, RAG y Telegram.",
        version="0.1.0",
        lifespan=lifespan,
        # La documentación interactiva expone el esquema del admin: solo fuera de producción.
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        openapi_url=None if settings.is_production else "/openapi.json",
    )
    if container is not None:
        # Disponible aunque el servidor de pruebas no ejecute el lifespan.
        app.state.container = container
    app.middleware("http")(log_requests)
    app.include_router(health.router)
    app.include_router(webhook.router)
    app.include_router(admin.router)
    return app


async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Un log por request, con un request_id que se propaga a todos los logs del request."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed", method=request.method, path=request.url.path)
        raise
    finally:
        structlog.contextvars.clear_contextvars()
    logger.info(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
        request_id=request_id,
    )
    response.headers["X-Request-ID"] = request_id
    return response


app = create_app()
