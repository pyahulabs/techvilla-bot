"""Fixtures compartidas.

Los tests usan un PostgreSQL real con pgvector (el mismo motor que producción),
porque la búsqueda vectorial y los tipos JSONB no se pueden simular con SQLite.
La base de test se crea desde cero con las migraciones de Alembic, así que los
tests también verifican que las migraciones funcionan.

No hace falta internet: el LLM y Telegram se reemplazan por dobles y los
embeddings son deterministas (HashingEmbeddings).
"""

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from app.config import BASE_DIR, Settings
from app.container import Container, build_retriever
from app.db.session import SessionFactory, create_session_factory
from app.main import create_app
from app.services.embeddings import HashingEmbeddings
from app.services.llm import LLMClient
from scripts.seed_db import seed_orders, seed_products

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+asyncpg://techvilla:techvilla@localhost:5432/techvilla_test",
)
ADMIN_KEY = "test-admin-key"
WEBHOOK_SECRET = "test-webhook-secret"


# --------------------------------------------------------------------------- #
# Dobles de prueba
# --------------------------------------------------------------------------- #


class ScriptedChatModel(BaseChatModel):
    """LLM falso: devuelve respuestas preprogramadas y guarda lo que recibió."""

    responses: list[Any] = Field(default_factory=list)  # AIMessage o Exception a lanzar
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.bound_tools = [t.name for t in tools if isinstance(t, BaseTool)]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        response = self.responses.pop(0) if self.responses else AIMessage(content="Respuesta")
        if isinstance(response, Exception):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])


class FakeTelegram:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.fail = False

    async def send_message(self, chat_id: int, text: str) -> bool:
        if self.fail:
            return False
        self.sent.append((chat_id, text))
        return True


# --------------------------------------------------------------------------- #
# Base de datos
# --------------------------------------------------------------------------- #


async def _recreate_database(url: str) -> None:
    db_name = make_url(url).database
    admin_engine = create_async_engine(
        make_url(url).set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    async with admin_engine.connect() as conn:
        await conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
        await conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    await admin_engine.dispose()


def _run_migrations(url: str) -> None:
    config = Config(str(BASE_DIR / "alembic.ini"))
    config.attributes["database_url"] = url
    command.upgrade(config, "head")


@pytest.fixture(scope="session")
async def engine() -> AsyncIterator[AsyncEngine]:
    await _recreate_database(TEST_DATABASE_URL)
    # env.py usa asyncio.run(): se ejecuta en otro hilo para no chocar con el loop de pytest.
    await asyncio.to_thread(_run_migrations, TEST_DATABASE_URL)
    engine = create_async_engine(TEST_DATABASE_URL)
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
def session_factory(engine: AsyncEngine) -> SessionFactory:
    return create_session_factory(engine)


@pytest.fixture(autouse=True)
async def clean_db(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE users, conversations, messages, products, orders, order_items, "
                "document_chunks RESTART IDENTITY CASCADE"
            )
        )


@pytest.fixture
async def session(session_factory: SessionFactory) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session


@pytest.fixture
async def seeded(session: AsyncSession) -> None:
    products = await seed_products(session)
    await seed_orders(session, products)
    await session.commit()


# --------------------------------------------------------------------------- #
# Aplicación
# --------------------------------------------------------------------------- #


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        log_format="console",
        log_level="WARNING",
        database_url=TEST_DATABASE_URL,
        llm_provider="offline",
        embedding_provider="hashing",
        admin_api_key=SecretStr(ADMIN_KEY),
        telegram_webhook_secret=SecretStr(WEBHOOK_SECRET),
        rag_min_score=0.1,
    )


@pytest.fixture
def chat_model() -> ScriptedChatModel:
    return ScriptedChatModel(responses=[], calls=[])


@pytest.fixture
def telegram() -> FakeTelegram:
    return FakeTelegram()


@pytest.fixture
def container(
    settings: Settings,
    engine: AsyncEngine,
    session_factory: SessionFactory,
    chat_model: ScriptedChatModel,
    telegram: FakeTelegram,
) -> Container:
    embeddings = HashingEmbeddings()
    return Container(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        llm=LLMClient(chat_model, timeout_seconds=5),
        embeddings=embeddings,
        retriever=build_retriever(settings, session_factory, embeddings),
        telegram=telegram,
    )


@pytest.fixture
async def client(container: Container) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(container)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def docs_dir() -> Path:
    return BASE_DIR / "data" / "docs"
