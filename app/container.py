"""Objetos de larga vida que comparte toda la aplicación.

Se crean una sola vez al arrancar (en el lifespan de FastAPI) y se guardan en
`app.state.container`. Los tests construyen un Container con dobles (LLM falso,
Telegram falso, embeddings deterministas) sin tocar el código de producción.
"""

from dataclasses import dataclass

import httpx
from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import Settings
from app.db.models import EMBEDDING_DIM
from app.db.session import SessionFactory, create_engine, create_session_factory
from app.services.embeddings import build_embeddings
from app.services.llm import LLMClient
from app.services.rag import PgVectorRetriever
from app.services.telegram import MessageSender, TelegramClient


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    session_factory: SessionFactory
    llm: LLMClient
    embeddings: Embeddings
    retriever: PgVectorRetriever
    telegram: MessageSender
    http_client: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        if self.http_client is not None:
            await self.http_client.aclose()
        await self.engine.dispose()


def check_embedding_dimension(embeddings: Embeddings) -> None:
    dim = len(embeddings.embed_query("prueba"))
    if dim != EMBEDDING_DIM:
        raise ValueError(
            f"El modelo de embeddings produce vectores de {dim} dimensiones y la base espera "
            f"{EMBEDDING_DIM}. Elegí otro modelo o creá una migración nueva."
        )


def build_retriever(
    settings: Settings, session_factory: SessionFactory, embeddings: Embeddings
) -> PgVectorRetriever:
    return PgVectorRetriever(
        session_factory=session_factory,
        embeddings=embeddings,
        k=settings.rag_top_k,
        min_score=settings.rag_min_score,
    )


def build_container(settings: Settings) -> Container:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    embeddings = build_embeddings(settings)
    check_embedding_dimension(embeddings)
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(15.0))
    telegram = TelegramClient(
        http_client,
        bot_token=settings.telegram_bot_token.get_secret_value(),
        api_base=settings.telegram_api_base,
    )
    return Container(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        llm=LLMClient.from_settings(settings),
        embeddings=embeddings,
        retriever=build_retriever(settings, session_factory, embeddings),
        telegram=telegram,
        http_client=http_client,
    )
