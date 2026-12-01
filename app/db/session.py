"""Motor y fábrica de sesiones async de SQLAlchemy."""

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

SessionFactory = async_sessionmaker[AsyncSession]


def create_engine(database_url: str, **kwargs: object) -> AsyncEngine:
    # pool_pre_ping evita errores con conexiones que el proveedor cerró por inactividad.
    return create_async_engine(database_url, pool_pre_ping=True, **kwargs)  # type: ignore[arg-type]


def create_session_factory(engine: AsyncEngine) -> SessionFactory:
    # expire_on_commit=False: los objetos siguen usables después del commit
    # sin disparar consultas implícitas (que en async fallarían).
    return async_sessionmaker(engine, expire_on_commit=False)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Dependencia de FastAPI: una sesión por request."""
    session_factory: SessionFactory = request.app.state.container.session_factory
    async with session_factory() as session:
        yield session
