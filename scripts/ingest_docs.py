"""Carga los documentos de data/docs al vector store (pgvector). Es idempotente.

Uso: python -m scripts.ingest_docs
"""

import asyncio

from app.config import get_settings
from app.db.session import create_engine, create_session_factory
from app.logging_config import configure_logging, get_logger
from app.services.embeddings import build_embeddings
from app.services.rag import ingest_documents, load_markdown_documents

logger = get_logger(__name__)


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    documents = load_markdown_documents(settings.docs_dir)
    if not documents:
        raise SystemExit(f"No hay documentos .md en {settings.docs_dir}")

    embeddings = build_embeddings(settings)
    engine = create_engine(settings.database_url)
    async with create_session_factory(engine)() as session:
        report = await ingest_documents(
            session, embeddings, documents, settings.chunk_size, settings.chunk_overlap
        )
    await engine.dispose()
    print(
        f"Ingesta terminada: {len(report.ingested)} documentos cargados ({report.chunks} chunks), "
        f"{len(report.skipped)} sin cambios, {len(report.removed)} eliminados."
    )


if __name__ == "__main__":
    asyncio.run(main())
