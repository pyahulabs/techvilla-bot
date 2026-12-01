"""RAG: ingesta de documentos, búsqueda semántica en pgvector y armado del contexto."""

import hashlib
import html
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk
from app.db.session import SessionFactory
from app.logging_config import get_logger

logger = get_logger(__name__)

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass(frozen=True)
class SourceDocument:
    source: str  # nombre del archivo
    title: str
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


@dataclass
class IngestReport:
    ingested: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks: int = 0


# --------------------------------------------------------------------------- #
# Carga y chunking
# --------------------------------------------------------------------------- #


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").strip()
    return fallback


def load_markdown_documents(docs_dir: Path) -> list[SourceDocument]:
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append(SourceDocument(path.name, _extract_title(text, path.stem), text))
    return documents


def split_document(doc: SourceDocument, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Divide primero por títulos de Markdown y después por tamaño.

    Cortar por secciones mantiene juntas las ideas relacionadas (p. ej. toda la
    sección "Plazos de garantía"). Cada chunk lleva delante la ruta de títulos
    ("Política de garantía > Plazos") para que el fragmento tenga sentido aislado
    y para que el embedding capture de qué tema se trata.
    """
    by_header = MarkdownHeaderTextSplitter(HEADERS_TO_SPLIT_ON, strip_headers=True).split_text(
        doc.text
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Document] = []
    for section in by_header:
        path = " > ".join(
            section.metadata[name] for _, name in HEADERS_TO_SPLIT_ON if name in section.metadata
        )
        for piece in splitter.split_text(section.page_content):
            content = f"{path}\n{piece}" if path else piece
            chunks.append(Document(page_content=content, metadata={"source": doc.source}))
    return chunks


# --------------------------------------------------------------------------- #
# Ingesta
# --------------------------------------------------------------------------- #


async def _stored_hashes(session: AsyncSession) -> dict[str, str]:
    rows = await session.execute(
        select(DocumentChunk.source, DocumentChunk.document_hash).distinct()
    )
    return {source: doc_hash for source, doc_hash in rows.tuples()}


async def ingest_documents(
    session: AsyncSession,
    embeddings: Embeddings,
    documents: list[SourceDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> IngestReport:
    """Carga los documentos al vector store. Es idempotente.

    Si un archivo no cambió (mismo hash) se saltea; si cambió se reemplazan sus
    chunks; si se borró del directorio se eliminan de la base.
    """
    report = IngestReport()
    stored = await _stored_hashes(session)
    current_sources = {doc.source for doc in documents}

    for source in stored.keys() - current_sources:
        await session.execute(delete(DocumentChunk).where(DocumentChunk.source == source))
        report.removed.append(source)

    for doc in documents:
        if stored.get(doc.source) == doc.content_hash:
            report.skipped.append(doc.source)
            continue
        await session.execute(delete(DocumentChunk).where(DocumentChunk.source == doc.source))
        pieces = split_document(doc, chunk_size, chunk_overlap)
        vectors = await embeddings.aembed_documents([p.page_content for p in pieces])
        session.add_all(
            DocumentChunk(
                source=doc.source,
                title=doc.title,
                chunk_index=index,
                content=piece.page_content,
                document_hash=doc.content_hash,
                embedding=vector,
            )
            for index, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        )
        report.ingested.append(doc.source)
        report.chunks += len(pieces)

    await session.commit()
    logger.info("rag_ingest_done", **report.__dict__)
    return report


# --------------------------------------------------------------------------- #
# Búsqueda
# --------------------------------------------------------------------------- #


class PgVectorRetriever(BaseRetriever):
    """Retriever de LangChain que busca por similitud coseno en PostgreSQL + pgvector."""

    session_factory: SessionFactory
    embeddings: Embeddings
    k: int = 4
    min_score: float = 0.25

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("Usar la versión async: ainvoke()")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        query_vector = await self.embeddings.aembed_query(query)
        distance = DocumentChunk.embedding.cosine_distance(query_vector)
        stmt = select(DocumentChunk, distance.label("distance")).order_by(distance).limit(self.k)
        async with self.session_factory() as session:
            rows = (await session.execute(stmt)).tuples().all()

        documents = []
        for chunk, dist in rows:
            score = 1.0 - float(dist)
            if score < self.min_score:
                continue
            documents.append(
                Document(
                    page_content=chunk.content,
                    metadata={
                        "source": chunk.source,
                        "title": chunk.title,
                        "score": round(score, 3),
                    },
                )
            )
        return documents


def format_context(documents: list[Document]) -> str:
    """Arma el bloque de contexto que va en el prompt de sistema.

    El contenido se escapa (html.escape) para que un documento no pueda "cerrar"
    la etiqueta <documento> e inyectar texto que parezca instrucciones del sistema.
    """
    if not documents:
        return "(No se encontraron documentos relevantes para esta pregunta.)"
    blocks = []
    for doc in documents:
        source = html.escape(str(doc.metadata.get("source", "")), quote=True)
        title = html.escape(str(doc.metadata.get("title", "")), quote=True)
        body = html.escape(doc.page_content, quote=False)
        blocks.append(f'<documento fuente="{source}" titulo="{title}">\n{body}\n</documento>')
    return "\n".join(blocks)
