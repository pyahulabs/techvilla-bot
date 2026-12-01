"""Proveedores de embeddings.

- huggingface: modelo local de sentence-transformers (multilingüe, 384 dims). No
  depende de ninguna API paga; el modelo se descarga una vez y corre en CPU.
- hashing: vectoriza por hashing de palabras. Es determinista, no necesita
  internet ni PyTorch y captura coincidencias léxicas: se usa en tests y en
  entornos sin acceso a Hugging Face. No entiende sinónimos.
"""

import hashlib
import math
import re
import unicodedata

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.db.models import EMBEDDING_DIM

_WORD_RE = re.compile(r"\w+")
# Palabras muy frecuentes que no aportan significado a la búsqueda.
_STOPWORDS = frozenset(
    """
    del las los una uno unos unas que con por para como mas pero sus son esta este estos
    esas esos hay tiene tienen puedo puede cual cuales cuanto cuanta cuantos cuantas donde
    cuando hace hacen sobre entre desde hasta muy sin ser fue era
    """.split()  # noqa: SIM905
)


def normalize_text(text: str) -> str:
    """Minúsculas y sin tildes: 'Garantía' y 'garantia' cuentan como la misma palabra."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def _token_features(self, text: str) -> list[str]:
        words = [
            w for w in _WORD_RE.findall(normalize_text(text)) if len(w) > 2 and w not in _STOPWORDS
        ]
        # Prefijos de 5 letras: aproximan la raíz ("envios" y "envio" comparten "envio").
        return words + [w[:5] for w in words if len(w) > 5]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in self._token_features(text):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "hashing":
        return HashingEmbeddings()

    # Import diferido: carga PyTorch, que tarda y ocupa memoria.
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings: Embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        # Vectores normalizados: la distancia coseno se vuelve un producto punto.
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings
