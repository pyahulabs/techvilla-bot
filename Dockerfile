# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Etapa 1: dependencias (se cachea mientras pyproject.toml no cambie)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf

# true: instala sentence-transformers (modelo de embeddings local).
# false: imagen liviana, usar EMBEDDING_PROVIDER=hashing (tests/CI).
ARG INSTALL_EMBEDDINGS=true
# Descarga el modelo durante el build: el contenedor arranca sin ir a internet.
ARG PRELOAD_EMBEDDING_MODEL=true
ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
# Herramientas de desarrollo (pytest, ruff, mypy) para el servicio de tests.
ARG INSTALL_DEV=false

RUN python -m venv /opt/venv && mkdir -p /opt/hf
ENV PATH=/opt/venv/bin:$PATH

# PyTorch para CPU: la rueda por defecto de PyPI incluye CUDA y pesa varios GB.
RUN if [ "$INSTALL_EMBEDDINGS" = "true" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi

WORKDIR /build
COPY pyproject.toml .
# Instala solo las dependencias declaradas en pyproject.toml (no el código),
# así cambiar el código no invalida esta capa.
RUN python - "$INSTALL_EMBEDDINGS" "$INSTALL_DEV" > requirements.txt <<'PY'
import sys, tomllib
project = tomllib.load(open("pyproject.toml", "rb"))["project"]
deps = list(project["dependencies"])
extras = project["optional-dependencies"]
if sys.argv[1] == "true":
    deps += extras["embeddings"]
if sys.argv[2] == "true":
    deps += extras["dev"]
print("\n".join(deps))
PY
RUN pip install -r requirements.txt

RUN if [ "$INSTALL_EMBEDDINGS" = "true" ] && [ "$PRELOAD_EMBEDDING_MODEL" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer as S; S('$EMBEDDING_MODEL')"; \
    fi

# ---------------------------------------------------------------------------
# Etapa 2: imagen final (sin compiladores ni archivos de build)
# ---------------------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    PORT=8000

# Usuario sin privilegios: si alguien explotara la app, no sería root en el contenedor.
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/hf /opt/hf
COPY --chown=app:app . .
RUN chmod +x docker/entrypoint.sh

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

ENTRYPOINT ["./docker/entrypoint.sh"]
CMD ["serve"]
