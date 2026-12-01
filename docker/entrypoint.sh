#!/bin/sh
# Punto de entrada del contenedor. Uso: docker compose run --rm app <comando>
set -e

case "$1" in
  serve)
    # Las migraciones son idempotentes: correrlas al arrancar simplifica el deploy.
    alembic upgrade head
    if [ "${AUTO_SEED:-false}" = "true" ]; then
      python -m scripts.seed_db
      python -m scripts.ingest_docs
    fi
    # Un solo worker: el modelo de embeddings ocupa memoria y se cargaría una vez por worker.
    exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
      --proxy-headers --forwarded-allow-ips="*"
    ;;
  migrate)
    exec alembic upgrade head
    ;;
  seed)
    exec python -m scripts.seed_db
    ;;
  ingest)
    exec python -m scripts.ingest_docs
    ;;
  bootstrap)
    alembic upgrade head
    python -m scripts.seed_db
    exec python -m scripts.ingest_docs
    ;;
  set-webhook)
    exec python -m scripts.set_webhook
    ;;
  *)
    exec "$@"
    ;;
esac
