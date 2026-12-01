# Atajos de desarrollo. Uso: make <objetivo>
.PHONY: help install up down logs bootstrap simulate run test test-docker lint format typecheck check webhook

help:  ## Muestra esta ayuda
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## Crea el entorno virtual e instala dependencias de desarrollo
	python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"

up:  ## Levanta app + PostgreSQL con Docker
	docker compose up --build -d

down:  ## Detiene los contenedores
	docker compose down

logs:  ## Muestra los logs de la app
	docker compose logs -f app

bootstrap:  ## Corre migraciones, seed e ingesta de documentos dentro del contenedor
	docker compose run --rm app bootstrap

simulate:  ## Simula una conversación contra la app levantada
	.venv/bin/python -m scripts.simulate_conversation

run:  ## Corre la API localmente con recarga automática
	.venv/bin/uvicorn app.main:app --reload

test:  ## Corre los tests (requiere PostgreSQL: make up o docker compose up -d db)
	.venv/bin/pytest -q

test-docker:  ## Corre lint, tipos y tests dentro de Docker
	docker compose --profile test run --build --rm tests

lint:  ## Linter y formato
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format:  ## Formatea el código
	.venv/bin/ruff check --fix . && .venv/bin/ruff format .

typecheck:  ## Chequeo de tipos
	.venv/bin/mypy app scripts

check: lint typecheck test  ## Todo lo que corre la CI

webhook:  ## Registra el webhook en Telegram (usa PUBLIC_BASE_URL del .env)
	.venv/bin/python -m scripts.set_webhook
