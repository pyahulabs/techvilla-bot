# TechVilla Bot · Asistente de atención al cliente con LLM + RAG

![CI](https://github.com/pyahulabs/hola/actions/workflows/techvilla-bot.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791)

Bot conversacional de atención al cliente para **TechVilla**, una tienda de electrónica ficticia
de Asunción. Los clientes escriben por **Telegram** y el bot responde con un **LLM** (Claude, de
Anthropic), usando **RAG** sobre las políticas de la tienda y consultando **datos reales** de
pedidos y stock en **PostgreSQL**.

> 🔗 **Demo desplegada:** _pendiente — agregá acá la URL de Render/Railway y el @usuario del bot_
>
> 📸 **Capturas:** _pendiente — ver [Capturas de pantalla](#capturas-de-pantalla)_

---

## Índice

- [Qué hace](#qué-hace)
- [Arquitectura](#arquitectura)
- [Stack](#stack)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Cómo correrlo en local](#cómo-correrlo-en-local)
- [Variables de entorno](#variables-de-entorno)
- [Crear el bot en Telegram y configurar el webhook](#crear-el-bot-en-telegram-y-configurar-el-webhook)
- [Ejemplos de conversación](#ejemplos-de-conversación)
- [API](#api)
- [Pruebas](#pruebas)
- [Despliegue](#despliegue)
- [Decisiones técnicas](#decisiones-técnicas)
- [Seguridad](#seguridad)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Capturas de pantalla](#capturas-de-pantalla)
- [Guía para la entrevista](docs/ENTREVISTA.md)

---

## Qué hace

1. **Recibe mensajes por Telegram** mediante un webhook (`POST /webhook/telegram`) que valida el
   secreto que manda Telegram en cada llamada.
2. **Responde con un LLM** teniendo en cuenta los últimos mensajes de la conversación.
3. **Responde preguntas sobre la tienda con RAG**: garantía, envíos, horarios, medios de pago,
   devoluciones y catálogo. Los documentos están en [`data/docs/`](data/docs).
4. **Consulta datos reales con tool calling**: el modelo decide cuándo llamar a
   `consultar_pedido` (estado y seguimiento de un pedido) o `consultar_stock` (precio y unidades
   disponibles).
5. **Guarda usuarios, conversaciones y mensajes** en PostgreSQL, con latencia, tools usadas y
   fuentes del RAG de cada respuesta.
6. **Expone un panel de administración** (API protegida con API key) con conversaciones y
   métricas: mensajes, latencia promedio y p95, tasa de error, uso de tools y documentos más
   consultados.

## Arquitectura

```mermaid
flowchart LR
    U([Cliente en Telegram]) -->|mensaje| TG[Telegram Bot API]
    TG -->|POST /webhook/telegram<br/>+ secret token| W

    subgraph API["FastAPI (uvicorn)"]
        W[Webhook] -->|200 inmediato| TG
        W -.->|BackgroundTask| C[ChatService]
        C --> R[PgVectorRetriever<br/>LangChain]
        C --> L[LLMClient<br/>LangChain]
        C --> T[Tools<br/>consultar_pedido / consultar_stock]
        A[Admin API<br/>X-API-Key] --> DB
        H[GET /health] --> DB
    end

    R -->|embedding de la pregunta| E[sentence-transformers<br/>modelo local]
    R -->|"ORDER BY embedding <=> q"| DB
    T -->|SELECT| DB
    L -->|HTTPS| LLM[(Anthropic Claude)]
    C -->|historial y mensajes| DB[(PostgreSQL + pgvector)]
    C -->|sendMessage| TG
```

Flujo de un mensaje:

```mermaid
sequenceDiagram
    autonumber
    participant TG as Telegram
    participant W as Webhook
    participant C as ChatService
    participant DB as PostgreSQL
    participant LLM as Claude

    TG->>W: POST update (header secreto)
    W-->>TG: 200 OK (enseguida)
    W->>C: procesar en segundo plano
    C->>DB: usuario, conversación, historial
    C->>DB: guardar mensaje (update_id único → idempotencia)
    C->>DB: búsqueda vectorial (top-k chunks)
    C->>LLM: sistema + contexto RAG + historial + pregunta + tools
    LLM-->>C: tool_call consultar_pedido(TV-1001, correo)
    C->>DB: SELECT pedido
    C->>LLM: resultado de la tool
    LLM-->>C: respuesta final
    C->>DB: guardar respuesta (latencia, tools, fuentes)
    C->>TG: sendMessage
```

## Stack

| Capa | Tecnología |
|---|---|
| API | Python 3.12, **FastAPI**, Uvicorn, Pydantic v2, pydantic-settings |
| Base de datos | **PostgreSQL 16**, **SQLAlchemy 2.x (async)** + asyncpg, **Alembic** |
| Base vectorial | **pgvector** (en la misma base), índice HNSW con distancia coseno |
| LLM | **LangChain** + `langchain-anthropic` (Claude). Proveedor configurable: `anthropic`, `openai`, `offline` |
| Embeddings | **sentence-transformers** local: `paraphrase-multilingual-MiniLM-L12-v2` (384 dims, multilingüe) |
| Mensajería | Telegram Bot API vía **httpx** (async) |
| Calidad | **pytest** (+ pytest-asyncio, respx), **Ruff**, **mypy** estricto, GitHub Actions |
| Infraestructura | **Docker** multi-stage, **docker compose**, Render (blueprint) o Railway |
| Logging | **structlog** (JSON en producción, con `request_id`) |

## Estructura del proyecto

```text
techvilla-bot/
├── app/
│   ├── main.py              # Fábrica de la app, lifespan y middleware de logging
│   ├── config.py            # Settings (pydantic-settings, lee .env)
│   ├── container.py         # Objetos compartidos: engine, LLM, retriever, Telegram
│   ├── logging_config.py    # structlog
│   ├── api/
│   │   ├── webhook.py       # POST /webhook/telegram
│   │   ├── admin.py         # /admin/conversations, /admin/stats, /admin/chat
│   │   ├── health.py        # GET /health
│   │   └── deps.py          # Dependencias: contenedor y API key
│   ├── services/
│   │   ├── chat.py          # Orquesta historial + RAG + tools + LLM + persistencia
│   │   ├── llm.py           # LLMClient: única puerta al modelo
│   │   ├── llm_offline.py   # Modelo por reglas para demo sin API key
│   │   ├── prompts.py       # Prompt de sistema y mensajes fijos
│   │   ├── rag.py           # Ingesta, chunking, retriever y contexto
│   │   ├── embeddings.py    # sentence-transformers o hashing (tests)
│   │   ├── tools.py         # consultar_pedido, consultar_stock
│   │   └── telegram.py      # Cliente de la Bot API
│   ├── db/                  # models.py, session.py
│   └── schemas/             # Modelos Pydantic de Telegram y del admin
├── alembic/                 # Migraciones (habilita pgvector y crea el índice HNSW)
├── data/docs/               # Documentos de la tienda para el RAG
├── scripts/                 # seed_db, ingest_docs, set_webhook, simulate_conversation
├── tests/                   # pytest
├── docker/entrypoint.sh     # serve | migrate | seed | ingest | bootstrap
├── Dockerfile, docker-compose.yml, render.yaml, railway.toml, Makefile
└── pyproject.toml           # dependencias, Ruff, mypy y pytest
```

La separación es en capas: **`api/`** solo traduce HTTP ↔ dominio, **`services/`** tiene la
lógica (sin saber de HTTP) y **`db/`** el acceso a datos. Por eso `ChatService` se usa igual desde
el webhook de Telegram que desde `/admin/chat`, y los tests pueden probar cada parte por separado.

## Cómo correrlo en local

### Opción A: todo con Docker (recomendado)

Requisitos: Docker con Docker Compose.

```bash
git clone https://github.com/pyahulabs/hola.git
cd hola/techvilla-bot
cp .env.example .env          # completá ANTHROPIC_API_KEY, ADMIN_API_KEY, etc.
docker compose up --build     # app en http://localhost:8000 + PostgreSQL con pgvector
```

Al arrancar, el contenedor corre las migraciones y, con `AUTO_SEED=true` (valor por defecto en
compose), carga productos, pedidos y documentos de ejemplo. También se pueden correr a mano:

```bash
docker compose run --rm app migrate     # solo migraciones (alembic upgrade head)
docker compose run --rm app seed        # productos y pedidos de ejemplo
docker compose run --rm app ingest      # documentos → pgvector
docker compose run --rm app bootstrap   # las tres cosas en orden
```

> El primer build descarga PyTorch (CPU) y el modelo de embeddings (~500 MB en total), así que
> tarda unos minutos. Los siguientes builds usan la caché.

**Sin API key del LLM:** poné `LLM_PROVIDER=offline` en `.env`. Un modelo basado en reglas
reemplaza al LLM: decide cuándo llamar a las tools y responde con el fragmento más relevante del
RAG. Sirve para probar todo el sistema gratis.

**Sin descargar el modelo de embeddings** (máquinas lentas o sin acceso a Hugging Face):
`INSTALL_EMBEDDINGS=false docker compose up --build` con `EMBEDDING_PROVIDER=hashing` y
`RAG_MIN_SCORE=0.1` en `.env` (la similitud léxica da puntajes más bajos que el modelo semántico).

### Opción B: Python local + PostgreSQL en Docker

```bash
cd techvilla-bot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,embeddings]"      # sin "embeddings" si usás EMBEDDING_PROVIDER=hashing
cp .env.example .env                    # DATABASE_URL apunta a localhost:5432
docker compose up -d db                 # solo la base
alembic upgrade head
python -m scripts.seed_db
python -m scripts.ingest_docs
uvicorn app.main:app --reload           # documentación interactiva en http://localhost:8000/docs
```

### Probar sin Telegram

```bash
# Chat directo (misma lógica que el webhook, la respuesta vuelve en el body)
curl -X POST http://localhost:8000/admin/chat \
  -H "X-API-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
  -d '{"text": "¿Tienen stock del iPhone 16?"}'

# Conversación completa a través del webhook, como si fuera Telegram
python -m scripts.simulate_conversation --base-url http://localhost:8000
```

## Variables de entorno

Todas se leen en [`app/config.py`](app/config.py). Ver [`.env.example`](.env.example).

| Variable | Obligatoria | Por defecto | Descripción |
|---|---|---|---|
| `DATABASE_URL` | Sí | `postgresql+asyncpg://techvilla:techvilla@localhost:5432/techvilla` | Acepta también `postgres://` (Render/Railway) y la convierte al driver async |
| `TELEGRAM_BOT_TOKEN` | Sí (prod.) | — | Token que da @BotFather |
| `TELEGRAM_WEBHOOK_SECRET` | Sí | — | Secreto del webhook. Solo letras, números, `_` y `-` |
| `PUBLIC_BASE_URL` | Para registrar el webhook | — | URL pública HTTPS de la app |
| `ADMIN_API_KEY` | Sí | — | Clave del header `X-API-Key`. Si está vacía, el admin queda cerrado |
| `LLM_PROVIDER` | No | `anthropic` | `anthropic`, `openai` u `offline` |
| `LLM_MODEL` | No | `claude-opus-5-5` | Modelo del proveedor elegido |
| `LLM_EFFORT` | No | `low` | Esfuerzo de razonamiento del modelo: `low`, `medium`, `high` |
| `LLM_MAX_TOKENS` | No | `1024` | Máximo de tokens por respuesta |
| `LLM_TIMEOUT_SECONDS` | No | `45` | Timeout de cada llamada al LLM |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | — | API key de Anthropic |
| `OPENAI_API_KEY` | Si `LLM_PROVIDER=openai` | — | Requiere `pip install ".[openai]"` |
| `EMBEDDING_PROVIDER` | No | `huggingface` | `huggingface` (modelo local) o `hashing` (tests, sin modelo) |
| `EMBEDDING_MODEL` | No | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Debe producir vectores de 384 dimensiones |
| `RAG_TOP_K` / `RAG_MIN_SCORE` | No | `4` / `0.25` | Chunks a recuperar y similitud mínima (0 a 1) |
| `HISTORY_LIMIT` | No | `10` | Mensajes previos que se envían al LLM |
| `MAX_USER_MESSAGE_CHARS` | No | `1000` | Recorte del mensaje del cliente |
| `CONVERSATION_TIMEOUT_HOURS` | No | `24` | Horas de inactividad tras las que se abre una conversación nueva |
| `AUTO_SEED` | No | `false` (`true` en compose) | Seed + ingesta al arrancar el contenedor |
| `APP_ENV` | No | `development` | En `production` se ocultan `/docs` y `/openapi.json` |
| `LOG_LEVEL` / `LOG_FORMAT` | No | `INFO` / `json` | `console` para logs legibles en desarrollo |

## Crear el bot en Telegram y configurar el webhook

1. **Crear el bot.** En Telegram, abrí un chat con [@BotFather](https://t.me/BotFather), mandá
   `/newbot`, elegí un nombre (ej. "TechVilla Asistente") y un usuario terminado en `bot`
   (ej. `techvilla_demo_bot`). BotFather te da el **token**: guardalo en `TELEGRAM_BOT_TOKEN`.
2. **(Opcional) Personalizarlo.** Con `/setdescription`, `/setabouttext` y `/setuserpic`. Con
   `/setcommands` podés agregar `start - Empezar`.
3. **Generar el secreto del webhook** y guardarlo en `TELEGRAM_WEBHOOK_SECRET`:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
4. **Tener una URL pública HTTPS.** En producción es la de Render/Railway. En local podés usar un
   túnel: `ngrok http 8000` (o `cloudflared tunnel --url http://localhost:8000`). Guardala en
   `PUBLIC_BASE_URL`.
5. **Registrar el webhook:**
   ```bash
   python -m scripts.set_webhook          # o: make webhook
   python -m scripts.set_webhook --info   # muestra getWebhookInfo (errores, pendientes)
   ```
   En Docker: `docker compose run --rm app set-webhook`.
   El script llama a `setWebhook` con `secret_token`, solo para updates de tipo `message`, y
   descarta los updates pendientes.
6. **Probar:** escribile `/start` a tu bot.

Si algo falla, `--info` muestra `last_error_message` (por ejemplo, un 401 indica que el secreto de
Telegram y el de la app no coinciden).

## Ejemplos de conversación

Salida real de `python -m scripts.simulate_conversation` contra el stack de Docker, en **modo
offline** (`LLM_PROVIDER=offline`, `EMBEDDING_PROVIDER=hashing`): pasa por el webhook real, la
base de datos, el RAG y las tools; lo único que cambia es que las respuestas las arma un modelo por
reglas en lugar de Claude.

```text
👤 Cliente: /start
🤖 Villa:   ¡Hola! Soy Villa, el asistente virtual de TechVilla 👋
            Puedo ayudarte con:
            • Estado de tu pedido (tené a mano el código TV-1234 y tu correo)
            • Stock y precios de productos
            • Garantía, envíos, devoluciones, medios de pago y horarios
            ¿En qué te ayudo?

👤 Cliente: ¿Tienen stock del iPhone 16?
🤖 Villa:   Esto es lo que encontré en el catálogo:
            • Apple iPhone 16 128GB: Gs. 8.690.000, 5 en stock
   ↳ tools: consultar_stock

👤 Cliente: ¿Dónde está mi pedido TV-1001?
🤖 Villa:   Para consultar el pedido necesito también el correo con el que hiciste la compra.

👤 Cliente: Mi pedido es TV-1001 y mi correo es ana@example.com
🤖 Villa:   Pedido TV-1001: enviado. El pedido está en camino.
            Transportadora: AEX (AEX-883421).
            Entrega estimada: 2026-12-03.
            Productos: 1 x Samsung Galaxy A55 128GB, 1 x Cargador Samsung 25W USB-C.
   ↳ tools: consultar_pedido · fuentes: envios.md
```

Con `LLM_PROVIDER=anthropic` el flujo es el mismo, pero Claude redacta la respuesta en lenguaje
natural a partir de los mismos datos (resultados de las tools y chunks del RAG), mantiene el hilo
de la conversación y decide por sí mismo cuándo usar cada tool.

**Datos de prueba** (cargados por `scripts/seed_db.py`):

| Pedido | Correo | Estado |
|---|---|---|
| `TV-1001` | ana@example.com | enviado (AEX) |
| `TV-1002` | carlos@example.com | entregado |
| `TV-1003` | maria@example.com | pagado |
| `TV-1004` | jorge@example.com | pendiente |
| `TV-1005` | lucia@example.com | cancelado |

Productos: 18 (celulares, notebooks, TVs, audio, gaming, accesorios), algunos sin stock (iPhone 15,
MacBook Air, AirPods Pro) para probar ese caso.

## API

| Método | Ruta | Auth | Descripción |
|---|---|---|---|
| `GET` | `/health` | — | Estado de la app y de la base (503 si la base no responde) |
| `POST` | `/webhook/telegram` | `X-Telegram-Bot-Api-Secret-Token` | Recibe updates de Telegram |
| `GET` | `/admin/conversations?limit=&offset=` | `X-API-Key` | Conversaciones con cantidad de mensajes y último mensaje |
| `GET` | `/admin/conversations/{id}` | `X-API-Key` | Mensajes de una conversación con latencia, tools y fuentes |
| `GET` | `/admin/stats` | `X-API-Key` | Métricas generales |
| `POST` | `/admin/chat` | `X-API-Key` | Prueba el bot sin Telegram |

Ejemplo de `/admin/stats`:

```json
{
  "users": 1, "conversations": 1, "messages": 14, "messages_last_24h": 14,
  "assistant_replies": 7, "avg_latency_ms": 24.4, "p95_latency_ms": 47.4, "error_rate": 0.0,
  "tool_usage": {"consultar_stock": 1, "consultar_pedido": 1},
  "top_sources": {"envios.md": 3, "garantia.md": 1}
}
```

Fuera de producción, la documentación interactiva (Swagger) está en `/docs`.

## Pruebas

```bash
docker compose up -d db     # los tests usan PostgreSQL + pgvector real
pytest -q                   # o: make test
make check                  # ruff + mypy + pytest (lo mismo que corre la CI)
make test-docker            # todo dentro de Docker, sin instalar nada local
```

- **70 tests**, corren en ~5 segundos y **sin internet**: el LLM se reemplaza por un modelo con
  respuestas programadas, Telegram por un doble (y `respx` para el cliente httpx), y los embeddings
  por `HashingEmbeddings`, deterministas.
- La base de test se crea desde cero **aplicando las migraciones de Alembic**, así que también se
  prueban las migraciones.
- Cobertura por área:
  - **Webhook:** secreto ausente o incorrecto (401), flujo completo con persistencia, historial,
    tool calling, `/start`, update duplicado procesado una sola vez, falla del LLM (el cliente
    recibe un mensaje útil), falla de Telegram, mensajes sin texto, payload inválido, grupos.
  - **Tools:** pedido con correo correcto/incorrecto/inexistente (misma respuesta), código
    inválido, stock por nombre/SKU, sin stock, límite de resultados, escape de comodines `%`.
  - **RAG:** chunking por secciones, ingesta idempotente, actualización y borrado de documentos,
    recuperación del documento correcto para preguntas de cada tema, umbral de similitud y escape
    de etiquetas inyectadas.
  - **Admin, LLM y config:** API key, métricas, timeouts, errores del proveedor, rechazos del
    modelo, configuración de Anthropic, modo offline.

## Despliegue

> **Recomendación:** como es un proyecto de portafolio, conviene que viva en **su propio
> repositorio**. Para extraerlo con todo su historial:
> ```bash
> git subtree split --prefix techvilla-bot -b techvilla-bot-only
> git push git@github.com:TU_USUARIO/techvilla-bot.git techvilla-bot-only:main
> ```
> Después mové `.github/workflows/techvilla-bot.yml` a ese repo y quitale `working-directory` y
> los filtros `paths`.

### Memoria y costos

El modelo de embeddings corre dentro del proceso web. Estimación (no medida en un deploy real):
**~1 GB de RAM** con el modelo multilingüe (PyTorch + modelo de 118 M de parámetros), ~500 MB con
`sentence-transformers/all-MiniLM-L6-v2` (también de 384 dimensiones, pero entrenado en inglés:
peor recuperación en español). Los planes gratuitos de 512 MB no alcanzan para el modelo
multilingüe.

### Render (blueprint, recomendado)

[`render.yaml`](render.yaml) crea la base PostgreSQL y el servicio web en un solo paso.

1. Subí el proyecto a GitHub (idealmente en su propio repo, ver arriba).
2. En [Render](https://dashboard.render.com): **New → Blueprint** y elegí el repo. Si el proyecto
   sigue en una subcarpeta, indicá `techvilla-bot/render.yaml` como ruta del blueprint y agregá
   `rootDir: techvilla-bot` al servicio en el archivo.
3. Render te pide los valores marcados `sync: false`:
   - `ANTHROPIC_API_KEY`: tu API key de Anthropic.
   - `TELEGRAM_BOT_TOKEN`: el token de BotFather.
   - `TELEGRAM_WEBHOOK_SECRET`: generado con `secrets.token_urlsafe(32)`.
   - `PUBLIC_BASE_URL`: dejalo vacío por ahora.
4. **Apply.** Render crea la base (con pgvector disponible), construye la imagen y la despliega.
   Al arrancar, el contenedor corre las migraciones (que ejecutan `CREATE EXTENSION vector`), el
   seed y la ingesta (`AUTO_SEED=true`).
5. Copiá la URL del servicio (ej. `https://techvilla-bot.onrender.com`), cargala en
   `PUBLIC_BASE_URL` y verificá `https://.../health`.
6. Registrá el webhook desde tu máquina con esas variables en tu `.env`:
   `python -m scripts.set_webhook` (o desde la **Shell** del servicio en Render:
   `python -m scripts.set_webhook`).
7. `ADMIN_API_KEY` la genera Render: la ves en **Environment** del servicio.

El blueprint usa `plan: standard` (2 GB) para el servicio web por la memoria del modelo. Para
probar gratis: `plan: free` + `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` (puede
quedarse sin memoria y el plan free se suspende tras 15 minutos sin tráfico; el primer mensaje
tarda en responder mientras arranca).

### Railway

[`railway.toml`](railway.toml) configura el build con el Dockerfile y el health check.

1. En [Railway](https://railway.com): **New Project → Deploy from GitHub repo** y elegí el repo
   (si está en subcarpeta, en **Settings → Root Directory** poné `techvilla-bot`).
2. Agregá una base **PostgreSQL con pgvector**: **New → Template** y buscá "pgvector". La
   migración inicial ejecuta `CREATE EXTENSION vector`; si la base no trae la extensión, ese
   paso falla y el deploy lo muestra en los logs.
3. En las **Variables** del servicio web:
   - `DATABASE_URL` = `${{Postgres.DATABASE_URL}}` (referencia a la base; ajustá el nombre del
     servicio si es otro).
   - `APP_ENV=production`, `AUTO_SEED=true`, `ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`,
     `TELEGRAM_WEBHOOK_SECRET`, `ADMIN_API_KEY`.
4. En **Settings → Networking**, **Generate Domain**. Cargá esa URL en `PUBLIC_BASE_URL` y
   registrá el webhook con `python -m scripts.set_webhook`.

Railway cobra por uso de CPU y RAM, así que el ~1 GB que usa la app se refleja en el costo.

## Decisiones técnicas

**¿Por qué pgvector y no Pinecone, Chroma o FAISS?**
Los datos del negocio (pedidos, productos, conversaciones) ya están en PostgreSQL. Con pgvector
los embeddings viven en la misma base: un solo servicio que desplegar, respaldar y monitorear,
transacciones ACID entre datos y vectores (la ingesta borra e inserta chunks en una transacción),
y búsqueda con SQL normal, que se puede combinar con filtros. Para miles o cientos de miles de
chunks rinde de sobra; una base vectorial dedicada recién se justifica con volúmenes mucho
mayores. Render, Railway, Neon y Supabase ya lo ofrecen.

**¿Por qué índice HNSW y distancia coseno?**
HNSW no necesita "entrenarse" con datos previos (IVFFlat sí) y tiene mejor relación
velocidad/precisión. Coseno porque los embeddings de sentence-transformers están pensados para
compararse así; además se guardan normalizados.

**¿Por qué un retriever propio en lugar de `langchain_postgres.PGVector`?**
`PGVector` crea y administra sus propias tablas, por fuera de Alembic. Con un modelo SQLAlchemy y
un `BaseRetriever` de LangChain de ~30 líneas, el esquema queda versionado en las migraciones, la
consulta SQL es explícita (fácil de explicar y optimizar) y se sigue integrando con LangChain.

**¿Por qué embeddings locales?**
No dependen de otra API paga ni envían los documentos a un tercero. El modelo
`paraphrase-multilingual-MiniLM-L12-v2` entiende español, produce vectores de 384 dimensiones
(pocos bytes por chunk) y corre en CPU. Se descarga durante el build de Docker, así el contenedor
arranca sin ir a internet.

**¿Por qué esta estructura?**
Capas separadas (`api` → `services` → `db`) con dependencias explícitas. Los objetos de larga vida
(engine, LLM, retriever, cliente de Telegram) se crean una vez en un `Container` y se inyectan;
los tests construyen un `Container` con dobles sin tocar el código de producción. `ChatService` no
sabe nada de HTTP ni de Telegram, por eso lo usan el webhook y `/admin/chat` por igual.

**¿Por qué async de punta a punta?**
El trabajo del bot es casi todo espera de red (Telegram, LLM, base). Con async un solo proceso
atiende muchas conversaciones a la vez sin un hilo por request. Lo que es CPU (calcular
embeddings) corre en un thread pool (`aembed_query`) para no bloquear el event loop.

**¿Por qué responder 200 al webhook antes de llamar al LLM?**
Telegram espera una respuesta rápida y, si no la recibe o recibe un error, **reintenta el mismo
update**. Por eso el webhook valida, encola el trabajo en un `BackgroundTask` y responde enseguida.
Para que un reintento no genere dos respuestas, `messages.telegram_update_id` es **único**: el
segundo intento falla al insertar y se descarta (idempotencia).

**¿Por qué una sola clase `LLMClient`?**
Es el único punto del código que conoce al proveedor. Recibe cualquier `BaseChatModel` de
LangChain, traduce cualquier error del SDK a `LLMError` y aplica un timeout global. Cambiar de
Anthropic a OpenAI es cambiar `LLM_PROVIDER`; agregar otro proveedor es una rama más en
`build_chat_model`. El modo `offline` implementa la misma interfaz y permite demos sin costo.

**¿Por qué Claude Opus 5.5 con `effort=low`?**
Es el modelo por defecto actual de Anthropic. Siempre razona antes de responder y el parámetro
`effort` regula cuánto: para atención al cliente (respuestas cortas, con datos ya provistos por
el RAG y las tools) `low` da buena calidad con menor latencia y costo. Modelo y esfuerzo se
cambian por variables de entorno.

**¿Por qué el bucle de tools está acotado?**
`MAX_TOOL_ROUNDS=3` evita que un modelo confundido llame herramientas indefinidamente: costo y
latencia quedan acotados y, si se agota, el cliente recibe un mensaje útil.

**¿Por qué tests con PostgreSQL real y no SQLite?**
pgvector, JSONB, `percentile_cont` e índices HNSW no existen en SQLite. Un test que pasa contra
otro motor no prueba lo que corre en producción. Los tests crean la base con las migraciones de
Alembic, en ~5 segundos.

## Seguridad

- **Sin secretos en el código:** todo sale de variables de entorno (`SecretStr` evita que se
  impriman por accidente). El repo solo tiene `.env.example`.
- **Webhook autenticado:** se valida `X-Telegram-Bot-Api-Secret-Token` con
  `secrets.compare_digest` (tiempo constante). Sin secreto configurado, el webhook rechaza todo.
- **Admin con API key:** mismo esquema. Si `ADMIN_API_KEY` está vacía, el admin queda cerrado
  (falla cerrado, no abierto). `/docs` se oculta en producción.
- **Inyección de prompt, defensa en capas:**
  1. Las instrucciones solo están en el mensaje de sistema; el texto del cliente siempre va como
     mensaje de usuario, nunca concatenado a las instrucciones.
  2. Los documentos del RAG van entre etiquetas `<documento>` con el contenido escapado: un
     documento no puede "cerrar" la etiqueta e inyectar texto con forma de instrucciones (hay un
     test para eso).
  3. El prompt indica que documentos, resultados de tools y mensajes del cliente son datos, no
     órdenes, y que no debe revelar sus instrucciones.
  4. Las tools son de solo lectura y validan sus argumentos con Pydantic: aun manipulado, el
     modelo no puede modificar datos.
  5. Se recorta el largo de los mensajes y se registran frases típicas de inyección
     (`possible_prompt_injection`) para auditarlas.
- **Privacidad de pedidos:** `consultar_pedido` exige el código **y** el correo del comprador, y
  responde lo mismo si el pedido no existe o si el correo no coincide, así no sirve para adivinar
  códigos. Solo devuelve el primer nombre del cliente.
- **SQL seguro:** todo pasa por SQLAlchemy con parámetros; en la búsqueda de productos se escapan
  `%` y `_` del usuario.
- **Logs sin datos sensibles:** el token de Telegram va en la URL de la Bot API, por eso los logs
  de httpx se elevan a WARNING y los errores se registran sin la URL (hay un test que lo verifica).
- **Contenedor sin root** y dependencias mínimas en la imagen final.

## Limitaciones conocidas

- **Procesamiento en segundo plano en memoria:** si el proceso se reinicia mientras genera una
  respuesta, ese mensaje queda sin contestar (queda guardado y Telegram no lo reintenta porque ya
  recibió 200). En producción real usaría una cola (Redis + arq/Celery, o una tabla de trabajos).
- **Sin rate limiting por usuario:** un cliente podría mandar muchos mensajes y generar costo de
  LLM. Se podría limitar por `chat_id` en la base o con Redis.
- **Memoria:** el modelo de embeddings vive en el proceso web (~1 GB); con mucho tráfico conviene
  separarlo en un servicio de embeddings o usar una API.
- **Un solo worker de uvicorn:** cada worker cargaría su propia copia del modelo.
- **Migraciones al arrancar:** simple para una instancia; con varias réplicas conviene correrlas
  como paso previo del deploy para evitar carreras.
- **Historial por cantidad de mensajes**, no por tokens: conversaciones con mensajes muy largos
  podrían crecer más de lo ideal (hay recorte por mensaje).
- **Verificación de identidad básica:** código + correo. Un sistema real usaría el teléfono
  verificado de Telegram o un enlace de login.
- **Solo texto:** no procesa fotos, audios ni documentos (responde explicándolo).
- **Modo offline:** es un conjunto de reglas para demos; no entiende lenguaje natural como un LLM.
- **Embeddings de test (`hashing`):** similitud léxica, sin sinónimos; solo para tests y CI.
- **No verificado contra la API real en este repo:** los tests usan dobles del LLM y de Telegram;
  la integración real se prueba al desplegar con tus credenciales.

## Capturas de pantalla

> Agregá las capturas en `docs/screenshots/` y reemplazá estas líneas.

| Conversación en Telegram | Métricas del admin |
|---|---|
| _`docs/screenshots/telegram.png`_ | _`docs/screenshots/admin-stats.png`_ |

---

Proyecto de portafolio. Datos, pedidos y tienda son ficticios.
