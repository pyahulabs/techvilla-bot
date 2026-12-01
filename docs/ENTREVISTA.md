# Guía para defender el proyecto en una entrevista

Preguntas probables y dónde está la respuesta en el código.

## Recorrido de un mensaje (contalo en 1 minuto)

1. Telegram hace `POST /webhook/telegram` → [`app/api/webhook.py`](../app/api/webhook.py) valida
   el header secreto, parsea el update con Pydantic y responde 200 enseguida.
2. Un `BackgroundTask` llama a `ChatService.handle` → [`app/services/chat.py`](../app/services/chat.py):
   busca o crea usuario y conversación, carga el historial, guarda el mensaje (el `update_id`
   único evita duplicados).
3. El retriever ([`app/services/rag.py`](../app/services/rag.py)) calcula el embedding de la
   pregunta y hace `ORDER BY embedding <=> :vector LIMIT k` en pgvector.
4. Se arma el prompt ([`app/services/prompts.py`](../app/services/prompts.py)): sistema + contexto
   + historial + pregunta, y se llama al LLM con las tools disponibles.
5. Si el modelo pide una tool, se ejecuta ([`app/services/tools.py`](../app/services/tools.py)) y
   se le devuelve el resultado; se repite hasta que responda texto (máximo 3 vueltas).
6. Se guarda la respuesta con latencia, tools y fuentes, y se envía con `sendMessage`.

## Preguntas frecuentes

**¿Qué es RAG y por qué lo usaste?**
Retrieval-Augmented Generation: antes de preguntarle al LLM, se buscan los fragmentos de
documentos más parecidos a la pregunta y se le pasan como contexto. Así responde con información
de la tienda (que no estaba en su entrenamiento) y se reducen las alucinaciones, sin reentrenar el
modelo. Actualizar el conocimiento es editar un Markdown y correr la ingesta.

**¿Qué es un embedding?**
Un vector de números (acá 384) que representa el significado de un texto. Textos parecidos quedan
cerca. La "distancia coseno" mide el ángulo entre vectores: 0 = mismo sentido.

**¿Cómo hiciste el chunking y por qué?**
Primero por títulos de Markdown (cada sección es una idea), después por tamaño (~800 caracteres
con solapamiento de 120 para no cortar una idea al medio). A cada chunk se le antepone la ruta de
títulos ("Política de garantía > Plazos") para que tenga sentido aislado.

**¿Qué pasa si Telegram manda el mismo mensaje dos veces?**
La columna `messages.telegram_update_id` es única. El segundo INSERT falla dentro de un savepoint
y se lanza `DuplicateUpdateError`, que el webhook ignora. Test:
`test_duplicate_update_is_processed_once`.

**¿Qué pasa si se cae la API del LLM?**
`LLMClient` convierte cualquier error (o timeout) en `LLMError`. `ChatService` lo atrapa, registra
el error y responde un mensaje fijo con el contacto de soporte. La respuesta se guarda con
`meta.error = true`, que alimenta la tasa de error de `/admin/stats`. Test:
`test_llm_failure_sends_helpful_message`.

**¿Cómo funciona el tool calling?**
Las tools se describen con nombre, descripción y un esquema Pydantic. LangChain las convierte al
formato de la API (`bind_tools`). El modelo no ejecuta nada: devuelve un pedido de llamada
(`tool_calls`) con argumentos; nuestro código lo ejecuta y le devuelve un `ToolMessage`.

**¿Cómo evitás la inyección de prompt?**
No hay una solución perfecta, por eso son capas: instrucciones solo en el sistema, contenido del
usuario y documentos tratados como datos (documentos escapados entre etiquetas), tools de solo
lectura con validación, recorte de longitud y registro de intentos. Lo más importante es el
diseño: aunque engañen al modelo, no puede hacer nada dañino.

**¿Por qué async? ¿Qué pasa con el código bloqueante?**
Casi todo es espera de red. El cálculo de embeddings (CPU) se ejecuta en un thread pool con
`aembed_query` para no bloquear el event loop.

**¿Cómo escalarías esto?**
Cola de trabajos (Redis + arq) en lugar de BackgroundTasks, embeddings en un servicio aparte,
varias réplicas de la API detrás del balanceador, rate limiting por usuario, caché de respuestas
frecuentes, y migraciones como paso previo del deploy.

**¿Cómo testeás algo que depende de un LLM?**
Se inyecta un `BaseChatModel` falso que devuelve respuestas programadas (texto o tool calls) y
guarda lo que recibió. Así se prueba la orquestación de forma determinista y sin internet. La
calidad de las respuestas del LLM real se evaluaría aparte con un set de preguntas y respuestas
esperadas.

**¿Por qué PostgreSQL real en los tests?**
pgvector, JSONB y `percentile_cont` no existen en SQLite. Los tests crean la base aplicando las
migraciones, así también se prueban.
