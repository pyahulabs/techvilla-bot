"""Tests de los endpoints de administración y del health check."""

import httpx
import pytest
from langchain_core.messages import AIMessage

from tests.conftest import ADMIN_KEY, ScriptedChatModel
from tests.test_webhook import HEADERS, make_update

AUTH = {"X-API-Key": ADMIN_KEY}


async def test_health(client: httpx.AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


@pytest.mark.parametrize("path", ["/admin/conversations", "/admin/stats", "/admin/conversations/1"])
async def test_admin_requires_api_key(client: httpx.AsyncClient, path: str):
    assert (await client.get(path)).status_code == 401
    assert (await client.get(path, headers={"X-API-Key": "incorrecta"})).status_code == 401


async def test_conversations_and_detail(client: httpx.AsyncClient, chat_model: ScriptedChatModel):
    chat_model.responses = [AIMessage(content="Hola Ana")]
    await client.post("/webhook/telegram", json=make_update("Hola"), headers=HEADERS)

    listing = (await client.get("/admin/conversations", headers=AUTH)).json()
    assert listing["total"] == 1
    [item] = listing["items"]
    assert item["username"] == "ana_py"
    assert item["message_count"] == 2
    assert item["last_message"] == "Hola Ana"

    detail = (await client.get(f"/admin/conversations/{item['id']}", headers=AUTH)).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]

    missing = await client.get("/admin/conversations/999", headers=AUTH)
    assert missing.status_code == 404


async def test_stats(client: httpx.AsyncClient, chat_model: ScriptedChatModel, seeded: None):
    chat_model.responses = [
        AIMessage(
            content="",
            tool_calls=[{"name": "consultar_stock", "args": {"producto": "ps5"}, "id": "t1"}],
        ),
        AIMessage(content="Hay 6 PS5."),
        RuntimeError("falla"),
    ]
    await client.post("/webhook/telegram", json=make_update("¿Hay PS5?", 1), headers=HEADERS)
    await client.post("/webhook/telegram", json=make_update("Otra", 2), headers=HEADERS)

    stats = (await client.get("/admin/stats", headers=AUTH)).json()
    assert stats["users"] == 1
    assert stats["messages"] == 4
    assert stats["assistant_replies"] == 2
    assert stats["error_rate"] == 0.5
    assert stats["tool_usage"] == {"consultar_stock": 1}
    assert stats["avg_latency_ms"] is not None


async def test_chat_preview_with_offline_model(container, seeded: None):  # type: ignore[no-untyped-def]
    # Usa el modelo offline real (sin LLM falso) para probar el endpoint de punta a punta.
    from app.main import create_app
    from app.services.llm import LLMClient
    from app.services.llm_offline import OfflineChatModel

    container.llm = LLMClient(OfflineChatModel())
    transport = httpx.ASGITransport(app=create_app(container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/admin/chat",
            json={"text": "¿Dónde está mi pedido TV-1002? Mi correo es carlos@example.com"},
            headers=AUTH,
        )
    body = response.json()
    assert response.status_code == 200
    assert body["tools_used"] == ["consultar_pedido"]
    assert "entregado" in body["reply"]
