"""Tests de las tools de pedidos y stock contra la base con datos de ejemplo."""

import json

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.tools import (
    ORDER_NOT_FOUND,
    build_tools,
    consultar_pedido,
    consultar_stock,
    normalize_order_code,
)

pytestmark = pytest.mark.usefixtures("seeded")


# --------------------------------------------------------------------------- #
# consultar_pedido
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("TV-1001", "TV-1001"), ("tv1001", "TV-1001"), (" tv-1001 ", "TV-1001"), ("1001", None),
     ("TV-10", None), ("DROP TABLE", None)],
)  # fmt: skip
def test_normalize_order_code(raw: str, expected: str | None):
    assert normalize_order_code(raw) == expected


async def test_order_found_with_matching_email(session: AsyncSession):
    result = await consultar_pedido(session, "TV-1001", "ANA@example.com")

    assert result["codigo"] == "TV-1001"
    assert result["estado"] == "enviado"
    assert result["transportadora"] == "AEX"
    assert result["cliente"] == "Ana"
    assert {p["nombre"] for p in result["productos"]} == {
        "Samsung Galaxy A55 128GB",
        "Cargador Samsung 25W USB-C",
    }


async def test_order_with_wrong_email_is_not_disclosed(session: AsyncSession):
    result = await consultar_pedido(session, "TV-1001", "otra@example.com")
    assert result == ORDER_NOT_FOUND
    assert "AEX" not in json.dumps(result)


async def test_missing_order_returns_same_message_as_wrong_email(session: AsyncSession):
    # Misma respuesta: el bot no permite averiguar qué códigos existen.
    assert await consultar_pedido(session, "TV-9999", "ana@example.com") == ORDER_NOT_FOUND


async def test_invalid_order_code(session: AsyncSession):
    result = await consultar_pedido(session, "abc", "ana@example.com")
    assert "no es válido" in result["mensaje"]


# --------------------------------------------------------------------------- #
# consultar_stock
# --------------------------------------------------------------------------- #


async def test_stock_by_name(session: AsyncSession):
    result = await consultar_stock(session, "iPhone 16")
    [product] = result["resultados"]
    assert product["nombre"] == "Apple iPhone 16 128GB"
    assert product["stock"] == 5
    assert product["disponible"] is True
    assert product["precio_gs"] == 8_690_000


async def test_stock_reports_out_of_stock(session: AsyncSession):
    [product] = (await consultar_stock(session, "airpods"))["resultados"]
    assert product["stock"] == 0
    assert product["disponible"] is False


async def test_stock_by_sku_and_multiple_results(session: AsyncSession):
    assert (await consultar_stock(session, "ps5"))["resultados"][0]["sku"] == "GAM-SON-PS5"
    names = [p["nombre"] for p in (await consultar_stock(session, "samsung"))["resultados"]]
    assert len(names) == 4
    assert all("Samsung" in name for name in names)
    # "gb" aparece en 7 productos, pero se devuelven como máximo 5.
    assert len((await consultar_stock(session, "gb"))["resultados"]) == 5


async def test_stock_not_found(session: AsyncSession):
    result = await consultar_stock(session, "heladera")
    assert "No encontramos" in result["mensaje"]


async def test_stock_wildcards_are_escaped(session: AsyncSession):
    # Sin escapar, "%" haría coincidir cualquier producto.
    result = await consultar_stock(session, "%%")
    assert "resultados" not in result


# --------------------------------------------------------------------------- #
# Adaptadores de LangChain
# --------------------------------------------------------------------------- #


async def test_langchain_tools_return_json(session: AsyncSession):
    tools = {tool.name: tool for tool in build_tools(session)}
    raw = await tools["consultar_pedido"].ainvoke(
        {"codigo_pedido": "TV-1003", "email": "maria@example.com"}
    )
    assert json.loads(raw)["estado"] == "pagado"


async def test_langchain_tool_validates_arguments(session: AsyncSession):
    tools = {tool.name: tool for tool in build_tools(session)}
    # Argumento demasiado largo: la validación de Pydantic lo rechaza sin tocar la base
    # y el error vuelve como texto para el modelo en lugar de lanzar una excepción.
    result = await tools["consultar_stock"].ainvoke({"producto": "x" * 500})
    assert "error" in str(result).lower() or "100" in str(result)
