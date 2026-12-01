"""Dependencias compartidas de los routers."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from app.container import Container

admin_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def require_admin(
    container: ContainerDep, api_key: Annotated[str | None, Depends(admin_key_header)]
) -> None:
    expected = container.settings.admin_api_key.get_secret_value()
    # Si no hay clave configurada el admin queda cerrado (nunca abierto por omisión).
    # compare_digest compara en tiempo constante: no filtra la clave por timing.
    if not expected or not api_key or not secrets.compare_digest(api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="API key inválida")
