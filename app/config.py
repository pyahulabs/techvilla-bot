"""Configuración de la aplicación, leída de variables de entorno (y de `.env` en local)."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Aplicación ---
    app_env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # --- Base de datos ---
    database_url: str = "postgresql+asyncpg://techvilla:techvilla@localhost:5432/techvilla"

    # --- Telegram ---
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_webhook_secret: SecretStr = SecretStr("")
    telegram_api_base: str = "https://api.telegram.org"
    public_base_url: str = ""  # URL pública de la app, usada para registrar el webhook

    # --- Administración ---
    admin_api_key: SecretStr = SecretStr("")

    # --- LLM ---
    llm_provider: Literal["anthropic", "openai", "offline"] = "anthropic"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high"] = "low"
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 45.0
    anthropic_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")

    # --- Embeddings y RAG ---
    embedding_provider: Literal["huggingface", "hashing"] = "huggingface"
    # Debe producir vectores de 384 dimensiones (ver EMBEDDING_DIM en app/db/models.py).
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    docs_dir: Path = BASE_DIR / "data" / "docs"
    rag_top_k: int = 4
    rag_min_score: float = 0.25
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Conversación ---
    history_limit: int = Field(default=10, ge=0, le=50)
    max_user_message_chars: int = 1000
    max_tool_rounds: int = 3
    conversation_timeout_hours: int = 24

    @field_validator("database_url")
    @classmethod
    def use_asyncpg_driver(cls, value: str) -> str:
        """Render y Railway entregan `postgres://...`; SQLAlchemy async necesita el driver."""
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+asyncpg://" + value.removeprefix(prefix)
        return value

    @field_validator("telegram_webhook_secret")
    @classmethod
    def check_webhook_secret_charset(cls, value: SecretStr) -> SecretStr:
        # Restricción de Telegram para secret_token en setWebhook.
        secret = value.get_secret_value()
        if secret and not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", secret):
            raise ValueError("TELEGRAM_WEBHOOK_SECRET solo admite letras, números, '_' y '-'")
        return value

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
