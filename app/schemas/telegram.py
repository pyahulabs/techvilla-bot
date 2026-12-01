"""Subconjunto del objeto Update de la Bot API de Telegram que usa el bot.

`extra="ignore"` porque Telegram agrega campos con frecuencia y no queremos
rechazar updates válidos por campos que no nos interesan.
"""

from pydantic import BaseModel, ConfigDict, Field


class TelegramModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class TelegramUser(TelegramModel):
    id: int
    is_bot: bool = False
    first_name: str | None = None
    username: str | None = None


class TelegramChat(TelegramModel):
    id: int
    type: str


class TelegramMessage(TelegramModel):
    message_id: int
    chat: TelegramChat
    from_user: TelegramUser | None = Field(default=None, alias="from")
    text: str | None = None


class TelegramUpdate(TelegramModel):
    update_id: int
    message: TelegramMessage | None = None
