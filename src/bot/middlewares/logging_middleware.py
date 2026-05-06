"""Logging middleware for aiogram — logs all incoming updates."""
from typing import Callable, Awaitable, Any
from aiogram import BaseMiddleware
from aiogram.types import TelegramObject, Message
from loguru import logger

class LoggingMiddleware(BaseMiddleware):
    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if isinstance(event, Message):
            user = event.from_user
            logger.info(
                f"[{user.id}] @{user.username or 'unknown'}: "
                f"{(event.text or '')[:100]}"
            )
        result = await handler(event, data)
        return result