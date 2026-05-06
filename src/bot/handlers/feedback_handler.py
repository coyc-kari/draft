"""Callback handler for 👍/👎 inline buttons."""
import httpx
import os
from aiogram import Router
from aiogram.types import CallbackQuery
from loguru import logger

from src.bot.notifier import notify_negative_feedback

router = Router()
API_URL = os.getenv("API_URL", "http://localhost:8000")

@router.callback_query(lambda c: c.data and c.data.startswith("feedback:"))
async def handle_feedback(callback: CallbackQuery, bot=None):
    try:
        _, query_log_id, rating_str = callback.data.split(":")
        rating = int(rating_str)
    except Exception:
        await callback.answer("Ошибка обработки отзыва")
        return
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                f"{API_URL}/feedback",
                json={
                    "query_log_id": query_log_id,
                    "rating": rating,
                    "user_id": str(callback.from_user.id),
                },
            )
    except Exception as e:
        logger.error(f"Feedback API call failed: {e}")
        await callback.answer("Не удалось сохранить отзыв")
        return
    
    emoji = "👍" if rating == 1 else "👎"
    await callback.answer(f"{emoji} Спасибо за отзыв!")
    
    # Remove keyboard after feedback
    try:
        await callback.message.edit_reply_markup(reply_markup=None)
    except Exception:
        pass
    
    # Notify admins on negative feedback
    if rating == -1 and bot:
        question = ""
        if callback.message.reply_to_message:
            question = callback.message.reply_to_message.text or ""
        answer = callback.message.text or ""
        await notify_negative_feedback(bot, question, answer, callback.from_user.username)