"""Admin notifications — sends alerts to configured admin chat IDs."""
import os
import asyncio
from loguru import logger

def _get_admin_ids() -> list[int]:
    raw = os.getenv("TELEGRAM_ADMIN_IDS", "")
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]

async def notify_admins(bot, message: str, notify_all: bool = True):
    """Send message to admin(s). If notify_all=False, only first admin."""
    admin_ids = _get_admin_ids()
    if not admin_ids:
        logger.warning("No admin IDs configured (TELEGRAM_ADMIN_IDS is empty)")
        return
    targets = admin_ids if notify_all else admin_ids[:1]
    for admin_id in targets:
        try:
            await bot.send_message(admin_id, message)
        except Exception as e:
            logger.error(f"Failed to notify admin {admin_id}: {e}")

async def notify_negative_feedback(bot, question: str, answer: str, username: str = None):
    msg = f"👎 *Отрицательная оценка*\n\n"
    if username:
        msg += f"Пользователь: @{username}\n"
    msg += f"Вопрос: {question[:200]}\n\nОтвет: {answer[:200]}"
    await notify_admins(bot, msg)

async def notify_no_answer(bot, question: str, username: str = None):
    msg = f"❓ *Ответ не найден*\n\n"
    if username:
        msg += f"Пользователь: @{username}\n"
    msg += f"Вопрос: {question[:200]}"
    await notify_admins(bot, msg)

async def notify_high_latency(bot, question: str, latency_ms: int, threshold_ms: int = 10000):
    if latency_ms > threshold_ms:
        msg = f"⏱ *Высокое время ответа*: {latency_ms}ms\n\nВопрос: {question[:200]}"
        await notify_admins(bot, msg)