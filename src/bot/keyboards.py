"""Inline keyboard for 👍/👎 feedback."""
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.utils.keyboard import InlineKeyboardBuilder

def feedback_keyboard(query_log_id: str) -> InlineKeyboardMarkup:
    """Create 👍/👎 keyboard with query_log_id encoded in callback data."""
    builder = InlineKeyboardBuilder()
    builder.button(
        text="👍",
        callback_data=f"feedback:{query_log_id}:1"
    )
    builder.button(
        text="👎",
        callback_data=f"feedback:{query_log_id}:-1"
    )
    builder.adjust(2)
    return builder.as_markup()