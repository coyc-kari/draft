"""Отзывы — просмотр 👍/👎 оценок пользователей."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Отзывы", layout="wide")
st.title("💬 Отзывы пользователей")

try:
    from src.storage.db_client import get_session
    from src.storage.models import Feedback, QueryLog
    from sqlalchemy import select, func
    import pandas as pd

    with get_session() as session:
        # Статистика
        total_pos = session.execute(
            select(func.count(Feedback.id)).where(Feedback.rating == 1)
        ).scalar() or 0
        total_neg = session.execute(
            select(func.count(Feedback.id)).where(Feedback.rating == -1)
        ).scalar() or 0
        total = total_pos + total_neg

    c1, c2, c3 = st.columns(3)
    c1.metric("Всего отзывов", total)
    c2.metric("👍 Позитивных", total_pos)
    c3.metric("👎 Негативных", total_neg)

    if total > 0:
        satisfaction = round(total_pos / total * 100, 1)
        st.progress(total_pos / total, text=f"Удовлетворённость: {satisfaction}%")

    st.divider()

    # Фильтры
    col_rating, col_limit = st.columns(2)
    with col_rating:
        rating_filter = st.selectbox("Оценка", ["Все", "👍 Позитивные", "👎 Негативные"])
    with col_limit:
        limit = st.slider("Показать", 10, 200, 50)

    # Загрузка
    with get_session() as session:
        q = (
            select(Feedback, QueryLog)
            .outerjoin(QueryLog, Feedback.query_log_id == QueryLog.id)
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        if rating_filter == "👍 Позитивные":
            q = q.where(Feedback.rating == 1)
        elif rating_filter == "👎 Негативные":
            q = q.where(Feedback.rating == -1)

        results = session.execute(q).all()

    if results:
        rows = []
        for fb, log in results:
            rows.append({
                "Оценка": "👍" if fb.rating == 1 else "👎",
                "Пользователь": fb.user_id or "—",
                "Вопрос": (log.question[:80] if log else "—"),
                "Ответ": (log.answer[:80] if log and log.answer else "—"),
                "Комментарий": fb.comment or "—",
                "Время": fb.created_at.strftime("%d.%m %H:%M") if fb.created_at else "—",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Отзывов нет")

    # Негативные отзывы для разбора
    if total_neg > 0:
        st.divider()
        st.subheader("🔍 Негативные отзывы для разбора")
        with get_session() as session:
            neg = session.execute(
                select(Feedback, QueryLog)
                .outerjoin(QueryLog, Feedback.query_log_id == QueryLog.id)
                .where(Feedback.rating == -1)
                .order_by(Feedback.created_at.desc())
                .limit(10)
            ).all()

        for fb, log in neg:
            with st.expander(f"❌ {(log.question[:60] if log else 'без вопроса')} — {fb.created_at.strftime('%d.%m') if fb.created_at else ''}"):
                if log:
                    st.markdown(f"**Вопрос:** {log.question}")
                    st.markdown(f"**Ответ:** {log.answer or '—'}")
                st.markdown(f"**Комментарий:** {fb.comment or '—'}")

except Exception as e:
    st.error(f"Не удалось загрузить данные: {e}")

if st.button("🔄 Обновить"):
    st.rerun()
