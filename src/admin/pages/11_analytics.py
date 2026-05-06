"""Аналитика — статистика использования системы."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Аналитика", layout="wide")
st.title("📈 Аналитика")

days = st.slider("Период (дней)", 1, 90, 7)

try:
    from src.storage.db_client import get_session
    from src.storage.models import QueryLog, Feedback
    from sqlalchemy import select, func
    from datetime import datetime, timedelta, timezone
    import pandas as pd

    since = datetime.now(timezone.utc) - timedelta(days=days)

    with get_session() as session:
        # Общие метрики
        total_queries = session.execute(
            select(func.count(QueryLog.id)).where(QueryLog.created_at >= since)
        ).scalar() or 0

        avg_latency = session.execute(
            select(func.avg(QueryLog.latency_ms)).where(QueryLog.created_at >= since)
        ).scalar() or 0

        no_answer_count = session.execute(
            select(func.count(QueryLog.id))
            .where(QueryLog.created_at >= since, QueryLog.no_answer == True)
        ).scalar() or 0

        pos_fb = session.execute(
            select(func.count(Feedback.id))
            .where(Feedback.created_at >= since, Feedback.rating == 1)
        ).scalar() or 0

        neg_fb = session.execute(
            select(func.count(Feedback.id))
            .where(Feedback.created_at >= since, Feedback.rating == -1)
        ).scalar() or 0

    # ── KPI ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего запросов", total_queries)
    c2.metric("Ср. задержка (мс)", f"{int(avg_latency or 0)}")
    c3.metric("Нет ответа", no_answer_count)
    c4.metric("Satisfaction", f"{round(pos_fb / (pos_fb + neg_fb) * 100)}%" if (pos_fb + neg_fb) > 0 else "—")

    st.divider()

    # ── Временной ряд запросов ────────────────────────────────────────
    st.subheader("📅 Запросы по дням")
    try:
        with get_session() as session:
            rows = session.execute(
                select(
                    func.date(QueryLog.created_at).label("day"),
                    func.count(QueryLog.id).label("cnt"),
                ).where(QueryLog.created_at >= since)
                .group_by(func.date(QueryLog.created_at))
                .order_by(func.date(QueryLog.created_at))
            ).all()

        if rows:
            df = pd.DataFrame(rows, columns=["День", "Запросов"])
            df["День"] = pd.to_datetime(df["День"])
            st.line_chart(df.set_index("День")["Запросов"])
        else:
            st.info("Данных нет за выбранный период")
    except Exception as e:
        st.warning(f"График недоступен: {e}")

    # ── Топ вопросов ─────────────────────────────────────────────────
    st.subheader("🔝 Популярные вопросы")
    try:
        with get_session() as session:
            top = session.execute(
                select(QueryLog.question, func.count(QueryLog.id).label("cnt"))
                .where(QueryLog.created_at >= since)
                .group_by(QueryLog.question)
                .order_by(func.count(QueryLog.id).desc())
                .limit(10)
            ).all()

        if top:
            df_top = pd.DataFrame(top, columns=["Вопрос", "Запросов"])
            st.dataframe(df_top, use_container_width=True, hide_index=True)
        else:
            st.info("Нет данных")
    except Exception as e:
        st.warning(f"Не удалось загрузить топ вопросов: {e}")

    # ── Распределение latency ─────────────────────────────────────────
    st.subheader("⏱ Распределение задержки")
    try:
        with get_session() as session:
            latencies = session.execute(
                select(QueryLog.latency_ms)
                .where(QueryLog.created_at >= since, QueryLog.latency_ms.isnot(None))
                .limit(1000)
            ).scalars().all()

        if latencies:
            df_lat = pd.DataFrame({"Задержка (мс)": latencies})
            st.histogram_chart = st.bar_chart(
                df_lat["Задержка (мс)"].value_counts(bins=20).sort_index()
            )
        else:
            st.info("Нет данных о задержках")
    except Exception as e:
        st.warning(f"График задержек недоступен: {e}")

except Exception as e:
    st.error(f"Ошибка загрузки аналитики: {e}")

if st.button("🔄 Обновить"):
    st.rerun()
