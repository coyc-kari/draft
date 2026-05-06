"""Пайплайн → Чанкинг — сравнение стратегий нарезки."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Чанкинг", layout="wide")
st.title("✂️ Стратегии чанкинга")

st.markdown("Выберите текст и стратегию — увидите, как документ разбивается на чанки.")

STRATEGIES = ["fixed_size", "recursive", "semantic", "parent_child", "late_chunking"]

col_strategy, col_params = st.columns([1, 2])

with col_strategy:
    strategy = st.selectbox("Стратегия", STRATEGIES)

with col_params:
    if strategy in ("fixed_size", "recursive"):
        chunk_size = st.slider("chunk_size", 100, 2000, 512)
        chunk_overlap = st.slider("chunk_overlap", 0, 300, 64)
        params: dict = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
    elif strategy == "semantic":
        threshold = st.slider("breakpoint_threshold", 0.0, 1.0, 0.5, 0.05)
        params = {"breakpoint_threshold_type": "percentile", "breakpoint_threshold_amount": threshold * 100}
    elif strategy == "parent_child":
        parent_size = st.slider("parent_chunk_size", 256, 4096, 1024)
        child_size = st.slider("child_chunk_size", 64, 1024, 256)
        params = {"parent_chunk_size": parent_size, "child_chunk_size": child_size}
    else:
        params = {}

st.divider()

sample_text = st.text_area(
    "Текст для тестирования",
    value=(
        "НИУ ВШЭ — ведущий исследовательский университет России. "
        "Основан в 1992 году. Расположен в Москве, Санкт-Петербурге, Нижнем Новгороде и Перми.\n\n"
        "Факультет компьютерных наук готовит специалистов в области программной инженерии, "
        "искусственного интеллекта и науки о данных.\n\n"
        "Для поступления необходимо сдать ЕГЭ по математике, русскому языку и информатике."
    ),
    height=150,
)

if st.button("✂️ Разбить на чанки", type="primary"):
    with st.spinner("Обработка..."):
        try:
            from src.chunking.factory import create_chunker
            chunker = create_chunker({"strategy": strategy, **params})
            chunks = chunker.chunk(sample_text)
            st.success(f"Получено {len(chunks)} чанков")
            for i, chunk in enumerate(chunks):
                text = getattr(chunk, "text", str(chunk))
                meta = getattr(chunk, "metadata", {})
                with st.expander(f"Чанк {i + 1} ({len(text)} символов)"):
                    st.write(text)
                    if meta:
                        st.json(meta)
        except Exception as e:
            st.error(f"Ошибка: {e}")

st.divider()
st.subheader("📊 Статистика чанков в индексе")

try:
    from src.storage.db_client import get_session
    from src.storage.models import RawChunk
    from sqlalchemy import select, func
    import pandas as pd

    with get_session() as session:
        rows = session.execute(
            select(
                RawChunk.chunking_strategy,
                func.count(RawChunk.id),
                func.avg(func.length(RawChunk.text)),
            ).group_by(RawChunk.chunking_strategy)
        ).all()

    if rows:
        df = pd.DataFrame(rows, columns=["Стратегия", "Чанков", "Ср. длина (симв)"])
        df["Ср. длина (симв)"] = df["Ср. длина (симв)"].round(0).astype(int)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Чанков в базе нет")
except Exception as e:
    st.warning(f"Не удалось загрузить статистику: {e}")
