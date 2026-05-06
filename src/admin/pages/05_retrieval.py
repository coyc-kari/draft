"""Пайплайн → Поиск — тестирование retrieval."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Поиск", layout="wide")
st.title("🔍 Retrieval Pipeline")

# ── Параметры поиска ────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    mode = st.selectbox("Режим поиска", ["hybrid", "dense", "sparse"])
with col2:
    top_k = st.slider("Top-K", 1, 20, 5)
with col3:
    reranker = st.checkbox("Reranker", value=True)

col4 = st.columns(1)[0]
with col4:
    alpha = st.slider("Alpha (dense weight)", 0.0, 1.0, 0.7, 0.05,
                      help="Только для hybrid: 1.0 = только dense, 0.0 = только sparse")

st.divider()

query = st.text_input("🔎 Поисковый запрос", placeholder="Как поступить на программу ФКН?")

if st.button("🔍 Найти", type="primary") and query:
    with st.spinner("Поиск..."):
        try:
            from src.api.dependencies import get_retrieval_pipeline
            pipeline = get_retrieval_pipeline()
            result = pipeline.run(query, top_k=top_k)
            chunks = result.get("results", [])
            debug = result.get("debug", {})

            st.success(f"Найдено {len(chunks)} чанков")

            if debug:
                with st.expander("🐛 Debug info"):
                    st.json(debug)

            for i, r in enumerate(chunks):
                text = getattr(r, "text", str(r))
                meta = getattr(r, "metadata", {}) or {}
                score = getattr(r, "score", None)
                title = meta.get("title") or meta.get("url") or "—"
                score_str = f"{score:.4f}" if score is not None else "—"

                with st.expander(f"[{i+1}] {title[:60]}  |  score={score_str}"):
                    st.write(text)
                    if meta:
                        st.json(meta)

        except Exception as e:
            st.error(f"Ошибка: {e}")

st.divider()
st.subheader("⚙️ Конфигурация пайплайна")

config_path = PROJECT_ROOT / "config" / "retrieval.yaml"
if config_path.exists():
    import yaml
    config = yaml.safe_load(config_path.read_text())
    st.json(config)
else:
    st.info("Файл config/retrieval.yaml не найден — используются значения по умолчанию.")
