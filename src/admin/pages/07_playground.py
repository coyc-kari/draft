"""Playground — интерактивный чат с RAG-пайплайном."""
import streamlit as st
import sys
from pathlib import Path
import asyncio

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Playground", layout="wide")
st.title("🎮 Playground")

st.markdown("Задайте вопрос и посмотрите полный RAG-пайплайн в действии.")

# ── Параметры ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Параметры")
    top_k = st.slider("Top-K", 1, 20, 5)
    show_context = st.checkbox("Показать контекст", value=True)
    show_sources = st.checkbox("Показать источники", value=True)
    show_debug = st.checkbox("Debug info", value=False)

# ── История чата ─────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Ввод вопроса ─────────────────────────────────────────────────────
question = st.chat_input("Задайте вопрос...")

if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Поиск и генерация..."):
            try:
                from src.api.dependencies import get_retrieval_pipeline, get_answer_generator

                pipeline = get_retrieval_pipeline()
                generator = get_answer_generator()

                retrieval_result = pipeline.run(question, top_k=top_k)
                chunks = retrieval_result.get("results", [])
                debug = retrieval_result.get("debug", {})

                answer = asyncio.run(generator.generate(question, chunks))

                st.markdown(answer.text)

                if show_sources and answer.sources:
                    st.markdown("---\n**📎 Источники:**")
                    for s in answer.sources[:3]:
                        if s.get("url"):
                            st.markdown(f"• [{s.get('title', 'Источник')}]({s['url']})")
                        elif s.get("title"):
                            st.markdown(f"• {s['title']}")

                if show_context and chunks:
                    with st.expander(f"📄 Контекст ({len(chunks)} чанков)"):
                        for i, r in enumerate(chunks):
                            text = getattr(r, "text", str(r))
                            score = getattr(r, "score", None)
                            meta = getattr(r, "metadata", {}) or {}
                            score_str = f" | score={score:.4f}" if score else ""
                            st.markdown(f"**[{i+1}]{score_str}** {meta.get('title','')}")
                            st.write(text[:400] + "..." if len(text) > 400 else text)

                if show_debug and debug:
                    with st.expander("🐛 Debug"):
                        st.json(debug)

                st.session_state.chat_history.append({"role": "assistant", "content": answer.text})

            except Exception as e:
                error_msg = f"⚠️ Ошибка: {e}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

if st.button("🗑️ Очистить историю"):
    st.session_state.chat_history = []
    st.rerun()
