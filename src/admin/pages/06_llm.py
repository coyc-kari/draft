"""Пайплайн → LLM — настройки Ollama и системный промпт."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="LLM", layout="wide")
st.title("🤖 LLM — Ollama")

# ── Статус Ollama ────────────────────────────────────────────────────
st.subheader("Статус")

import asyncio

async def _ping():
    from src.generation.llm_client import OllamaClient
    return await OllamaClient().ping()

try:
    ok = asyncio.run(_ping())
    st.metric("Ollama", "✅ Online" if ok else "❌ Offline")
except Exception as e:
    st.metric("Ollama", f"❌ {e}")

st.divider()

# ── Параметры модели ─────────────────────────────────────────────────
st.subheader("⚙️ Параметры модели")

import os

col1, col2 = st.columns(2)
with col1:
    ollama_url = st.text_input("Ollama URL", value=os.getenv("OLLAMA_URL", "http://localhost:11434"))
    model_name = st.text_input("Модель", value=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
with col2:
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    max_tokens = st.slider("Max tokens", 128, 4096, 1024)
    top_p = st.slider("Top-P", 0.1, 1.0, 0.9, 0.05)

st.divider()

# ── Системный промпт ─────────────────────────────────────────────────
st.subheader("📝 Системный промпт")

config_path = PROJECT_ROOT / "config" / "generation.yaml"
default_prompt = (
    "Ты — помощник студентов НИУ ВШЭ. Отвечай только на основе предоставленного контекста.\n"
    "Если ответа нет в контексте — скажи об этом явно. Будь точен и краток.\n\n"
    "Контекст:\n{context}"
)

if config_path.exists():
    import yaml
    gen_config = yaml.safe_load(config_path.read_text()) or {}
    current_prompt = gen_config.get("system_prompt", default_prompt)
else:
    current_prompt = default_prompt

new_prompt = st.text_area("Системный промпт", value=current_prompt, height=200)

if st.button("💾 Сохранить конфигурацию"):
    config_path.parent.mkdir(parents=True, exist_ok=True)
    import yaml
    cfg = {}
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text()) or {}
    cfg["system_prompt"] = new_prompt
    cfg["ollama_url"] = ollama_url
    cfg["model"] = model_name
    cfg["temperature"] = temperature
    cfg["max_tokens"] = max_tokens
    cfg["top_p"] = top_p
    config_path.write_text(yaml.dump(cfg, allow_unicode=True, default_flow_style=False))
    st.success("✅ Конфигурация сохранена в config/generation.yaml")

st.divider()

# ── Тест генерации ───────────────────────────────────────────────────
st.subheader("🧪 Тест генерации")

test_question = st.text_input("Вопрос", "Как записаться на ВКР?")
test_context = st.text_area("Контекст (вставьте вручную)", height=100)

if st.button("▶️ Сгенерировать", type="primary"):
    with st.spinner("Генерация..."):
        try:
            from src.generation.llm_client import OllamaClient
            from src.generation.prompt_builder import PromptBuilder

            llm = OllamaClient(url=ollama_url, model=model_name, temperature=temperature, max_tokens=max_tokens)
            pb = PromptBuilder(system_prompt=new_prompt)

            # Build fake chunk list
            class _FakeChunk:
                def __init__(self, text):
                    self.text = text
                    self.metadata = {}

            fake_chunks = [_FakeChunk(test_context)] if test_context else []
            prompt = pb.build(test_question, fake_chunks)
            answer = asyncio.run(llm.generate(prompt["system"], prompt["user"]))
            st.markdown("**Ответ:**")
            st.write(answer)
        except Exception as e:
            st.error(f"Ошибка: {e}")
