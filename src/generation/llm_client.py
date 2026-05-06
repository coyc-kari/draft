import httpx
import os
from typing import AsyncIterator

class OllamaClient:
    def __init__(self, url: str = None, model: str = None, temperature: float = 0.1,
                 max_tokens: int = 1024, top_p: float = 0.9, repeat_penalty: float = 1.1):
        self.url = url or os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
    
    async def generate(self, system: str, user: str) -> str:
        """Non-streaming generation. Returns complete response text."""
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "top_p": self.top_p,
                    "repeat_penalty": self.repeat_penalty,
                },
            }
            resp = await client.post(f"{self.url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]
    
    async def generate_stream(self, system: str, user: str) -> AsyncIterator[str]:
        """Streaming generation. Yields text chunks."""
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{self.url}/api/chat", json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": True,
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
            }) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        import json
                        chunk = json.loads(line)
                        if not chunk.get("done"):
                            yield chunk.get("message", {}).get("content", "")
    
    def generate_sync(self, system: str, user: str) -> str:
        """Sync wrapper for use in notebooks/CLI."""
        import asyncio
        return asyncio.run(self.generate(system, user))
    
    async def ping(self) -> bool:
        """Check if Ollama is available."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False