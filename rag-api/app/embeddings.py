"""Embedding client supporting Ollama `/api/embed` for Healthcare RAG."""

from __future__ import annotations

import os
from typing import List

import httpx


class OllamaEmbeddingClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://ollama:11434").rstrip("/")
        self.model = model or os.getenv("EMBEDDINGS_MODEL") or "qwen3-embedding:0.6b"
        self.timeout = timeout

    def embed_documents(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        if not texts:
            return []
        vectors: List[List[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                payload = resp.json()
                embeddings = payload.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    raise RuntimeError(f"Unexpected Ollama /api/embed response for {self.model}")
                vectors.extend(embeddings)
        return vectors

    def embed_query(self, query: str) -> List[float]:
        result = self.embed_documents([query], batch_size=1)
        if not result:
            raise RuntimeError("Failed to generate query embedding")
        return result[0]
