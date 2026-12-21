"""Embedding client supporting Ollama `/api/embed` for Healthcare RAG."""

from __future__ import annotations

import os
import time
from typing import List

import httpx

from .log import get_logger, preview_text, write_pipeline_file_log

logger = get_logger("embeddings")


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

    def embed_documents(
        self,
        texts: List[str],
        batch_size: int = 8,
        *,
        _log_summary: bool = True,
    ) -> List[List[float]]:
        if not texts:
            logger.info("Embedding skipped: 0 document texts provided")
            return []
        started = time.perf_counter()
        total_batches = (len(texts) + batch_size - 1) // batch_size
        logger.info(
            "Embedding documents started: model=%s base_url=%s total_chunks=%d batch_size=%d batches=%d",
            self.model,
            self.base_url,
            len(texts),
            batch_size,
            total_batches,
        )
        vectors: List[List[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for batch_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
                batch_started = time.perf_counter()
                batch = texts[start : start + batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                payload = resp.json()
                embeddings = payload.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    logger.error(
                        "Embedding batch failed: model=%s batch=%d/%d expected=%d received=%s",
                        self.model,
                        batch_idx,
                        total_batches,
                        len(batch),
                        len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__,
                    )
                    raise RuntimeError(f"Unexpected Ollama /api/embed response for {self.model}")
                batch_ms = (time.perf_counter() - batch_started) * 1000.0
                dim = len(embeddings[0]) if embeddings and isinstance(embeddings[0], list) else 0
                logger.info(
                    "Embedding batch completed: batch=%d/%d chunks=%d vector_dim=%d elapsed_ms=%.1f",
                    batch_idx,
                    total_batches,
                    len(batch),
                    dim,
                    batch_ms,
                )
                vectors.extend(embeddings)
        total_ms = (time.perf_counter() - started) * 1000.0
        dim = len(vectors[0]) if vectors and isinstance(vectors[0], list) else 0
        sample_vec = [round(float(v), 6) for v in vectors[0][:5]] if vectors else []
        logger.info(
            "Embedding documents finished: model=%s embeddings_created=%d vector_dim=%d total_ms=%.1f",
            self.model,
            len(vectors),
            dim,
            total_ms,
        )
        if _log_summary:
            write_pipeline_file_log(
                "EMBEDDING_DOCUMENTS",
                {
                    "model": self.model,
                    "ollama_url": self.base_url,
                    "embeddings_created": len(vectors),
                    "vector_dim": dim,
                    "batch_size": batch_size,
                    "batches": total_batches,
                    "elapsed_ms": round(total_ms, 2),
                    "sample_vector_first_5_dims": sample_vec,
                },
            )
        return vectors

    def embed_query(self, query: str) -> List[float]:
        started = time.perf_counter()
        logger.info(
            "Embedding query started: model=%s query_chars=%d query=%r",
            self.model,
            len(query),
            preview_text(query),
        )
        result = self.embed_documents([query], batch_size=1, _log_summary=False)
        if not result:
            raise RuntimeError("Failed to generate query embedding")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "Embedding query finished: model=%s vector_dim=%d elapsed_ms=%.1f",
            self.model,
            len(result[0]),
            elapsed_ms,
        )
        write_pipeline_file_log(
            "EMBEDDING_QUERY",
            {
                "model": self.model,
                "ollama_url": self.base_url,
                "query_chars": len(query),
                "query": preview_text(query, max_chars=0),
                "vector_dim": len(result[0]),
                "elapsed_ms": round(elapsed_ms, 2),
                "sample_vector_first_5_dims": [round(float(v), 6) for v in result[0][:5]],
            },
        )
        return result[0]
