"""Shared logging utilities for the Healthcare RAG API service."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

_CONFIGURED = False


def get_preview_limit() -> int:
    raw = os.getenv("RAG_LOG_PREVIEW_CHARS", "300").strip()
    try:
        return int(raw)
    except ValueError:
        return 300


def preview_text(text: Optional[str], max_chars: Optional[int] = None) -> str:
    """Normalizes whitespace and bounds text length for readable structured logs."""
    if not text:
        return ""
    compact = " ".join(text.split())
    limit = get_preview_limit() if max_chars is None else max_chars
    if limit <= 0 or len(compact) <= limit:
        return compact
    return f"{compact[:limit]}...(+{len(compact) - limit} chars)"


def get_rag_log_dir() -> Optional[Path]:
    if os.getenv("RAG_LOG_TO_FILE", "true").strip().lower() == "false":
        return None
    configured = os.getenv("RAG_LOG_DIR", "").strip()
    if configured:
        return Path(configured)
    default_container_dir = Path("/app/logs")
    if default_container_dir.is_dir():
        return default_container_dir
    return None


def write_pipeline_file_log(stage: str, details: Mapping[str, Any]) -> None:
    """Appends one human-readable structured RAG pipeline record to rag-pipeline-YYYY-MM-DD.log."""
    log_dir = get_rag_log_dir()
    if log_dir is None:
        return
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        log_file = log_dir / f"rag-pipeline-{now.strftime('%Y-%m-%d')}.log"
        pretty_json = json.dumps(details, ensure_ascii=False, indent=2, default=str)
        entry = f"\n=== [{now.isoformat()}] [RAG-API] [{stage}] ===\n{pretty_json}\n"
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(entry)
            fh.flush()
    except OSError:
        # Never fail a RAG request because a log file path is read-only.
        pass


def configure_logging() -> None:
    """Configures stdout logging for `rag_api` once."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level_name = os.getenv("RAG_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    )

    pkg_logger = logging.getLogger("rag_api")
    pkg_logger.setLevel(level)
    pkg_logger.handlers.clear()
    pkg_logger.addHandler(handler)
    pkg_logger.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"rag_api.{name}")
