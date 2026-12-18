"""Document text extraction for PDF, DOCX, and plain/structured text files."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    content_type: Optional[str] = None,
) -> tuple[str, bool]:
    """Returns `(extracted_text, known_type)` for uploaded documents."""
    ext = Path(filename).suffix.lower()
    ctype = (content_type or "").lower()

    if ext == ".pdf" or "pdf" in ctype:
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            return "\n\n".join(p for p in pages if p), True
        except (PdfReadError, ValueError, KeyError, OSError):
            return "", False

    if ext == ".docx" or "wordprocessingml" in ctype:
        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts), True

    if ext in {".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm"} or ctype.startswith(
        "text/"
    ):
        for enc in ("utf-8-sig", "utf-8", "cp1255", "latin-1"):
            try:
                return data.decode(enc), True
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace"), True

    # Fallback attempt for unknown extensions that may still be UTF-8 text
    if not data:
        return "", False
    try:
        return data.decode("utf-8"), True
    except UnicodeDecodeError:
        return "", False


def get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default
