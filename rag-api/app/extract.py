"""Document text extraction for PDF, DOCX, and plain/structured text files."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .log import get_logger, preview_text

logger = get_logger("extract")


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    content_type: Optional[str] = None,
) -> tuple[str, bool]:
    """Returns `(extracted_text, known_type)` for uploaded documents."""
    ext = Path(filename).suffix.lower()
    ctype = (content_type or "").lower()
    logger.info(
        "Extraction started: filename=%s ext=%s content_type=%s bytes=%d",
        filename,
        ext or "<none>",
        ctype or "<none>",
        len(data),
    )

    if ext == ".pdf" or "pdf" in ctype:
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            extracted = "\n\n".join(p for p in pages if p)
            logger.info(
                "Extraction finished (PDF): filename=%s pages=%d non_empty_pages=%d chars=%d preview=%r",
                filename,
                len(reader.pages),
                sum(1 for p in pages if p),
                len(extracted),
                preview_text(extracted),
            )
            return extracted, True
        except (PdfReadError, ValueError, KeyError, OSError) as exc:
            logger.warning("PDF extraction failed: filename=%s error=%s", filename, exc)
            return "", False

    if ext == ".docx" or "wordprocessingml" in ctype:
        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        table_rows = 0
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
                    table_rows += 1
        extracted = "\n".join(parts)
        logger.info(
            "Extraction finished (DOCX): filename=%s paragraphs=%d table_rows=%d chars=%d preview=%r",
            filename,
            len(parts) - table_rows,
            table_rows,
            len(extracted),
            preview_text(extracted),
        )
        return extracted, True

    if ext in {".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm"} or ctype.startswith(
        "text/"
    ):
        for enc in ("utf-8-sig", "utf-8", "cp1255", "latin-1"):
            try:
                extracted = data.decode(enc)
                logger.info(
                    "Extraction finished (text): filename=%s encoding=%s chars=%d preview=%r",
                    filename,
                    enc,
                    len(extracted),
                    preview_text(extracted),
                )
                return extracted, True
            except UnicodeDecodeError:
                continue
        extracted = data.decode("utf-8", errors="replace")
        logger.info(
            "Extraction finished (text fallback replace): filename=%s chars=%d preview=%r",
            filename,
            len(extracted),
            preview_text(extracted),
        )
        return extracted, True

    # Fallback attempt for unknown extensions that may still be UTF-8 text
    if not data:
        logger.warning("Extraction refused (empty unknown file): filename=%s", filename)
        return "", False
    try:
        extracted = data.decode("utf-8")
        logger.info(
            "Extraction finished (utf-8 fallback): filename=%s chars=%d preview=%r",
            filename,
            len(extracted),
            preview_text(extracted),
        )
        return extracted, True
    except UnicodeDecodeError:
        logger.warning("Extraction refused (unsupported binary format): filename=%s", filename)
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
