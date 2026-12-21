"""Language-aware clinical sentence segmentation.

Protects dosage units, decimal numbers, ICD diagnosis codes, and clinical
abbreviations so clinical instructions are never broken mid-sentence.
"""

from __future__ import annotations

import re
from typing import List

from .log import get_logger

logger = get_logger("segmentation")

PROTECTED_ABBREVIATIONS = (
    "mg",
    "mcg",
    "ug",
    "kg",
    "ml",
    "iu",
    "mmol",
    "meq",
    "q.d",
    "qd",
    "b.i.d",
    "bid",
    "t.i.d",
    "tid",
    "q.i.d",
    "qid",
    "p.o",
    "po",
    "i.v",
    "iv",
    "i.m",
    "im",
    "s.c",
    "sc",
    "subq",
    "e.g",
    "i.e",
    "vs",
    "approx",
    "max",
    "min",
    "dr",
    "prof",
    "fig",
    "no",
    "ref",
    "tab",
    "cap",
)

DECIMAL_OR_CODE_DOT_RE = re.compile(r"(?<=[A-Za-z0-9])\.(?=[0-9A-Za-z])")
ABBREV_DOT_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in PROTECTED_ABBREVIATIONS) + r")\.",
    re.IGNORECASE,
)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?׃؟。！？])\s+")


def segment_clinical_sentences(text: str, language: str = "en") -> List[str]:
    """Splits clinical text into sentences without breaking dosages, ICD codes, or abbreviations."""
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    sentences: List[str] = []

    placeholder_dot = "\uE000"
    for paragraph in paragraphs:
        # Preserve explicit bullet/numbered instruction lines as atomic units when short
        lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
        merged_lines: List[str] = []
        for ln in lines:
            is_bullet = bool(re.match(r"^(?:[-*•]|\d+[.)]|[\u05d0-\u05ea][.)])\s+", ln))
            if is_bullet or not merged_lines:
                merged_lines.append(ln)
            elif merged_lines[-1].endswith((".", "!", "?", ":", "׃", "؟")):
                merged_lines.append(ln)
            else:
                merged_lines[-1] = f"{merged_lines[-1]} {ln}"

        for block in merged_lines:
            # Mask trailing dots of dotted abbreviations (e.g., i.v., b.i.d.) BEFORE internal dots.
            masked = ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}{placeholder_dot}", block)
            masked = DECIMAL_OR_CODE_DOT_RE.sub(placeholder_dot, masked)
            parts = SENTENCE_BOUNDARY_RE.split(masked)
            for part in parts:
                restored = part.replace(placeholder_dot, ".").strip()
                if restored:
                    sentences.append(restored)

    logger.debug(
        "Sentence segmentation: language=%s paragraphs=%d sentences=%d chars=%d",
        language,
        len(paragraphs),
        len(sentences),
        len(text),
    )
    return sentences
