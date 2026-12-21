"""Healthcare structural and parent-child chunking pipeline."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .dictionaries.headers import (
    DetectedHeader,
    detect_language,
    detect_section_header,
    strip_bidi_controls,
)
from .log import get_logger, preview_text, write_pipeline_file_log
from .segmentation import segment_clinical_sentences

logger = get_logger("chunking")

ICD_CODE_RE = re.compile(r"\b[A-TV-Z][0-9]{2}(?:\.[0-9A-TV-Z]{1,4})?\b")
DOSAGE_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mg/kg|mg/m2|mcg/kg|mg|mcg|ug|g|kg|mL|ml|L|IU|units|mmol|mEq)\b"
)
NEGATION_RE = re.compile(
    r"(?:\b(?:do not|don't|must not|never|avoid|contraindicated|not recommended|prohibited|withhold|discontinue)\b"
    r"|\b(?:no usar|no administrar|evitar|contraindicado|nunca)\b"
    r"|\b(?:ne pas|contre-indiqu[ée]|éviter|jamais)\b"
    r"|\b(?:pa dwe|pa pran|evite|entèdi|jamè)\b"
    r"|(?:לא\s|אסור|אין\sלהשתמש|נישט)"
    r"|(?:لا\sيجب|يمنع|ممنوع))",
    re.IGNORECASE,
)
DOSAGE_CONDITION_RE = re.compile(
    r"(?:\b(?:renal impairment|hepatic impairment|crcl|egfr|pediatric|elderly|pregnancy|lactation|max(?:imum)?\s+(?:daily\s+)?dose|if\s+weight|creatinine clearance)\b[^.;\n]*)",
    re.IGNORECASE,
)
SAFETY_WARNING_RE = re.compile(
    r"(?:(?:black box warning|boxed warning|warning|caution|danger|contraindication|אזהרה|ווארענונג|avètisman|advertencia)\s*[:：\-]?[^\n]+)",
    re.IGNORECASE,
)
DRUG_LINE_RE = re.compile(
    r"^(?:drug|medication|generic name|protocol|medikaman|תרופה|מעדיקאציע)\s*[:：\-]\s*(.+)$",
    re.IGNORECASE,
)
TOC_DOT_LEADER_RE = re.compile(r"\.{4,}\s*\d+\s*$")
GENERAL_SECTION_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s+.+"
    r"|(?:Section|Chapter|Part|Appendix)\s+(?:[IVXLCDM]+|\d+[A-Za-z]?)\b[^.\n]{0,110}"
    r"|[A-Z]\.\s+[A-Z][^\n]{2,100}"
    r"|\d+(?:\.\d+){0,2}\.\s+[A-Z][^\n]{2,100})$"
)


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    parent_title: str
    section_type: str
    section_header: str
    hierarchy_path: str
    language: str
    drug_name: Optional[str]
    access_group: Optional[str]
    chunk_text: str
    embed_text: str
    diagnosis_codes: List[str] = field(default_factory=list)
    dosage_units: List[str] = field(default_factory=list)
    safety_warnings: List[str] = field(default_factory=list)
    dosage_conditions: List[str] = field(default_factory=list)
    has_negation: bool = False
    page: Optional[int] = None


@dataclass
class ParentProtocol:
    parent_id: str
    parent_title: str
    language: str
    drug_name: Optional[str]
    access_group: Optional[str]
    content: str
    section_types: List[str] = field(default_factory=list)
    diagnosis_codes: List[str] = field(default_factory=list)
    safety_warnings: List[str] = field(default_factory=list)
    dosage_conditions: List[str] = field(default_factory=list)
    has_negation: bool = False


@dataclass
class SectionBlock:
    section_type: str
    section_header: str
    level: int
    is_rtl: bool
    hierarchy_path: str
    text: str
    page: Optional[int] = None


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        norm = item.strip()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def extract_clinical_signals(text: str) -> Tuple[List[str], List[str], List[str], List[str], bool]:
    diagnosis_codes = _dedupe_preserve_order(ICD_CODE_RE.findall(text))
    dosage_units = _dedupe_preserve_order(DOSAGE_UNIT_RE.findall(text))
    safety_warnings = _dedupe_preserve_order(
        [m.group(0).strip() for m in SAFETY_WARNING_RE.finditer(text)]
    )
    dosage_conditions = _dedupe_preserve_order(
        [m.group(0).strip() for m in DOSAGE_CONDITION_RE.finditer(text)]
    )
    has_negation = bool(NEGATION_RE.search(text))
    return diagnosis_codes, dosage_units, safety_warnings, dosage_conditions, has_negation


def infer_title_and_drug(
    text: str,
    filename: str,
    explicit_drug_name: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    lines = [strip_bidi_controls(ln).strip() for ln in text.splitlines() if ln.strip()]
    title = filename.rsplit(".", 1)[0]
    drug_name = explicit_drug_name.strip() if explicit_drug_name else None

    for idx, line in enumerate(lines[:12]):
        if detect_section_header(line):
            break
        drug_match = DRUG_LINE_RE.match(line)
        if drug_match and not drug_name:
            drug_name = drug_match.group(1).strip()
        if idx == 0:
            candidate = line.lstrip("# ").strip()
            if 2 <= len(candidate) <= 120:
                title = candidate

    if not drug_name:
        # Look for "DrugName (dosage/protocol)" pattern in the title
        title_clean = re.sub(
            r"\b(treatment protocol|clinical protocol|prescribing information|monograph|protocol)\b",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip(" :–—-")
        if title_clean and len(title_clean.split()) <= 5:
            drug_name = title_clean

    return title, drug_name


def split_into_structural_sections(
    text: str,
    parent_title: str,
) -> List[SectionBlock]:
    """Splits text structurally by clinical section headers, preserving RTL & hierarchy."""
    lines = text.splitlines()
    blocks: List[SectionBlock] = []
    hierarchy_stack: List[Tuple[int, str]] = [(1, parent_title)]

    current_type = "general"
    current_header = parent_title
    current_level = 1
    current_rtl = False
    current_lines: List[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        path_titles = [h for _, h in hierarchy_stack]
        if current_header and (not path_titles or path_titles[-1] != current_header):
            path_titles.append(current_header)
        blocks.append(
            SectionBlock(
                section_type=current_type,
                section_header=current_header,
                level=current_level,
                is_rtl=current_rtl,
                hierarchy_path=" > ".join(path_titles),
                text=body,
            )
        )

    for raw_line in lines:
        stripped_line = strip_bidi_controls(raw_line).strip()
        if TOC_DOT_LEADER_RE.search(stripped_line):
            continue
        detected: Optional[DetectedHeader] = detect_section_header(raw_line)
        if detected:
            flush()
            current_lines = []
            while hierarchy_stack and hierarchy_stack[-1][0] >= detected.level:
                hierarchy_stack.pop()
            hierarchy_stack.append((detected.level, detected.raw_header))
            current_type = detected.section_type
            current_header = detected.raw_header
            current_level = detected.level
            current_rtl = detected.is_rtl
            continue
        if (
            stripped_line
            and len(stripped_line) <= 120
            and not stripped_line.endswith(".")
            and GENERAL_SECTION_HEADER_RE.match(stripped_line)
        ):
            flush()
            current_lines = []
            gen_header = stripped_line.lstrip("# ").strip()
            gen_level = 2 if re.match(r"^(?:Section|Chapter|Part|Appendix)\b", gen_header, re.I) else 3
            while hierarchy_stack and hierarchy_stack[-1][0] >= gen_level:
                hierarchy_stack.pop()
            hierarchy_stack.append((gen_level, gen_header))
            current_type = "general"
            current_header = gen_header
            current_level = gen_level
            current_rtl = False
            continue
        current_lines.append(raw_line)

    flush()

    if not blocks and text.strip():
        blocks.append(
            SectionBlock(
                section_type="general",
                section_header=parent_title,
                level=1,
                is_rtl=False,
                hierarchy_path=parent_title,
                text=text.strip(),
            )
        )
    return blocks


def _split_oversized_sentence(sentence: str, max_chars: int) -> List[str]:
    """Splits an unusually long punctuation-free block (e.g. coding table) at whitespace."""
    if len(sentence) <= max_chars:
        return [sentence]
    parts: List[str] = []
    words = sentence.split()
    current: List[str] = []
    length = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and length + added > max_chars:
            parts.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += added
    if current:
        parts.append(" ".join(current))
    return parts or [sentence[:max_chars]]


def _pack_sentences_into_chunks(
    sentences: List[str],
    max_chars: int,
    overlap_sentences: int,
) -> List[str]:
    if not sentences:
        return []
    bounded: List[str] = []
    for s in sentences:
        bounded.extend(_split_oversized_sentence(s, max_chars))

    chunks: List[str] = []
    idx = 0
    while idx < len(bounded):
        current: List[str] = []
        length = 0
        start_idx = idx
        while idx < len(bounded):
            sent = bounded[idx]
            added_len = len(sent) + (1 if current else 0)
            if current and length + added_len > max_chars:
                break
            current.append(sent)
            length += added_len
            idx += 1
        chunks.append(" ".join(current).strip())
        if idx >= len(bounded):
            break
        if overlap_sentences > 0 and idx - start_idx > overlap_sentences:
            idx -= overlap_sentences
    return chunks


def build_healthcare_parent_child_chunks(
    text: str,
    *,
    filename: str,
    language: Optional[str] = None,
    drug_name: Optional[str] = None,
    access_group: Optional[str] = None,
    child_max_chars: int = 1200,
    child_overlap_sentences: int = 1,
    parent_max_chars: int = 6000,
) -> Tuple[List[ParentProtocol], List[ChildChunk]]:
    """Builds parent treatment protocols and contextualized child chunks for embedding."""
    if not text or not text.strip():
        logger.warning("Chunking skipped (empty text): filename=%s", filename)
        return [], []

    started = time.perf_counter()
    resolved_lang = detect_language(text, language)
    parent_title, resolved_drug = infer_title_and_drug(text, filename, drug_name)
    raw_sections = split_into_structural_sections(text, parent_title)
    logger.info(
        "Chunking started: filename=%s text_chars=%d language=%s drug=%s access_group=%s "
        "raw_sections=%d child_max_chars=%d parent_max_chars=%d",
        filename,
        len(text),
        resolved_lang,
        resolved_drug,
        access_group,
        len(raw_sections),
        child_max_chars,
        parent_max_chars,
    )

    # Bound oversized sections so every ParentProtocol stays within parent_max_chars
    # while keeping 100% of document content intact along sentence boundaries.
    sections: List[SectionBlock] = []
    for sec in raw_sections:
        if len(sec.text) <= parent_max_chars:
            sections.append(sec)
            continue
        sec_sentences = segment_clinical_sentences(sec.text, language=resolved_lang)
        sub_blocks = _pack_sentences_into_chunks(
            sec_sentences or [sec.text],
            max_chars=max(child_max_chars, parent_max_chars - 200),
            overlap_sentences=0,
        )
        for sub_idx, sub_text in enumerate(sub_blocks, start=1):
            suffix = f" (Part {sub_idx}/{len(sub_blocks)})" if len(sub_blocks) > 1 else ""
            sections.append(
                SectionBlock(
                    section_type=sec.section_type,
                    section_header=f"{sec.section_header}{suffix}",
                    level=sec.level,
                    is_rtl=sec.is_rtl,
                    hierarchy_path=sec.hierarchy_path,
                    text=sub_text,
                    page=sec.page,
                )
            )

    # Group structural sections into parent protocols bounded by parent_max_chars
    parent_groups: List[List[SectionBlock]] = []
    current_group: List[SectionBlock] = []
    current_len = 0

    for sec in sections:
        formatted_sec = f"[{sec.section_header} ({sec.section_type})]\n{sec.text}"
        if current_group and current_len + len(formatted_sec) > parent_max_chars:
            parent_groups.append(current_group)
            current_group = []
            current_len = 0
        current_group.append(sec)
        current_len += len(formatted_sec) + 2

    if current_group:
        parent_groups.append(current_group)

    parents: List[ParentProtocol] = []
    children: List[ChildChunk] = []

    for p_idx, group in enumerate(parent_groups):
        parent_id = str(uuid.uuid4())
        group_title = (
            parent_title
            if len(parent_groups) == 1
            else f"{parent_title} (Part {p_idx + 1}/{len(parent_groups)})"
        )
        parent_body = "\n\n".join(
            f"## {sec.section_header} [{sec.section_type}]\n{sec.text}" for sec in group
        )
        p_icd, _, p_warn, p_cond, p_neg = extract_clinical_signals(parent_body)

        # Preserve explicit safety banner inside parent protocol if negations or warnings exist
        if p_warn:
            banner = "SAFETY WARNINGS & CONTRAINDICATIONS:\n" + "\n".join(f"- {w}" for w in p_warn)
            if banner not in parent_body:
                parent_body = f"{parent_body}\n\n{banner}"

        parents.append(
            ParentProtocol(
                parent_id=parent_id,
                parent_title=group_title,
                language=resolved_lang,
                drug_name=resolved_drug,
                access_group=access_group,
                content=parent_body,
                section_types=_dedupe_preserve_order([sec.section_type for sec in group]),
                diagnosis_codes=p_icd,
                safety_warnings=p_warn,
                dosage_conditions=p_cond,
                has_negation=p_neg,
            )
        )

        for sec in group:
            sentences = segment_clinical_sentences(sec.text, language=resolved_lang)
            packed = _pack_sentences_into_chunks(
                sentences,
                max_chars=child_max_chars,
                overlap_sentences=child_overlap_sentences,
            )
            if not packed:
                packed = [sec.text.strip()]

            for chunk_text in packed:
                c_icd, c_units, c_warn, c_cond, c_neg = extract_clinical_signals(chunk_text)
                # Prepend parent title + section header + drug so "Dosage" is never embedded alone
                prefix_parts = [
                    f"Parent Protocol: {parent_title}",
                    f"Hierarchy: {sec.hierarchy_path}",
                    f"Section: {sec.section_header} ({sec.section_type})",
                ]
                if resolved_drug:
                    prefix_parts.append(f"Drug: {resolved_drug}")
                prefix_parts.append(f"Language: {resolved_lang}")
                if c_icd:
                    prefix_parts.append(f"ICD Codes: {', '.join(c_icd)}")

                embed_text = f"{' | '.join(prefix_parts)}\n{chunk_text}"
                chunk = ChildChunk(
                    chunk_id=str(uuid.uuid4()),
                    parent_id=parent_id,
                    parent_title=group_title,
                    section_type=sec.section_type,
                    section_header=sec.section_header,
                    hierarchy_path=sec.hierarchy_path,
                    language=resolved_lang,
                    drug_name=resolved_drug,
                    access_group=access_group,
                    chunk_text=chunk_text,
                    embed_text=embed_text,
                    diagnosis_codes=c_icd,
                    dosage_units=c_units,
                    safety_warnings=c_warn or p_warn,
                    dosage_conditions=c_cond,
                    has_negation=c_neg,
                    page=sec.page,
                )
                children.append(chunk)
                logger.info(
                    "Chunk built: index=%d chunk_id=%s parent_id=%s section_type=%s section=%r "
                    "chunk_chars=%d embed_chars=%d icd=%s dosage_units=%s has_negation=%s preview=%r",
                    len(children),
                    chunk.chunk_id,
                    parent_id,
                    sec.section_type,
                    sec.section_header,
                    len(chunk_text),
                    len(embed_text),
                    c_icd,
                    c_units,
                    c_neg,
                    preview_text(chunk_text),
                )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Chunking finished: filename=%s bounded_sections=%d parent_chunks_created=%d child_chunks_created=%d elapsed_ms=%.1f",
        filename,
        len(sections),
        len(parents),
        len(children),
        elapsed_ms,
    )
    write_pipeline_file_log(
        "CHUNKING",
        {
            "filename": filename,
            "language": resolved_lang,
            "drug_name": resolved_drug,
            "access_group": access_group,
            "chunking_happened": True,
            "parent_chunks_created": len(parents),
            "child_chunks_created": len(children),
            "child_max_chars": child_max_chars,
            "parent_max_chars": parent_max_chars,
            "elapsed_ms": round(elapsed_ms, 2),
            "parents": [
                {
                    "parent_index": idx,
                    "parent_id": p.parent_id,
                    "parent_title": p.parent_title,
                    "section_types": p.section_types,
                    "diagnosis_codes": p.diagnosis_codes,
                    "safety_warnings_count": len(p.safety_warnings),
                    "has_negation": p.has_negation,
                    "content_chars": len(p.content),
                    "preview": preview_text(p.content),
                }
                for idx, p in enumerate(parents, start=1)
            ],
            "child_chunks": [
                {
                    "chunk_index": idx,
                    "chunk_id": c.chunk_id,
                    "parent_id": c.parent_id,
                    "section_type": c.section_type,
                    "section_header": c.section_header,
                    "page": c.page,
                    "chunk_chars": len(c.chunk_text),
                    "embed_chars": len(c.embed_text),
                    "icd_codes": c.diagnosis_codes,
                    "dosage_units": c.dosage_units,
                    "has_negation": c.has_negation,
                    "preview": preview_text(c.chunk_text),
                }
                for idx, c in enumerate(children, start=1)
            ],
        },
    )
    return parents, children
