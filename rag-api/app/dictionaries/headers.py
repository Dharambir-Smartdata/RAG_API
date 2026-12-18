"""Multilingual, RTL-aware, and validated healthcare section header detection."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CANONICAL_SECTIONS = frozenset(
    {
        "indications",
        "contraindications",
        "dosage",
        "adverse_reactions",
        "warnings",
        "protocol_steps",
    }
)

BIDI_CONTROLS_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05ff]")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
CYRILLIC_CHAR_RE = re.compile(r"[\u0400-\u04ff]")

# Yiddish-specific digraphs / niqqud / words distinguish Yiddish from Modern Hebrew.
YIDDISH_MARKERS_RE = re.compile(r"(?:\u05f0|\u05f1|\u05f2|אויף|און|נישט|מיט|פאר|צו|קאנטרא|דאזירונג|ווירקונג)")

RTL_NUMBER_PREFIX_RE = re.compile(
    r"^(?:[\u05d0-\u05ea]{1,2}[.)\-]\s*|\d+(?:\.\d+)*[.)\-]?\s*|[#*\-•]+\s*)"
)

STATIC_SECTION_HEADERS: Dict[str, List[str]] = {
    "indications": [
        # English
        "indications",
        "indications and usage",
        "therapeutic indications",
        "clinical indications",
        # Spanish / French / Portuguese / German
        "indicaciones",
        "indicaciones terapéuticas",
        "indications thérapeutiques",
        "indicações",
        "anwendungsgebiete",
        "indikationen",
        # Hebrew (RTL)
        "התוויות",
        "התוויה",
        "אינדיקציות",
        "התוויות רפואיות",
        # Yiddish (RTL)
        "אינדיקאציעס",
        "מעדיצינישע אינדיקאציעס",
        # Arabic / Russian
        "دواعي الاستعمال",
        "показания к применению",
    ],
    "contraindications": [
        "contraindications",
        "absolute contraindications",
        "relative contraindications",
        "contraindicaciones",
        "contre-indications",
        "contraindicações",
        "gegenanzeigen",
        "kontraindikationen",
        # Hebrew
        "התוויות נגד",
        "התווית נגד",
        "קונטראינדיקציות",
        # Yiddish
        "קאנטראינדיקאציעס",
        "געגן-אינדיקאציעס",
        # Arabic / Russian
        "موانع الاستعمال",
        "противопоказания",
    ],
    "dosage": [
        "dosage",
        "dosage and administration",
        "dosing",
        "recommended dosage",
        "posology",
        "dosis",
        "posología",
        "posologie",
        "dosagem",
        "dosierung",
        # Hebrew
        "מינון",
        "מינון ואופן השימוש",
        "מינונים",
        # Yiddish
        "דאזירונג",
        "דאזע",
        "דאזירונג און באניץ",
        # Arabic / Russian
        "الجرعة وطريقة الاستعمال",
        "способ применения и дозы",
    ],
    "adverse_reactions": [
        "adverse reactions",
        "adverse effects",
        "side effects",
        "undesirable effects",
        "reacciones adversas",
        "effets indésirables",
        "reações adversas",
        "nebenwirkungen",
        # Hebrew
        "תופעות לוואי",
        "תגובות שליליות",
        # Yiddish
        "זייטיגע ווירקונגען",
        "נעבן-ווירקונגען",
        # Arabic / Russian
        "الآثار الجانبية",
        "побочное действие",
    ],
    "warnings": [
        "warnings",
        "warnings and precautions",
        "boxed warning",
        "black box warning",
        "precautions",
        "safety warnings",
        "advertencias",
        "advertencias y precauciones",
        "mises en garde",
        "précautions",
        "advertências",
        "warnhinweise",
        # Hebrew
        "אזהרות",
        "אזהרות ואמצעי זהירות",
        # Yiddish
        "ווארענונגען",
        "פארזיכטיגקייט",
        # Arabic / Russian
        "تحذيرات واحتياطات",
        "особые указания",
    ],
    "protocol_steps": [
        "treatment protocol",
        "administration protocol",
        "monitoring",
        "protocolo de tratamiento",
        "protocole de traitement",
        "פרוטוקול טיפול",
        "באַהאַנדלונג פּראָטאָקאָל",
    ],
}


@dataclass(frozen=True)
class DetectedHeader:
    section_type: str
    raw_header: str
    normalized_header: str
    level: int
    is_rtl: bool


def strip_bidi_controls(text: str) -> str:
    return BIDI_CONTROLS_RE.sub("", text)


def normalize_header_text(text: str) -> str:
    """Normalizes bidi marks, diacritics (preserving Hebrew/Cyrillic/Arabic base), and punctuation."""
    cleaned = strip_bidi_controls(text).strip()
    cleaned = RTL_NUMBER_PREFIX_RE.sub("", cleaned)
    cleaned = cleaned.strip(" :：-–—|[]()")
    # Strip combining marks only on Latin characters so accented Creole/French/Spanish match ASCII too
    nfd = unicodedata.normalize("NFD", cleaned)
    chars: List[str] = []
    for ch in nfd:
        if unicodedata.category(ch) == "Mn" and chars and ord(chars[-1]) < 0x0250:
            continue
        chars.append(ch)
    recomposed = unicodedata.normalize("NFC", "".join(chars))
    return re.sub(r"\s+", " ", recomposed).lower().strip()


def load_haitian_creole_dictionary(
    path: Optional[Path] = None,
) -> Dict[str, List[str]]:
    dict_path = path or (Path(__file__).resolve().parent / "haitian_creole_headers.json")
    raw = json.loads(dict_path.read_text(encoding="utf-8"))
    validate_haitian_creole_dictionary(raw)
    return raw["sections"]


def validate_haitian_creole_dictionary(payload: dict) -> None:
    """Validates the manually curated Haitian Creole section-header dictionary."""
    if not isinstance(payload, dict) or payload.get("language") != "ht":
        raise ValueError("Haitian Creole dictionary must declare language='ht'")
    if payload.get("validated_by") != "manual-clinical-dictionary":
        raise ValueError("Haitian Creole dictionary must declare manual validation provenance")
    sections = payload.get("sections")
    if not isinstance(sections, dict):
        raise ValueError("Haitian Creole dictionary must contain a 'sections' mapping")

    required = {"indications", "contraindications", "dosage", "adverse_reactions", "warnings"}
    missing = required - set(sections.keys())
    if missing:
        raise ValueError(f"Haitian Creole dictionary missing required sections: {sorted(missing)}")

    seen_phrases: Dict[str, str] = {}
    for section, phrases in sections.items():
        if section not in CANONICAL_SECTIONS:
            raise ValueError(f"Unknown canonical section in Haitian Creole dictionary: {section}")
        if not isinstance(phrases, list) or not phrases:
            raise ValueError(f"Section '{section}' must have at least one Haitian Creole phrase")
        for phrase in phrases:
            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError(f"Empty phrase in Haitian Creole section '{section}'")
            norm = normalize_header_text(phrase)
            if norm in seen_phrases and seen_phrases[norm] != section:
                raise ValueError(
                    f"Ambiguous Haitian Creole phrase '{phrase}' mapped to both {seen_phrases[norm]} and {section}"
                )
            seen_phrases[norm] = section


def _build_header_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for section, phrases in STATIC_SECTION_HEADERS.items():
        for phrase in phrases:
            lookup[normalize_header_text(phrase)] = section
    creole_sections = load_haitian_creole_dictionary()
    for section, phrases in creole_sections.items():
        for phrase in phrases:
            lookup[normalize_header_text(phrase)] = section
    return lookup


HEADER_LOOKUP: Dict[str, str] = _build_header_lookup()


def detect_language(text: str, explicit_language: Optional[str] = None) -> str:
    if explicit_language and explicit_language.strip():
        return explicit_language.strip().lower()
    sample = strip_bidi_controls(text)
    if HEBREW_CHAR_RE.search(sample):
        return "yi" if YIDDISH_MARKERS_RE.search(sample) else "he"
    if ARABIC_CHAR_RE.search(sample):
        return "ar"
    if CYRILLIC_CHAR_RE.search(sample):
        return "ru"
    lowered = f" {sample.lower()} "
    if any(
        tok in lowered
        for tok in (" endikasyon ", " kont-endikasyon ", " kontrendikasyon ", " efè segondè ", " avètisman ", " pa dwe ", " medikaman ")
    ):
        return "ht"
    if any(tok in lowered for tok in (" indicaciones ", " contraindicaciones ", " reacciones adversas ")):
        return "es"
    if any(tok in lowered for tok in (" contre-indications ", " effets indésirables ", " posologie ")):
        return "fr"
    return "en"


def infer_header_level(line: str) -> int:
    stripped = strip_bidi_controls(line).strip()
    md_match = re.match(r"^(#{1,6})\s+", stripped)
    if md_match:
        return len(md_match.group(1))
    num_match = re.match(r"^(\d+(?:\.\d+)*)[.)]\s+", stripped)
    if num_match:
        return min(6, num_match.group(1).count(".") + 1)
    if re.match(r"^[\u05d0-\u05ea]{1,2}[.)]\s+", stripped):
        return 2
    return 2


def detect_section_header(line: str) -> Optional[DetectedHeader]:
    """Detects clinical section headers in original, translated, or RTL-formatted text."""
    raw = line.strip()
    if not raw or len(raw) > 140:
        return None

    clean_bidi = strip_bidi_controls(raw).strip()
    # Reject full prose sentences unless explicitly formatted as a short header
    if clean_bidi.endswith(".") and len(clean_bidi.split()) > 6:
        return None

    is_rtl = bool(HEBREW_CHAR_RE.search(clean_bidi) or ARABIC_CHAR_RE.search(clean_bidi))
    normalized = normalize_header_text(clean_bidi)
    if not normalized:
        return None

    section_type = HEADER_LOOKUP.get(normalized)
    if not section_type:
        # Prefix match when header includes inline drug name or subtitle e.g. "Dosage: Adult"
        head_part = re.split(r"[:：\-–—]", clean_bidi, maxsplit=1)[0]
        head_norm = normalize_header_text(head_part)
        section_type = HEADER_LOOKUP.get(head_norm)

    if not section_type:
        return None

    return DetectedHeader(
        section_type=section_type,
        raw_header=clean_bidi.lstrip("# ").strip(),
        normalized_header=normalized,
        level=infer_header_level(clean_bidi),
        is_rtl=is_rtl,
    )
