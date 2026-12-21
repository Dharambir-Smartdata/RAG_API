import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

RAG_API_ROOT = Path(__file__).resolve().parents[1]
if str(RAG_API_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_API_ROOT))

from app.chunking import build_healthcare_parent_child_chunks  # noqa: E402
from app.dictionaries.headers import (  # noqa: E402
    detect_language,
    detect_section_header,
    load_haitian_creole_dictionary,
    validate_haitian_creole_dictionary,
)
from app.segmentation import segment_clinical_sentences  # noqa: E402

# Stub DB/HTTP driver packages not installed on host outside Docker so pure retrieval logic can be tested.
for mod_name in ("httpx", "psycopg", "psycopg.rows", "pgvector", "pgvector.psycopg"):
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        if mod_name == "psycopg.rows":
            stub.dict_row = object()
        if mod_name == "pgvector.psycopg":
            stub.register_vector = lambda conn: None
        if mod_name == "httpx":
            stub.Client = object
        sys.modules[mod_name] = stub

from app.log import preview_text  # noqa: E402
from app.retrieval import (  # noqa: E402
    build_metadata_filter_clauses,
    compute_exact_clinical_boost,
    reciprocal_rank_fusion,
)


class HealthcareChunkingTests(unittest.TestCase):
    def test_structural_and_parent_child_chunking_with_prepended_headers(self):
        doc = """Amoxicillin Clinical Protocol
Drug: Amoxicillin

Indications
Used for bacterial pneumonia (ICD-10 J18.9) and acute otitis media.

Contraindications
Do NOT administer to patients with severe penicillin hypersensitivity. Avoid in mononucleosis.

Dosage and Administration
Administer 500 mg p.o. every 8 hours or 875 mg b.i.d. for 7 days. Reduce dose in renal impairment (CrCl < 30 mL/min).

Adverse Reactions
Diarrhea, rash, and rare anaphylaxis.
"""
        parents, children = build_healthcare_parent_child_chunks(
            doc,
            filename="amoxicillin.txt",
            access_group="primary-care",
        )

        self.assertEqual(len(parents), 1)
        parent = parents[0]
        self.assertEqual(parent.drug_name, "Amoxicillin")
        self.assertEqual(parent.access_group, "primary-care")
        self.assertIn("J18.9", parent.diagnosis_codes)
        self.assertTrue(parent.has_negation)
        self.assertIn("indications", parent.section_types)
        self.assertIn("contraindications", parent.section_types)
        self.assertIn("dosage", parent.section_types)
        self.assertIn("adverse_reactions", parent.section_types)

        dosage_children = [c for c in children if c.section_type == "dosage"]
        self.assertEqual(len(dosage_children), 1)
        dosage_child = dosage_children[0]
        # Contextualized embedding must never embed "Dosage" without protocol/drug context
        self.assertIn("Parent Protocol: Amoxicillin Clinical Protocol", dosage_child.embed_text)
        self.assertIn("Section: Dosage and Administration (dosage)", dosage_child.embed_text)
        self.assertIn("Drug: Amoxicillin", dosage_child.embed_text)
        self.assertIn("500 mg", dosage_child.dosage_units)
        self.assertTrue(any("renal impairment" in cond.lower() for cond in dosage_child.dosage_conditions))

    def test_rtl_hebrew_and_yiddish_header_detection_and_hierarchy(self):
        hebrew_doc = """\u200fפרוטוקול טיפול - מטפורמין
\u200f1. התוויות
טיפול בסוכרת סוג 2 (E11.9)׃

\u200f2. התוויות נגד
אסור לתת בחולים עם אי ספיקת כליות חמורה (eGFR < 30 mL/min)׃

\u200f3. מינון ואופן השימוש
500 mg פעמיים ביום עם האוכל׃
"""
        self.assertEqual(detect_language(hebrew_doc), "he")
        parents, children = build_healthcare_parent_child_chunks(hebrew_doc, filename="metformin_he.txt")
        self.assertEqual(len(parents), 1)
        self.assertTrue(parents[0].has_negation)
        section_types = {c.section_type for c in children}
        self.assertEqual(section_types, {"indications", "contraindications", "dosage"})

        yiddish_header = detect_section_header("\u200fא. קאנטראינדיקאציעס")
        self.assertIsNotNone(yiddish_header)
        self.assertEqual(yiddish_header.section_type, "contraindications")
        self.assertTrue(yiddish_header.is_rtl)

        yiddish_dosage = detect_section_header("דאזירונג")
        self.assertIsNotNone(yiddish_dosage)
        self.assertEqual(yiddish_dosage.section_type, "dosage")

    def test_haitian_creole_manual_dictionary_validation_and_detection(self):
        sections = load_haitian_creole_dictionary()
        self.assertIn("contraindications", sections)

        h = detect_section_header("Kont-endikasyon")
        self.assertIsNotNone(h)
        self.assertEqual(h.section_type, "contraindications")

        d = detect_section_header("Dòz ak fason pou pran li")
        self.assertIsNotNone(d)
        self.assertEqual(d.section_type, "dosage")

        with self.assertRaises(ValueError):
            validate_haitian_creole_dictionary({"language": "ht", "sections": {}})

    def test_sentence_segmentation_protects_dosages_icd_and_abbreviations(self):
        text = (
            "Give 0.5 mg/kg i.v. over 30 min. for diagnosis E11.9 (e.g. acute flare). "
            "Do not exceed 2.5 mL or 1000 IU daily."
        )
        sentences = segment_clinical_sentences(text, language="en")
        self.assertEqual(len(sentences), 2)
        self.assertIn("0.5 mg/kg i.v.", sentences[0])
        self.assertIn("E11.9", sentences[0])
        self.assertIn("2.5 mL", sentences[1])
        self.assertIn("1000 IU", sentences[1])


class HealthcareRetrievalTests(unittest.TestCase):
    def test_metadata_prefilter_clauses_include_all_four_filters(self):
        where_sql, params = build_metadata_filter_clauses(
            collection_name="librechat_documents",
            file_ids=["file-1"],
            owner_ids=["user-1"],
            filters={
                "language": "he",
                "section_type": "contraindications",
                "drug_name": "Metformin",
                "access_group": "care-clinicians",
            },
        )
        self.assertIn("LOWER(c.language) = LOWER(%s)", where_sql)
        self.assertIn("LOWER(c.section_type) = LOWER(%s)", where_sql)
        self.assertIn("LOWER(COALESCE(c.drug_name, '')) LIKE LOWER(%s)", where_sql)
        self.assertIn("LOWER(c.access_group) = LOWER(%s)", where_sql)
        self.assertIn("%Metformin%", params)

    def test_hybrid_rrf_boosts_exact_icd_drug_dosage_and_returns_unique_parents(self):
        dense_rows = [
            {
                "chunk_id": "c-weak",
                "parent_id": "p-2",
                "drug_name": "Aspirin",
                "embed_text": "Aspirin general overview",
                "chunk_text": "Aspirin general overview",
                "dense_distance": 0.2,
            },
            {
                "chunk_id": "c-exact-1",
                "parent_id": "p-1",
                "drug_name": "Metformin",
                "embed_text": "Metformin dosage 500 mg E11.9",
                "chunk_text": "Metformin dosage 500 mg E11.9",
                "dense_distance": 0.25,
            },
        ]
        keyword_rows = [
            {
                "chunk_id": "c-exact-1",
                "parent_id": "p-1",
                "drug_name": "Metformin",
                "embed_text": "Metformin dosage 500 mg E11.9",
                "chunk_text": "Metformin dosage 500 mg E11.9",
                "keyword_rank": 0.9,
            },
            {
                "chunk_id": "c-exact-2",
                "parent_id": "p-1",
                "drug_name": "Metformin",
                "embed_text": "Metformin contraindications 500 mg",
                "chunk_text": "Metformin contraindications 500 mg",
                "keyword_rank": 0.7,
            },
        ]

        boost = compute_exact_clinical_boost("Metformin 500 mg E11.9", "Metformin dosage 500 mg E11.9", "Metformin")
        self.assertGreater(boost, 0.5)

        hits = reciprocal_rank_fusion(dense_rows, keyword_rows, query="Metformin 500 mg E11.9")
        # Unique parent protocols returned, with p-1 ranked first
        self.assertEqual([h["parent_id"] for h in hits], ["p-1", "p-2"])

    def test_rag_logging_emits_chunking_events_and_previews(self):
        self.assertEqual(preview_text("  a   b  c ", max_chars=20), "a b c")
        self.assertEqual(preview_text("x" * 15, max_chars=5), "xxxxx...(+10 chars)")

        with tempfile.TemporaryDirectory() as tmp_dir:
            prev_dir = os.environ.get("RAG_LOG_DIR")
            os.environ["RAG_LOG_DIR"] = tmp_dir
            try:
                with self.assertLogs("rag_api.chunking", level="INFO") as captured:
                    build_healthcare_parent_child_chunks(
                        "Indications\nUsed for diabetes (ICD-10 E11.9).",
                        filename="diabetes.txt",
                    )
                joined = "\n".join(captured.output)
                self.assertIn("Chunking started", joined)
                self.assertIn("Chunk built", joined)
                self.assertIn("Chunking finished", joined)

                log_files = list(Path(tmp_dir).glob("rag-pipeline-*.log"))
                self.assertEqual(len(log_files), 1)
                file_text = log_files[0].read_text(encoding="utf-8")
                self.assertIn("[RAG-API] [CHUNKING]", file_text)
                self.assertIn('"parent_chunks_created": 1', file_text)
                self.assertIn('"child_chunks_created": 1', file_text)
            finally:
                if prev_dir is None:
                    os.environ.pop("RAG_LOG_DIR", None)
                else:
                    os.environ["RAG_LOG_DIR"] = prev_dir


if __name__ == "__main__":
    unittest.main()
