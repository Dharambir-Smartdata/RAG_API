"""Healthcare hybrid retrieval (dense + keyword) with pre-vector metadata filtering and parent protocol return."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .chunking import DOSAGE_UNIT_RE, ICD_CODE_RE
from .embeddings import OllamaEmbeddingClient
from .storage import HealthcareVectorStore

CLINICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0590-\u05ff\u0600-\u06ff\u0400-\u04ff][A-Za-z0-9.\-/\u0590-\u05ff\u0600-\u06ff\u0400-\u04ff]{1,}")


def extract_keyword_tokens(query: str) -> List[str]:
    """Extracts exact clinical tokens (drug names, ICD codes, dosage units, RTL terms)."""
    tokens: List[str] = []
    seen = set()
    for match in CLINICAL_TOKEN_RE.findall(query):
        tok = match.strip(".,:;()[]{}")
        low = tok.lower()
        if len(tok) >= 2 and low not in seen:
            seen.add(low)
            tokens.append(tok)
    return tokens


def compute_exact_clinical_boost(query: str, text: str, drug_name: Optional[str] = None) -> float:
    """Computes an exact-match boost for ICD codes, dosage units (mg, mL, IU), and drug names."""
    boost = 0.0
    text_lower = text.lower()

    query_icds = {code.lower() for code in ICD_CODE_RE.findall(query)}
    if query_icds:
        hits = sum(1 for code in query_icds if code in text_lower)
        boost += 0.25 * (hits / len(query_icds))

    query_units = {re.sub(r"\s+", "", u.lower()) for u in DOSAGE_UNIT_RE.findall(query)}
    if query_units:
        norm_text = re.sub(r"\s+", "", text_lower)
        hits = sum(1 for u in query_units if u in norm_text)
        boost += 0.20 * (hits / len(query_units))

    if drug_name and drug_name.lower() in query.lower():
        boost += 0.25

    return boost


def build_metadata_filter_clauses(
    *,
    collection_name: str,
    file_ids: Sequence[str],
    owner_ids: Sequence[str],
    filters: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[str, List[Any]]:
    """Builds pre-vector SQL WHERE clauses for ownership and healthcare metadata filters."""
    clauses = [
        "c.collection_name = %s",
        "c.file_id = ANY(%s)",
        "c.user_id = ANY(%s)",
    ]
    params: List[Any] = [collection_name, list(file_ids), list(owner_ids)]

    if not filters:
        return " AND ".join(clauses), params

    if filters.get("language"):
        clauses.append("LOWER(c.language) = LOWER(%s)")
        params.append(filters["language"].strip())

    if filters.get("section_type"):
        clauses.append("LOWER(c.section_type) = LOWER(%s)")
        params.append(filters["section_type"].strip())

    if filters.get("drug_name"):
        clauses.append("LOWER(COALESCE(c.drug_name, '')) LIKE LOWER(%s)")
        params.append(f"%{filters['drug_name'].strip()}%")

    if filters.get("access_group"):
        clauses.append("(c.access_group IS NULL OR LOWER(c.access_group) = LOWER(%s))")
        params.append(filters["access_group"].strip())

    return " AND ".join(clauses), params


def reciprocal_rank_fusion(
    dense_rows: Sequence[Dict[str, Any]],
    keyword_rows: Sequence[Dict[str, Any]],
    query: str,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Fuses dense and keyword candidates via RRF + exact clinical token boost, returning unique parents."""
    fused: Dict[str, Dict[str, Any]] = {}

    def ensure_entry(row: Dict[str, Any]) -> Dict[str, Any]:
        cid = row["chunk_id"]
        if cid not in fused:
            fused[cid] = {
                **row,
                "rrf_score": 0.0,
                "dense_distance": row.get("dense_distance"),
                "keyword_rank": row.get("keyword_rank", 0.0),
            }
        return fused[cid]

    for rank, row in enumerate(dense_rows, start=1):
        entry = ensure_entry(row)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["dense_distance"] = row.get("dense_distance")

    for rank, row in enumerate(keyword_rows, start=1):
        entry = ensure_entry(row)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["keyword_rank"] = row.get("keyword_rank", 0.0)

    for entry in fused.values():
        boost = compute_exact_clinical_boost(
            query,
            entry.get("embed_text") or entry.get("chunk_text") or "",
            entry.get("drug_name"),
        )
        entry["hybrid_score"] = entry["rrf_score"] + boost

    ranked_children = sorted(fused.values(), key=lambda x: x["hybrid_score"], reverse=True)

    # Collapse matched child chunks to unique parent protocols, preserving highest score
    parents_seen = set()
    parent_hits: List[Dict[str, Any]] = []
    for child in ranked_children:
        pid = child["parent_id"]
        if pid in parents_seen:
            continue
        parents_seen.add(pid)
        parent_hits.append(child)

    return parent_hits


def hybrid_retrieve(
    *,
    store: HealthcareVectorStore,
    embedder: OllamaEmbeddingClient,
    query: str,
    file_ids: Sequence[str],
    owner_ids: Sequence[str],
    k: int = 15,
    filters: Optional[Dict[str, Optional[str]]] = None,
) -> List[Tuple[Dict[str, Any], float]]:
    """Executes metadata pre-filtering followed by mandatory dense + keyword retrieval, returning parent protocols."""
    if not file_ids or not query.strip():
        return []

    where_sql, where_params = build_metadata_filter_clauses(
        collection_name=store.collection_name,
        file_ids=file_ids,
        owner_ids=owner_ids,
        filters=filters,
    )
    candidate_limit = max(k * 3, 25)
    query_vector = embedder.embed_query(query)
    tokens = extract_keyword_tokens(query)
    safe_lexemes: List[str] = []
    for tok in tokens:
        for lex in re.findall(r"[A-Za-z0-9\u0590-\u05ff\u0600-\u06ff\u0400-\u04ff]+", tok):
            if len(lex) >= 2:
                safe_lexemes.append(lex)
    ts_or_query = " | ".join(dict.fromkeys(safe_lexemes))

    with store.connection() as conn:
        with conn.cursor() as cur:
            # 1. Dense vector search on metadata-filtered rows
            cur.execute(
                f"""
                SELECT
                    c.chunk_id, c.parent_id, c.file_id, c.user_id, c.source,
                    c.section_type, c.section_header, c.language, c.drug_name, c.access_group,
                    c.chunk_text, c.embed_text, c.metadata AS child_meta,
                    p.parent_title, p.content AS parent_content, p.metadata AS parent_meta,
                    (c.embedding <=> %s::vector) AS dense_distance
                FROM hc_child_chunks c
                JOIN hc_parent_protocols p ON p.parent_id = c.parent_id
                WHERE {where_sql}
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s
                """,
                [query_vector, *where_params, query_vector, candidate_limit],
            )
            dense_rows = cur.fetchall()

            # 2. Mandatory keyword search on same metadata-filtered rows ('simple' preserves exact drugs, ICDs, units)
            keyword_rows: List[Dict[str, Any]] = []
            if ts_or_query:
                cur.execute(
                    f"""
                    SELECT
                        c.chunk_id, c.parent_id, c.file_id, c.user_id, c.source,
                        c.section_type, c.section_header, c.language, c.drug_name, c.access_group,
                        c.chunk_text, c.embed_text, c.metadata AS child_meta,
                        p.parent_title, p.content AS parent_content, p.metadata AS parent_meta,
                        ts_rank_cd(c.fts, to_tsquery('simple', %s)) AS keyword_rank
                    FROM hc_child_chunks c
                    JOIN hc_parent_protocols p ON p.parent_id = c.parent_id
                    WHERE {where_sql}
                      AND c.fts @@ to_tsquery('simple', %s)
                    ORDER BY keyword_rank DESC
                    LIMIT %s
                    """,
                    [ts_or_query, *where_params, ts_or_query, candidate_limit],
                )
                keyword_rows = cur.fetchall()

    fused = reciprocal_rank_fusion(dense_rows, keyword_rows, query=query)[:k]

    results: List[Tuple[Dict[str, Any], float]] = []
    for row in fused:
        parent_meta = row.get("parent_meta") or {}
        child_meta = row.get("child_meta") or {}
        # Convert hybrid score to a pseudo-distance in [0, 1] so LibreChat's `1.0 - distance` stays meaningful
        distance = max(0.0, min(1.0, 1.0 - min(0.99, row["hybrid_score"] * 8.0)))
        metadata = {
            "source": row["source"],
            "file_id": row["file_id"],
            "user_id": row["user_id"],
            "page": child_meta.get("page"),
            "parent_id": row["parent_id"],
            "parent_title": row["parent_title"],
            "section_type": row["section_type"],
            "section_header": row["section_header"],
            "language": row["language"],
            "drug_name": row["drug_name"],
            "access_group": row["access_group"],
            "diagnosis_codes": parent_meta.get("diagnosis_codes") or child_meta.get("diagnosis_codes") or [],
            "safety_warnings": parent_meta.get("safety_warnings") or child_meta.get("safety_warnings") or [],
            "dosage_conditions": parent_meta.get("dosage_conditions") or child_meta.get("dosage_conditions") or [],
            "has_negation": bool(parent_meta.get("has_negation") or child_meta.get("has_negation")),
            "matched_child_text": row["chunk_text"],
            "hybrid_score": round(row["hybrid_score"], 6),
        }
        results.append(({"page_content": row["parent_content"], "metadata": metadata}, distance))

    return results
