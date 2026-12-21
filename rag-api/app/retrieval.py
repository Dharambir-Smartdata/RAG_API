"""Healthcare hybrid retrieval (dense + keyword) with pre-vector metadata filtering and parent protocol return."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .chunking import DOSAGE_UNIT_RE, ICD_CODE_RE
from .embeddings import OllamaEmbeddingClient
from .log import get_logger, preview_text, write_pipeline_file_log
from .storage import HealthcareVectorStore

logger = get_logger("retrieval")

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
        logger.info(
            "Retrieval skipped: file_ids=%s empty_query=%s",
            list(file_ids),
            not query.strip(),
        )
        return []

    total_started = time.perf_counter()
    where_sql, where_params = build_metadata_filter_clauses(
        collection_name=store.collection_name,
        file_ids=file_ids,
        owner_ids=owner_ids,
        filters=filters,
    )
    candidate_limit = max(k * 3, 25)
    logger.info(
        "Retrieval started: collection=%s file_ids=%s owner_ids=%s k=%d candidate_limit=%d "
        "filters=%s query=%r",
        store.collection_name,
        list(file_ids),
        list(owner_ids),
        k,
        candidate_limit,
        filters or {},
        preview_text(query),
    )

    query_vector = embedder.embed_query(query)
    tokens = extract_keyword_tokens(query)
    safe_lexemes: List[str] = []
    for tok in tokens:
        for lex in re.findall(r"[A-Za-z0-9\u0590-\u05ff\u0600-\u06ff\u0400-\u04ff]+", tok):
            if len(lex) >= 2:
                safe_lexemes.append(lex)
    ts_or_query = " | ".join(dict.fromkeys(safe_lexemes))
    logger.info(
        "Keyword extraction: tokens=%s ts_or_query=%r",
        tokens,
        ts_or_query,
    )

    with store.connection() as conn:
        with conn.cursor() as cur:
            # 1. Dense vector search on metadata-filtered rows
            dense_started = time.perf_counter()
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
            dense_ms = (time.perf_counter() - dense_started) * 1000.0

            # 2. Mandatory keyword search on same metadata-filtered rows ('simple' preserves exact drugs, ICDs, units)
            keyword_rows: List[Dict[str, Any]] = []
            keyword_ms = 0.0
            if ts_or_query:
                kw_started = time.perf_counter()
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
                keyword_ms = (time.perf_counter() - kw_started) * 1000.0

    logger.info(
        "Vector DB search completed: dense_hits=%d (%.1fms) keyword_hits=%d (%.1fms)",
        len(dense_rows),
        dense_ms,
        len(keyword_rows),
        keyword_ms,
    )

    all_fused = reciprocal_rank_fusion(dense_rows, keyword_rows, query=query)
    fused = all_fused[:k]
    logger.info(
        "RRF fusion completed: unique_parents=%d returned=%d",
        len(all_fused),
        len(fused),
    )

    results: List[Tuple[Dict[str, Any], float]] = []
    for rank, row in enumerate(fused, start=1):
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
        logger.info(
            "Retrieved chunk #%d: file_id=%s parent_id=%s title=%r section=%r (%s) page=%s "
            "hybrid_score=%.6f dense_distance=%s keyword_rank=%.4f distance=%.4f "
            "child_preview=%r parent_preview=%r",
            rank,
            row["file_id"],
            row["parent_id"],
            row["parent_title"],
            row["section_header"],
            row["section_type"],
            child_meta.get("page"),
            row["hybrid_score"],
            f"{row['dense_distance']:.4f}" if row.get("dense_distance") is not None else "null",
            float(row.get("keyword_rank") or 0.0),
            distance,
            preview_text(row.get("chunk_text")),
            preview_text(row.get("parent_content")),
        )
        results.append(({"page_content": row["parent_content"], "metadata": metadata}, distance))

    total_ms = (time.perf_counter() - total_started) * 1000.0
    logger.info("Retrieval finished: returned=%d total_ms=%.1f", len(results), total_ms)
    write_pipeline_file_log(
        "VECTOR_DB_RETRIEVE",
        {
            "collection_name": store.collection_name,
            "query": preview_text(query, max_chars=0),
            "file_ids": list(file_ids),
            "owner_ids": list(owner_ids),
            "k": k,
            "filters": filters or {},
            "query_embedding_dim": len(query_vector),
            "keyword_tokens": tokens,
            "ts_or_query": ts_or_query,
            "dense_search": {
                "hits_count": len(dense_rows),
                "elapsed_ms": round(dense_ms, 2),
                "candidates": [
                    {
                        "dense_rank": idx,
                        "chunk_id": r.get("chunk_id"),
                        "parent_id": r.get("parent_id"),
                        "section_header": r.get("section_header"),
                        "dense_distance": round(float(r["dense_distance"]), 6)
                        if r.get("dense_distance") is not None
                        else None,
                        "preview": preview_text(r.get("chunk_text")),
                    }
                    for idx, r in enumerate(dense_rows, start=1)
                ],
            },
            "keyword_search": {
                "hits_count": len(keyword_rows),
                "elapsed_ms": round(keyword_ms, 2),
                "candidates": [
                    {
                        "keyword_rank_pos": idx,
                        "chunk_id": r.get("chunk_id"),
                        "parent_id": r.get("parent_id"),
                        "section_header": r.get("section_header"),
                        "keyword_rank": round(float(r.get("keyword_rank") or 0.0), 6),
                        "preview": preview_text(r.get("chunk_text")),
                    }
                    for idx, r in enumerate(keyword_rows, start=1)
                ],
            },
            "rrf_unique_parents": len(all_fused),
            "final_retrieved_chunks_count": len(results),
            "total_ms": round(total_ms, 2),
            "retrieved_chunks": [
                {
                    "rank": idx,
                    "file_id": doc["metadata"]["file_id"],
                    "parent_id": doc["metadata"]["parent_id"],
                    "parent_title": doc["metadata"]["parent_title"],
                    "section_header": doc["metadata"]["section_header"],
                    "section_type": doc["metadata"]["section_type"],
                    "page": doc["metadata"]["page"],
                    "hybrid_score": doc["metadata"]["hybrid_score"],
                    "distance": round(float(dist), 6),
                    "matched_child_text": preview_text(doc["metadata"].get("matched_child_text")),
                    "parent_content_preview": preview_text(doc.get("page_content")),
                }
                for idx, (doc, dist) in enumerate(results, start=1)
            ],
        },
    )
    return results
