"""PostgreSQL + pgvector storage layer for parent protocols and contextualized child chunks."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from .chunking import ChildChunk, ParentProtocol
from .log import get_logger, preview_text, write_pipeline_file_log

logger = get_logger("storage")


def build_pg_dsn() -> str:
    host = os.getenv("DB_HOST", "vectordb")
    port = os.getenv("DB_PORT", "5432")
    dbname = os.getenv("POSTGRES_DB", "mydatabase")
    user = os.getenv("POSTGRES_USER", "myuser")
    password = os.getenv("POSTGRES_PASSWORD", "mypassword")
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


class HealthcareVectorStore:
    def __init__(self, dsn: Optional[str] = None, collection_name: Optional[str] = None) -> None:
        self.dsn = dsn or build_pg_dsn()
        self.collection_name = collection_name or os.getenv("COLLECTION_NAME") or "librechat_documents"

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            register_vector(conn)
            yield conn

    def ensure_schema(self) -> None:
        started = time.perf_counter()
        logger.info("Vector DB ensure_schema started: collection=%s", self.collection_name)
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hc_parent_protocols (
                        parent_id TEXT PRIMARY KEY,
                        collection_name TEXT NOT NULL,
                        file_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        source TEXT NOT NULL,
                        parent_title TEXT NOT NULL,
                        language TEXT NOT NULL,
                        drug_name TEXT,
                        access_group TEXT,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hc_parents_lookup
                    ON hc_parent_protocols (collection_name, file_id, user_id);
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hc_child_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        parent_id TEXT NOT NULL REFERENCES hc_parent_protocols(parent_id) ON DELETE CASCADE,
                        collection_name TEXT NOT NULL,
                        file_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        source TEXT NOT NULL,
                        section_type TEXT NOT NULL,
                        section_header TEXT NOT NULL,
                        language TEXT NOT NULL,
                        drug_name TEXT,
                        access_group TEXT,
                        chunk_text TEXT NOT NULL,
                        embed_text TEXT NOT NULL,
                        embedding vector NOT NULL,
                        fts tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(embed_text, ''))) STORED,
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hc_children_lookup
                    ON hc_child_chunks (collection_name, file_id, user_id);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hc_children_filters
                    ON hc_child_chunks (language, section_type, drug_name, access_group);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hc_children_fts
                    ON hc_child_chunks USING GIN (fts);
                    """
                )
            conn.commit()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "Vector DB ensure_schema finished: collection=%s elapsed_ms=%.1f",
            self.collection_name,
            elapsed_ms,
        )

    def upsert_file_chunks(
        self,
        *,
        file_id: str,
        user_id: str,
        source: str,
        parents: Sequence[ParentProtocol],
        children: Sequence[ChildChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(children) != len(embeddings):
            raise ValueError("children and embeddings lengths must match")

        started = time.perf_counter()
        vector_dim = len(embeddings[0]) if embeddings else 0
        logger.info(
            "Vector DB upsert started: collection=%s file_id=%s user_id=%s source=%s "
            "parents=%d children=%d vector_dim=%d",
            self.collection_name,
            file_id,
            user_id,
            source,
            len(parents),
            len(children),
            vector_dim,
        )

        with self.connection() as conn:
            with conn.cursor() as cur:
                # Replace prior copy for same (collection, file_id, user_id) atomically
                cur.execute(
                    """
                    DELETE FROM hc_parent_protocols
                    WHERE collection_name = %s AND file_id = %s AND user_id = %s
                    """,
                    (self.collection_name, file_id, user_id),
                )
                deleted_prior = cur.rowcount or 0
                if deleted_prior:
                    logger.info(
                        "Vector DB replaced prior rows: file_id=%s user_id=%s deleted_parents=%d",
                        file_id,
                        user_id,
                        deleted_prior,
                    )

                for parent in parents:
                    meta = {
                        "source": source,
                        "file_id": file_id,
                        "user_id": user_id,
                        "parent_title": parent.parent_title,
                        "language": parent.language,
                        "drug_name": parent.drug_name,
                        "access_group": parent.access_group,
                        "section_types": parent.section_types,
                        "diagnosis_codes": parent.diagnosis_codes,
                        "safety_warnings": parent.safety_warnings,
                        "dosage_conditions": parent.dosage_conditions,
                        "has_negation": parent.has_negation,
                    }
                    cur.execute(
                        """
                        INSERT INTO hc_parent_protocols (
                            parent_id, collection_name, file_id, user_id, source,
                            parent_title, language, drug_name, access_group, content, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                        """,
                        (
                            parent.parent_id,
                            self.collection_name,
                            file_id,
                            user_id,
                            source,
                            parent.parent_title,
                            parent.language,
                            parent.drug_name,
                            parent.access_group,
                            parent.content,
                            json.dumps(meta),
                        ),
                    )

                for child, vector in zip(children, embeddings):
                    meta = {
                        "source": source,
                        "file_id": file_id,
                        "user_id": user_id,
                        "page": child.page,
                        "parent_id": child.parent_id,
                        "parent_title": child.parent_title,
                        "section_type": child.section_type,
                        "section_header": child.section_header,
                        "hierarchy_path": child.hierarchy_path,
                        "language": child.language,
                        "drug_name": child.drug_name,
                        "access_group": child.access_group,
                        "diagnosis_codes": child.diagnosis_codes,
                        "dosage_units": child.dosage_units,
                        "safety_warnings": child.safety_warnings,
                        "dosage_conditions": child.dosage_conditions,
                        "has_negation": child.has_negation,
                    }
                    cur.execute(
                        """
                        INSERT INTO hc_child_chunks (
                            chunk_id, parent_id, collection_name, file_id, user_id, source,
                            section_type, section_header, language, drug_name, access_group,
                            chunk_text, embed_text, embedding, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                        """,
                        (
                            child.chunk_id,
                            child.parent_id,
                            self.collection_name,
                            file_id,
                            user_id,
                            source,
                            child.section_type,
                            child.section_header,
                            child.language,
                            child.drug_name,
                            child.access_group,
                            child.chunk_text,
                            child.embed_text,
                            list(vector),
                            json.dumps(meta),
                        ),
                    )
            conn.commit()
            with conn.cursor() as verify_cur:
                verify_cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM hc_parent_protocols
                    WHERE collection_name = %s AND file_id = %s AND user_id = %s
                    """,
                    (self.collection_name, file_id, user_id),
                )
                verified_parents = int((verify_cur.fetchone() or {}).get("cnt", 0))
                verify_cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM hc_child_chunks
                    WHERE collection_name = %s AND file_id = %s AND user_id = %s
                    """,
                    (self.collection_name, file_id, user_id),
                )
                verified_children = int((verify_cur.fetchone() or {}).get("cnt", 0))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "Vector DB upsert committed: collection=%s file_id=%s user_id=%s "
            "stored_parents=%d (db_verified=%d) stored_children=%d (db_verified=%d) vector_dim=%d elapsed_ms=%.1f",
            self.collection_name,
            file_id,
            user_id,
            len(parents),
            verified_parents,
            len(children),
            verified_children,
            vector_dim,
            elapsed_ms,
        )
        write_pipeline_file_log(
            "VECTOR_DB_STORE",
            {
                "database": "postgresql+pgvector",
                "collection_name": self.collection_name,
                "file_id": file_id,
                "user_id": user_id,
                "source": source,
                "replaced_prior_parents": deleted_prior,
                "elapsed_ms": round(elapsed_ms, 2),
                "tables": {
                    "hc_parent_protocols": {
                        "inserted_rows": len(parents),
                        "verified_db_rows": verified_parents,
                        "rows_preview": [
                            {
                                "parent_id": p.parent_id,
                                "parent_title": p.parent_title,
                                "language": p.language,
                                "drug_name": p.drug_name,
                                "access_group": p.access_group,
                                "section_types": p.section_types,
                                "diagnosis_codes": p.diagnosis_codes,
                                "content_chars": len(p.content),
                                "content_preview": preview_text(p.content),
                            }
                            for p in parents[:10]
                        ],
                    },
                    "hc_child_chunks": {
                        "inserted_rows": len(children),
                        "verified_db_rows": verified_children,
                        "vector_dim": vector_dim,
                        "fts_tsvector_generated": True,
                        "rows_preview": [
                            {
                                "chunk_id": c.chunk_id,
                                "parent_id": c.parent_id,
                                "section_type": c.section_type,
                                "section_header": c.section_header,
                                "page": c.page,
                                "language": c.language,
                                "drug_name": c.drug_name,
                                "embedding_dim": len(vec),
                                "embedding_first_5_dims": [round(float(v), 6) for v in vec[:5]],
                                "embed_text_preview": preview_text(c.embed_text),
                                "chunk_text_preview": preview_text(c.chunk_text),
                            }
                            for c, vec in list(zip(children, embeddings))[:10]
                        ],
                    },
                },
            },
        )

    def delete_files(self, file_ids: Sequence[str], user_id: Optional[str] = None) -> int:
        if not file_ids:
            return 0
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id:
                    cur.execute(
                        """
                        DELETE FROM hc_parent_protocols
                        WHERE collection_name = %s AND file_id = ANY(%s) AND user_id = %s
                        """,
                        (self.collection_name, list(file_ids), user_id),
                    )
                else:
                    cur.execute(
                        """
                        DELETE FROM hc_parent_protocols
                        WHERE collection_name = %s AND file_id = ANY(%s)
                        """,
                        (self.collection_name, list(file_ids)),
                    )
                deleted = cur.rowcount or 0
            conn.commit()
        logger.info(
            "Vector DB delete_files: collection=%s file_ids=%s user_id=%s deleted_parents=%d",
            self.collection_name,
            list(file_ids),
            user_id,
            deleted,
        )
        return deleted

    def list_file_ids(self, user_id: str) -> List[str]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT file_id
                    FROM hc_parent_protocols
                    WHERE collection_name = %s AND user_id = %s
                    ORDER BY file_id
                    """,
                    (self.collection_name, user_id),
                )
                file_ids = [row["file_id"] for row in cur.fetchall()]
        logger.info(
            "Vector DB list_file_ids: collection=%s user_id=%s count=%d",
            self.collection_name,
            user_id,
            len(file_ids),
        )
        return file_ids

    def get_full_context(self, file_id: str, owner_ids: Sequence[str]) -> str:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT parent_title, content
                    FROM hc_parent_protocols
                    WHERE collection_name = %s AND file_id = %s AND user_id = ANY(%s)
                    ORDER BY created_at ASC
                    """,
                    (self.collection_name, file_id, list(owner_ids)),
                )
                rows = cur.fetchall()
        full_text = "\n\n".join(f"# {row['parent_title']}\n{row['content']}" for row in rows)
        logger.info(
            "Vector DB get_full_context: file_id=%s owner_ids=%s parents=%d chars=%d",
            file_id,
            list(owner_ids),
            len(rows),
            len(full_text),
        )
        return full_text
