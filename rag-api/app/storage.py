"""PostgreSQL + pgvector storage layer for parent protocols and contextualized child chunks."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from .chunking import ChildChunk, ParentProtocol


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
                return [row["file_id"] for row in cur.fetchall()]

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
        return "\n\n".join(f"# {row['parent_title']}\n{row['content']}" for row in rows)
