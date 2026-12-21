"""FastAPI Healthcare RAG service compatible with LibreChat's rag_api contract."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import jwt
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from .chunking import build_healthcare_parent_child_chunks
from .dictionaries.headers import load_haitian_creole_dictionary
from .embeddings import OllamaEmbeddingClient
from .extract import extract_text_from_bytes, get_env_int
from .log import configure_logging, get_logger, preview_text
from .retrieval import hybrid_retrieve
from .storage import HealthcareVectorStore

configure_logging()
logger = get_logger("main")

store = HealthcareVectorStore()
embedder = OllamaEmbeddingClient()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting Healthcare RAG API: embeddings_provider=%s embeddings_model=%s ollama_url=%s collection=%s",
        os.getenv("EMBEDDINGS_PROVIDER", "ollama"),
        embedder.model,
        embedder.base_url,
        store.collection_name,
    )
    # Fail fast if the manually validated Haitian Creole dictionary is malformed.
    load_haitian_creole_dictionary()
    store.ensure_schema()
    logger.info("Healthcare RAG API ready")
    yield


app = FastAPI(title="LibreChat Healthcare RAG API", version="1.0.0", lifespan=lifespan)


def get_current_user_id(authorization: Optional[str] = Header(default=None)) -> str:
    secret = os.getenv("JWT_SECRET")
    if not authorization or not authorization.startswith("Bearer "):
        if not secret:
            return "public"
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization[7:].strip()
    if not secret:
        return "public"
    try:
        payload = jwt.decode(token, secret, algorithms=["HS256"])
        user_id = payload.get("id") or payload.get("userId") or payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Token missing user id")
        return str(user_id)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid bearer token") from exc


class QueryFilters(BaseModel):
    language: Optional[str] = None
    section_type: Optional[str] = None
    drug_name: Optional[str] = None
    access_group: Optional[str] = None


class QueryRequest(BaseModel):
    file_id: str
    query: str
    k: int = 15
    entity_id: Optional[str] = None
    filters: Optional[QueryFilters] = None


class QueryMultipleRequest(BaseModel):
    file_ids: List[str]
    query: str
    k: int = 15
    entity_id: Optional[str] = None
    filters: Optional[QueryFilters] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "embeddings_provider": os.getenv("EMBEDDINGS_PROVIDER", "ollama"),
        "embeddings_model": embedder.model,
        "pipeline": "healthcare-structural-parent-child-hybrid",
    }


@app.post("/embed")
async def embed_file(
    file_id: str = Form(...),
    file: UploadFile = File(...),
    entity_id: Optional[str] = Form(default=None),
    storage_metadata: Optional[str] = Form(default=None),
    user_id: str = Depends(get_current_user_id),
) -> Dict[str, Any]:
    started = time.perf_counter()
    raw_bytes = await file.read()
    filename = file.filename or f"{file_id}.txt"
    owner_id = entity_id.strip() if entity_id and entity_id.strip() else user_id
    logger.info(
        "POST /embed received: file_id=%s filename=%s content_type=%s bytes=%d user_id=%s owner_id=%s",
        file_id,
        filename,
        file.content_type,
        len(raw_bytes),
        user_id,
        owner_id,
    )
    text, known_type = extract_text_from_bytes(raw_bytes, filename, file.content_type)
    if not known_type or not text.strip():
        logger.warning(
            "POST /embed refused: file_id=%s filename=%s known_type=%s empty_text=%s",
            file_id,
            filename,
            known_type,
            not text.strip(),
        )
        return {
            "status": False,
            "known_type": known_type,
            "file_id": file_id,
            "error": {
                "code": "RAG_EMBEDDING_REFUSED",
                "side_effects": "none",
            },
        }

    meta_dict: Dict[str, Any] = {}
    if storage_metadata:
        try:
            parsed = json.loads(storage_metadata)
            if isinstance(parsed, dict):
                meta_dict = parsed
        except json.JSONDecodeError:
            meta_dict = {}

    child_max_chars = get_env_int("CHUNK_SIZE", 1200)
    parents, children = build_healthcare_parent_child_chunks(
        text,
        filename=filename,
        language=meta_dict.get("language"),
        drug_name=meta_dict.get("drug_name"),
        access_group=meta_dict.get("access_group") or os.getenv("RAG_ACCESS_GROUP") or None,
        child_max_chars=child_max_chars,
    )
    if not children:
        logger.warning("POST /embed refused (no chunks): file_id=%s filename=%s", file_id, filename)
        return {
            "status": False,
            "known_type": True,
            "file_id": file_id,
            "error": {
                "code": "RAG_EMBEDDING_REFUSED",
                "side_effects": "none",
            },
        }

    vectors = embedder.embed_documents([c.embed_text for c in children])
    store.upsert_file_chunks(
        file_id=file_id,
        user_id=owner_id,
        source=filename,
        parents=parents,
        children=children,
        embeddings=vectors,
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "POST /embed completed: file_id=%s filename=%s owner_id=%s parents=%d chunks=%d total_ms=%.1f",
        file_id,
        filename,
        owner_id,
        len(parents),
        len(children),
        total_ms,
    )
    return {
        "status": True,
        "known_type": True,
        "file_id": file_id,
        "parents": len(parents),
        "chunks": len(children),
    }


@app.post("/query")
def query_file(
    body: QueryRequest,
    user_id: str = Depends(get_current_user_id),
):
    started = time.perf_counter()
    owners = [user_id]
    if body.entity_id and body.entity_id.strip():
        owners.append(body.entity_id.strip())
    filters_dict = body.filters.model_dump(exclude_none=True) if body.filters else None
    logger.info(
        "POST /query received: file_id=%s owners=%s k=%d filters=%s query=%r",
        body.file_id,
        owners,
        body.k,
        filters_dict or {},
        preview_text(body.query),
    )
    results = hybrid_retrieve(
        store=store,
        embedder=embedder,
        query=body.query,
        file_ids=[body.file_id],
        owner_ids=owners,
        k=body.k,
        filters=filters_dict,
    )
    logger.info(
        "POST /query completed: file_id=%s hits=%d total_ms=%.1f",
        body.file_id,
        len(results),
        (time.perf_counter() - started) * 1000.0,
    )
    return results


@app.post("/query_multiple")
def query_multiple_files(
    body: QueryMultipleRequest,
    user_id: str = Depends(get_current_user_id),
):
    started = time.perf_counter()
    owners = [user_id]
    if body.entity_id and body.entity_id.strip():
        owners.append(body.entity_id.strip())
    filters_dict = body.filters.model_dump(exclude_none=True) if body.filters else None
    logger.info(
        "POST /query_multiple received: file_ids=%s owners=%s k=%d filters=%s query=%r",
        body.file_ids,
        owners,
        body.k,
        filters_dict or {},
        preview_text(body.query),
    )
    results = hybrid_retrieve(
        store=store,
        embedder=embedder,
        query=body.query,
        file_ids=body.file_ids,
        owner_ids=owners,
        k=body.k,
        filters=filters_dict,
    )
    logger.info(
        "POST /query_multiple completed: file_count=%d hits=%d total_ms=%.1f",
        len(body.file_ids),
        len(results),
        (time.perf_counter() - started) * 1000.0,
    )
    return results


@app.get("/documents/{file_id}/context")
def get_document_context(
    file_id: str,
    entity_id: Optional[str] = None,
    user_id: str = Depends(get_current_user_id),
) -> str:
    owners = [user_id]
    if entity_id and entity_id.strip():
        owners.append(entity_id.strip())
    logger.info("GET /documents/%s/context: owners=%s", file_id, owners)
    return store.get_full_context(file_id=file_id, owner_ids=owners)


@app.delete("/documents")
def delete_documents(
    file_ids: List[str] = Body(...),
    user_id: str = Depends(get_current_user_id),
) -> Dict[str, Any]:
    logger.info("DELETE /documents: file_ids=%s user_id=%s", file_ids, user_id)
    deleted = store.delete_files(file_ids=file_ids, user_id=user_id)
    return {"deleted": deleted}


@app.get("/ids")
def list_ids(user_id: str = Depends(get_current_user_id)) -> List[str]:
    logger.info("GET /ids: user_id=%s", user_id)
    return store.list_file_ids(user_id=user_id)


@app.post("/text")
async def parse_text(
    file: UploadFile = File(...),
    _user_id: str = Depends(get_current_user_id),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    filename = file.filename or "document.txt"
    logger.info("POST /text: filename=%s bytes=%d", filename, len(raw_bytes))
    text, known_type = extract_text_from_bytes(raw_bytes, filename, file.content_type)
    return {"text": text, "known_type": known_type, "filename": filename}
