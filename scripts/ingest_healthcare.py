#!/usr/bin/env python3
"""Bulk-ingest PDF and clinical documents from ./healthcare-docs into LibreChat's Healthcare RAG pipeline."""

from __future__ import annotations

import argparse
import getpass
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".tsv", ".json", ".html", ".htm"}
DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "healthcare-docs"
MANIFEST_NAME = ".ingested.json"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def build_multipart_body(
    fields: Dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> Tuple[bytes, str]:
    boundary = f"----LibreChatIngest{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    for name, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    chunks.extend(
        [
            f"--{boundary}\r\n".encode("utf-8"),
            (
                f'Content-Disposition: form-data; name="{file_field}"; '
                f'filename="{filename}"\r\n'
            ).encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
            file_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def login(base_url: str, email: str, password: str) -> str:
    payload = json.dumps({"email": email, "password": password}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/auth/login",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Login failed ({exc.code}): {body}") from exc

    token = data.get("token")
    if not token:
        raise RuntimeError(f"Login succeeded but no JWT token returned: {data}")
    return str(token)


def list_agents(base_url: str, token: str) -> List[Dict[str, str]]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/agents",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GET /api/agents failed ({exc.code}): {err_body}") from exc

    if not raw.strip():
        raise RuntimeError("GET /api/agents returned an empty response")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GET /api/agents returned non-JSON response: {raw[:300]}") from exc

    items = payload.get("data", payload) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    return [
        {"id": str(a.get("id", "")), "name": str(a.get("name", "(unnamed)"))}
        for a in items
        if isinstance(a, dict) and a.get("id")
    ]


def upload_document(
    *,
    base_url: str,
    token: str,
    file_path: Path,
    agent_id: Optional[str],
    timeout: int = 1800,
) -> Dict[str, object]:
    mime_type, _ = mimetypes.guess_type(file_path.name)
    if not mime_type:
        mime_type = "application/pdf" if file_path.suffix.lower() == ".pdf" else "text/plain"

    fields: Dict[str, str] = {
        "file_id": str(uuid.uuid4()),
        "endpoint": "agents",
        "tool_resource": "file_search",
    }
    if agent_id:
        fields["agent_id"] = agent_id
    else:
        fields["message_file"] = "true"

    body, content_header = build_multipart_body(
        fields=fields,
        file_field="file",
        filename=file_path.name,
        file_bytes=file_path.read_bytes(),
        content_type=mime_type,
    )
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/files",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": content_header,
            "Accept": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
        },
        method="POST",
    )
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return {"raw": raw}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 503) and attempt < 3:
                wait_s = 10 * attempt
                print(f"  [RETRY] HTTP {exc.code}, waiting {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    raise RuntimeError("Upload failed after retries")


def collect_documents(docs_dir: Path) -> List[Path]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents folder does not exist: {docs_dir}")
    files = [
        p
        for p in sorted(docs_dir.rglob("*"))
        if p.is_file() and p.name != MANIFEST_NAME and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def load_manifest(manifest_path: Path) -> Dict[str, dict]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload documents from ./healthcare-docs through LibreChat into the Healthcare RAG vector database."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help=f"Directory containing PDFs/documents (default: {DEFAULT_DOCS_DIR})",
    )
    parser.add_argument(
        "--url",
        default=os.getenv("LIBRECHAT_URL", "http://localhost:3080"),
        help="LibreChat base URL (default: http://localhost:3080)",
    )
    parser.add_argument("--email", default=os.getenv("LIBRECHAT_EMAIL"), help="LibreChat login email")
    parser.add_argument(
        "--password",
        default=os.getenv("LIBRECHAT_PASSWORD"),
        help="LibreChat login password",
    )
    parser.add_argument("--token", default=os.getenv("LIBRECHAT_TOKEN"), help="Existing Bearer JWT token")
    parser.add_argument(
        "--agent-id",
        default=os.getenv("LIBRECHAT_AGENT_ID"),
        help="Optional Agent ID to attach all uploaded PDFs to its File Search knowledge base",
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="List your LibreChat Agents (ID + Name) and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest files even if already recorded in .ingested.json",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Per-file upload/embedding timeout in seconds (default: 1800)",
    )
    args = parser.parse_args()

    token = args.token
    if not token:
        email = args.email or input("LibreChat email: ").strip()
        password = args.password or getpass.getpass("LibreChat password: ")
        token = login(args.url, email, password)

    if args.list_agents:
        agents = list_agents(args.url, token)
        if not agents:
            print("No agents found for this user.")
        else:
            for agent in agents:
                print(f"{agent['id']}\t{agent['name']}")
        return 0

    docs = collect_documents(args.dir)
    if not docs:
        print(f"No supported documents found in {args.dir}")
        return 0

    manifest_path = args.dir / MANIFEST_NAME
    manifest = load_manifest(manifest_path)

    succeeded = 0
    skipped = 0
    failed = 0

    for doc_path in docs:
        rel = str(doc_path.relative_to(args.dir))
        stat = doc_path.stat()
        prev = manifest.get(rel)
        if (
            not args.force
            and isinstance(prev, dict)
            and prev.get("size") == stat.st_size
            and prev.get("mtime_ns") == stat.st_mtime_ns
        ):
            print(f"[SKIP] {rel} (already ingested)")
            skipped += 1
            continue

        print(f"[INGEST] {rel} -> {args.url}/api/files ...", flush=True)
        try:
            result = upload_document(
                base_url=args.url,
                token=token,
                file_path=doc_path,
                agent_id=args.agent_id,
                timeout=args.timeout,
            )
            file_id = result.get("file_id", "unknown")
            embedded = result.get("embedded", False)
            print(f"  [OK] file_id={file_id} embedded={embedded}")
            manifest[rel] = {
                "file_id": file_id,
                "embedded": embedded,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "agent_id": args.agent_id,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            succeeded += 1
        except Exception as exc:
            print(f"  [FAIL] {rel}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\nDone: {succeeded} ingested, {skipped} skipped, {failed} failed.")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
