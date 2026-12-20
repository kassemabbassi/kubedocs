"""Build and validate a persisted documentation corpus."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from app.config import (
    CHILD_MAX_CHARS,
    CHILD_TARGET_CHARS,
    CHILDREN_FILE,
    CHUNKING_VERSION,
    CODE_BLOCK_MAX_CHARS,
    EMBEDDING_MODEL,
    HARD_MAX_CHARS,
    MANIFEST_FILE,
    MIN_CHILD_CHARS,
    MIN_CONTENT_WORDS,
    OVERLAP_CHARS,
    PARENT_MAX_CHARS,
    PARENTS_FILE,
    RAW_DOCS_DIR,
    SECTIONS,
    VERSIONS,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.storage import (
    _write_bytes_atomically,
    write_jsonl,
)
from app.schemas import Chunk, Document, Parent

CONTENT_TYPES = {"concept", "task", "tutorial", "index", "unknown"}


class FileInfo(TypedDict):
    """Integrity metadata for one persisted file."""

    sha256: str
    bytes: int
    records: int


class CorpusCounts(TypedDict):
    """Corpus totals stored in the build manifest."""

    chunks: int
    parents: int
    chunks_per_version: dict[str, int]
    parents_per_version: dict[str, int]
    chunks_with_code: int


class Manifest(TypedDict):
    """Stable manifest structure describing one completed corpus build."""

    created_at: str
    chunking_version: str
    versions: list[str]
    sections: list[str]
    source_commits: dict[str, str | None]
    documents: int
    documents_without_chunks: list[str]
    counts: CorpusCounts
    parameters: dict[str, int]
    models: dict[str, str]
    files: dict[str, FileInfo]


def build_corpus(
    documents: list[Document],
) -> tuple[list[Chunk], list[Parent], list[str]]:
    """Build chunks and parents in document order and list empty documents."""
    chunks: list[Chunk] = []
    parents: list[Parent] = []
    empty_docs: list[str] = []
    for document in documents:
        document_chunks, document_parents = chunk_document(document)
        chunks.extend(document_chunks)
        parents.extend(document_parents)
        if not document_chunks:
            empty_docs.append(document.doc_id)
    return chunks, parents, empty_docs


def _failure_message(name: str, examples: list[str]) -> str | None:
    """Format one validation failure type with no more than five examples."""
    if not examples:
        return None
    return f"{name}: {len(examples)} failure(s); examples: {examples[:5]}"


def validate_corpus(chunks: list[Chunk], parents: list[Parent]) -> list[str]:
    """Return counted validation failures for chunks and their parents."""
    errors: list[str] = []
    chunk_id_counts: dict[str, int] = {}
    parent_id_counts: dict[str, int] = {}
    for chunk in chunks:
        chunk_id_counts[chunk.chunk_id] = chunk_id_counts.get(chunk.chunk_id, 0) + 1
    for parent in parents:
        parent_id_counts[parent.parent_id] = parent_id_counts.get(parent.parent_id, 0) + 1

    failure_groups: list[tuple[str, list[str]]] = [
        (
            "duplicate chunk_id",
            [
                chunk_id
                for chunk_id, count in chunk_id_counts.items()
                if count > 1
            ],
        ),
        (
            "duplicate parent_id",
            [
                parent_id
                for parent_id, count in parent_id_counts.items()
                if count > 1
            ],
        ),
    ]

    parent_by_id = {parent.parent_id: parent for parent in parents}
    invalid_parent_links = [
        chunk.chunk_id
        for chunk in chunks
        if (
            chunk.parent_id not in parent_by_id
            or parent_by_id[chunk.parent_id].doc_id != chunk.doc_id
            or parent_by_id[chunk.parent_id].version != chunk.version
        )
    ]
    children_parent_ids = {chunk.parent_id for chunk in chunks}
    failure_groups.extend(
        [
            ("invalid chunk parent", invalid_parent_links),
            (
                "parent without child",
                [
                    parent.parent_id
                    for parent in parents
                    if parent.parent_id not in children_parent_ids
                ],
            ),
            (
                "chunk with empty text",
                [chunk.chunk_id for chunk in chunks if not chunk.text.strip()],
            ),
            (
                "chunk with empty embed_text",
                [chunk.chunk_id for chunk in chunks if not chunk.embed_text.strip()],
            ),
            (
                "chunk with empty heading_path",
                [
                    chunk.chunk_id
                    for chunk in chunks
                    if not chunk.heading_path
                    or any(not heading.strip() for heading in chunk.heading_path)
                ],
            ),
            (
                "parent with empty text",
                [parent.parent_id for parent in parents if not parent.text.strip()],
            ),
            (
                f"chunk above HARD_MAX_CHARS ({HARD_MAX_CHARS})",
                [
                    chunk.chunk_id
                    for chunk in chunks
                    if len(chunk.text) > HARD_MAX_CHARS
                ],
            ),
            (
                f"parent above PARENT_MAX_CHARS ({PARENT_MAX_CHARS})",
                [
                    parent.parent_id
                    for parent in parents
                    if len(parent.text) > PARENT_MAX_CHARS
                ],
            ),
            (
                "URL ending with #",
                [
                    f"chunk {chunk.chunk_id}"
                    for chunk in chunks
                    if chunk.url.endswith("#")
                ]
                + [
                    f"parent {parent.parent_id}"
                    for parent in parents
                    if parent.url.endswith("#")
                ],
            ),
            (
                "unsupported content_type",
                [
                    f"{chunk.chunk_id} ({chunk.content_type!r})"
                    for chunk in chunks
                    if chunk.content_type not in CONTENT_TYPES
                ],
            ),
            (
                "unknown chunk version",
                [
                    f"{chunk.chunk_id} ({chunk.version!r})"
                    for chunk in chunks
                    if chunk.version not in VERSIONS
                ],
            ),
            (
                "unknown parent version",
                [
                    f"{parent.parent_id} ({parent.version!r})"
                    for parent in parents
                    if parent.version not in VERSIONS
                ],
            ),
        ]
    )
    for name, examples in failure_groups:
        message = _failure_message(name, examples)
        if message:
            errors.append(message)
    return errors


def git_commit_of(path: Path) -> str | None:
    """Return the repository commit for a path, or None when git fails."""
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    return result.stdout.strip()


def make_manifest(
    chunks: list[Chunk],
    parents: list[Parent],
    documents: list[Document],
    empty_docs: list[str],
    files: dict[str, FileInfo],
) -> Manifest:
    """Create the versioned build manifest from corpus records and files."""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "chunking_version": CHUNKING_VERSION,
        "versions": list(VERSIONS),
        "sections": list(SECTIONS),
        "source_commits": {
            version: git_commit_of(RAW_DOCS_DIR / version)
            for version in VERSIONS
        },
        "documents": len(documents),
        "documents_without_chunks": list(empty_docs),
        "counts": {
            "chunks": len(chunks),
            "parents": len(parents),
            "chunks_per_version": {
                version: sum(chunk.version == version for chunk in chunks)
                for version in VERSIONS
            },
            "parents_per_version": {
                version: sum(parent.version == version for parent in parents)
                for version in VERSIONS
            },
            "chunks_with_code": sum(chunk.has_code for chunk in chunks),
        },
        "parameters": {
            "CHILD_TARGET_CHARS": CHILD_TARGET_CHARS,
            "CHILD_MAX_CHARS": CHILD_MAX_CHARS,
            "MIN_CHILD_CHARS": MIN_CHILD_CHARS,
            "CODE_BLOCK_MAX_CHARS": CODE_BLOCK_MAX_CHARS,
            "HARD_MAX_CHARS": HARD_MAX_CHARS,
            "PARENT_MAX_CHARS": PARENT_MAX_CHARS,
            "OVERLAP_CHARS": OVERLAP_CHARS,
            "MIN_CONTENT_WORDS": MIN_CONTENT_WORDS,
        },
        "models": {"embedding": EMBEDDING_MODEL},
        "files": files,
    }


def write_corpus(
    chunks: list[Chunk],
    parents: list[Parent],
    documents: list[Document],
    empty_docs: list[str],
    out_dir: Path,
) -> Manifest:
    """Write JSONL data first and atomically publish the manifest last."""
    children_path = out_dir / CHILDREN_FILE.name
    parents_path = out_dir / PARENTS_FILE.name
    manifest_path = out_dir / MANIFEST_FILE.name
    try:
        manifest_path.unlink()
    except FileNotFoundError:
        pass

    children_count, children_hash = write_jsonl(children_path, chunks)
    parents_count, parents_hash = write_jsonl(parents_path, parents)
    files: dict[str, FileInfo] = {
        children_path.name: {
            "sha256": children_hash,
            "bytes": children_path.stat().st_size,
            "records": children_count,
        },
        parents_path.name: {
            "sha256": parents_hash,
            "bytes": parents_path.stat().st_size,
            "records": parents_count,
        },
    }
    manifest = make_manifest(chunks, parents, documents, empty_docs, files)
    manifest_bytes = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _write_bytes_atomically(manifest_path, manifest_bytes)
    return manifest
