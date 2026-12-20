import json
import time
from dataclasses import replace

import app.ingestion.build as build
from app.config import CHILDREN_FILE, MANIFEST_FILE, PARENTS_FILE
from app.ingestion.build import build_corpus, validate_corpus, write_corpus
from app.ingestion.storage import file_sha256, load_chunks, load_parents
from app.schemas import Chunk, Document, Parent


def make_document(
    doc_id: str = "1.37/concepts/example.md",
    text: str = "# Overview\nKubernetes components coordinate workloads across cluster nodes safely.",
    content_type: str = "concept",
) -> Document:
    """Create a small document fixture for corpus tests."""
    return Document(
        doc_id=doc_id,
        version=doc_id.split("/", maxsplit=1)[0],
        title="Example",
        content_type=content_type,
        path=doc_id.split("/", maxsplit=1)[1],
        url="https://kubernetes.io/docs/concepts/example/",
        text=text,
    )


def valid_corpus() -> tuple[list[Chunk], list[Parent]]:
    """Build one valid chunk-parent pair for validation tests."""
    chunks, parents, empty_docs = build_corpus([make_document()])
    assert not empty_docs
    return chunks, parents


def test_build_corpus_returns_chunks_parents_and_empty_document_ids() -> None:
    """Build in input order and identify documents without chunks."""
    normal = make_document()
    empty = make_document(
        "1.36/tasks/empty.md",
        "# Empty\n",
        "task",
    )

    chunks, parents, empty_docs = build_corpus([normal, empty])

    assert chunks
    assert parents
    assert {chunk.doc_id for chunk in chunks} == {normal.doc_id}
    assert {parent.doc_id for parent in parents} == {normal.doc_id}
    assert empty_docs == [empty.doc_id]


def test_validate_corpus_accepts_valid_build() -> None:
    chunks, parents = valid_corpus()

    assert validate_corpus(chunks, parents) == []


def test_validate_corpus_reports_each_failure_type() -> None:
    chunks, parents = valid_corpus()
    chunk = chunks[0]
    parent = parents[0]
    bad_chunks = [
        chunk,
        replace(chunk, parent_id="missing-parent"),
        replace(chunk, parent_id="missing-parent", chunk_id="missing-parent-chunk"),
        replace(chunk, text=""),
        replace(chunk, embed_text=""),
        replace(chunk, heading_path=[]),
        replace(chunk, text="x" * 4001, chunk_id="oversized-chunk"),
        replace(chunk, url=chunk.url + "#", chunk_id="trailing-url"),
        replace(chunk, content_type="invalid", chunk_id="invalid-content-type"),
        replace(chunk, version="9.99", chunk_id="unknown-version"),
    ]
    bad_parents = [
        parent,
        replace(parent, doc_id="1.36/concepts/other.md"),
        replace(parent, parent_id="orphan-parent"),
        replace(parent, text=""),
        replace(parent, text="x" * 5000, parent_id="oversized-parent"),
        replace(parent, url=parent.url + "#", parent_id="trailing-parent-url"),
        replace(parent, version="9.99", parent_id="unknown-parent-version"),
    ]

    errors = "\n".join(validate_corpus(bad_chunks, bad_parents))

    for error_type in (
        "duplicate chunk_id",
        "duplicate parent_id",
        "invalid chunk parent",
        "parent without child",
        "chunk with empty text",
        "chunk with empty embed_text",
        "chunk with empty heading_path",
        "parent with empty text",
        "chunk above HARD_MAX_CHARS",
        "parent above PARENT_MAX_CHARS",
        "URL ending with #",
        "unsupported content_type",
        "unknown chunk version",
        "unknown parent version",
    ):
        assert error_type in errors


def test_validate_corpus_detects_parent_from_another_document() -> None:
    chunks, parents = valid_corpus()
    other_parent = replace(parents[0], doc_id="1.37/concepts/another.md")

    errors = validate_corpus(chunks, [other_parent])

    assert any("invalid chunk parent" in error for error in errors)


def test_write_corpus_persists_records_and_manifest(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "git_commit_of", lambda _path: "commit-hash")
    documents = [make_document()]
    chunks, parents, empty_docs = build_corpus(documents)

    manifest = write_corpus(chunks, parents, documents, empty_docs, tmp_path)
    children_path = tmp_path / CHILDREN_FILE.name
    parents_path = tmp_path / PARENTS_FILE.name
    manifest_path = tmp_path / MANIFEST_FILE.name
    file_info = manifest["files"]

    assert children_path.is_file()
    assert parents_path.is_file()
    assert manifest_path.is_file()
    assert load_chunks(children_path) == chunks
    assert load_parents(parents_path) == parents
    assert manifest["counts"]["chunks"] == len(chunks)
    assert manifest["counts"]["parents"] == len(parents)
    assert manifest["documents"] == len(documents)
    assert manifest["documents_without_chunks"] == empty_docs
    assert file_info[CHILDREN_FILE.name]["records"] == len(chunks)
    assert file_info[PARENTS_FILE.name]["records"] == len(parents)
    for path in (children_path, parents_path):
        info = file_info[path.name]
        assert info["bytes"] == path.stat().st_size
        assert info["sha256"] == file_sha256(path)

    loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded_manifest == manifest
    assert set(manifest) == {
        "created_at",
        "chunking_version",
        "versions",
        "sections",
        "source_commits",
        "documents",
        "documents_without_chunks",
        "counts",
        "parameters",
        "models",
        "files",
    }
    assert set(manifest["parameters"]) == {
        "CHILD_TARGET_CHARS",
        "CHILD_MAX_CHARS",
        "MIN_CHILD_CHARS",
        "CODE_BLOCK_MAX_CHARS",
        "HARD_MAX_CHARS",
        "PARENT_MAX_CHARS",
        "OVERLAP_CHARS",
        "MIN_CONTENT_WORDS",
    }
    assert manifest["models"]["embedding"]


def test_write_corpus_is_repeatable_except_for_created_at(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "git_commit_of", lambda _path: None)
    documents = [make_document()]
    chunks, parents, empty_docs = build_corpus(documents)

    first_manifest = write_corpus(chunks, parents, documents, empty_docs, tmp_path)
    first_children = (tmp_path / CHILDREN_FILE.name).read_bytes()
    first_parents = (tmp_path / PARENTS_FILE.name).read_bytes()
    time.sleep(0.002)
    second_manifest = write_corpus(chunks, parents, documents, empty_docs, tmp_path)

    assert first_children == (tmp_path / CHILDREN_FILE.name).read_bytes()
    assert first_parents == (tmp_path / PARENTS_FILE.name).read_bytes()
    assert first_manifest["created_at"] != second_manifest["created_at"]
    first_manifest.pop("created_at")
    second_manifest.pop("created_at")
    assert first_manifest == second_manifest

