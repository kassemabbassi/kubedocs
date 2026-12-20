"""Build or verify the local chunk and parent JSONL files."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from app.config import (
    CHILDREN_FILE,
    MANIFEST_FILE,
    PARENTS_FILE,
    PROCESSED_DIR,
    VERSIONS,
)
from app.ingestion.build import Manifest, build_corpus, validate_corpus, write_corpus
from app.ingestion.loader import load_documents
from app.ingestion.storage import dumps_jsonl, file_sha256
from app.schemas import Chunk, Document, Parent


def _print_validation_errors(errors: list[str]) -> None:
    """Print validation errors in a consistent format."""
    print("Validation errors:")
    for error in errors:
        print(f"  {error}")


def _verify_files(
    chunks: list[Chunk],
    parents: list[Parent],
    out_dir: Path,
) -> bool:
    """Compare rebuilt JSONL hashes with the manifest and on-disk files."""
    manifest_path = out_dir / MANIFEST_FILE.name
    manifest_error: str | None = None
    manifest_files: dict[str, object] = {}
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        manifest_error = str(error)
    else:
        if isinstance(manifest_data, dict) and isinstance(
            manifest_data.get("files"),
            dict,
        ):
            manifest_files = manifest_data["files"]
        else:
            manifest_error = "manifest has no files mapping"
    if manifest_error:
        print(f"{manifest_path}: MISMATCH ({manifest_error})")

    all_match = manifest_error is None
    for filename, records in (
        (CHILDREN_FILE.name, chunks),
        (PARENTS_FILE.name, parents),
    ):
        rebuilt_hash = hashlib.sha256(dumps_jsonl(records)).hexdigest()
        manifest_entry = manifest_files.get(filename)
        expected_hash = (
            manifest_entry.get("sha256")
            if isinstance(manifest_entry, dict)
            else None
        )
        manifest_matches = expected_hash == rebuilt_hash
        print(
            f"{filename} vs manifest: "
            f"{'OK' if manifest_matches else 'MISMATCH'}"
        )
        all_match = all_match and manifest_matches

        path = out_dir / filename
        try:
            disk_hash = file_sha256(path)
        except OSError as error:
            disk_hash = None
            print(f"{filename} on disk: MISMATCH ({error})")
            all_match = False
        else:
            disk_matches = disk_hash == rebuilt_hash
            print(f"{filename} on disk: {'OK' if disk_matches else 'MISMATCH'}")
            all_match = all_match and disk_matches
    return all_match


def _print_build_summary(
    documents: list[Document],
    chunks: list[Chunk],
    parents: list[Parent],
    empty_docs: list[str],
    manifest: Manifest,
    duration: float,
) -> None:
    """Print build totals, per-version counts, and file digests."""
    counts = manifest["counts"]
    files = manifest["files"]
    print(f"Duration: {duration:.2f} seconds")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Parents: {len(parents)}")
    print("Chunks per version:")
    for version in VERSIONS:
        print(f"  {version}: {counts['chunks_per_version'][version]}")
    print("Parents per version:")
    for version in VERSIONS:
        print(f"  {version}: {counts['parents_per_version'][version]}")
    print(f"Chunks with code: {counts['chunks_with_code']}")
    print(f"Documents without chunks: {len(empty_docs)}")
    for doc_id in empty_docs[:10]:
        print(f"  {doc_id}")
    for filename, metadata in files.items():
        path = PROCESSED_DIR / filename
        print(
            f"{path} | {metadata['bytes'] / 1_000_000:.2f} MB | "
            f"{metadata['records']} records | sha256 {metadata['sha256'][:12]}"
        )


def main(argv: list[str] | None = None) -> int:
    """Build the corpus or verify persisted files against a fresh build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="rebuild in memory and compare JSONL hashes without writing",
    )
    arguments = parser.parse_args(argv)
    started_at = time.perf_counter()

    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    chunks, parents, empty_docs = build_corpus(documents)
    errors = validate_corpus(chunks, parents)
    if errors:
        _print_validation_errors(errors)
        if not arguments.verify:
            print("NOT WRITTEN")
        return 1

    if arguments.verify:
        matches = _verify_files(chunks, parents, PROCESSED_DIR)
        return 0 if matches else 1

    manifest = write_corpus(
        chunks,
        parents,
        documents,
        empty_docs,
        PROCESSED_DIR,
    )
    _print_build_summary(
        documents,
        chunks,
        parents,
        empty_docs,
        manifest,
        time.perf_counter() - started_at,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
