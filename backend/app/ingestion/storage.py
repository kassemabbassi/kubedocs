"""Read and write JSON Lines records."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, TypeVar

from app.config import CHILDREN_FILE, PARENTS_FILE
from app.schemas import Chunk, Parent

RecordT = TypeVar("RecordT")


def dumps_jsonl(records: Iterable[object]) -> bytes:
    """Serialize dataclass records as UTF-8 JSON Lines."""
    return b"".join(
        (json.dumps(asdict(record), ensure_ascii=False) + "\n").encode("utf-8")
        for record in records
    )


def _write_bytes_atomically(path: Path, content: bytes) -> None:
    """Replace a file atomically with bytes written in its own directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        with temporary_path.open("wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise


def write_jsonl(path: Path, records: Iterable[object]) -> tuple[int, str]:
    """Atomically write JSON Lines and return its record count and digest."""
    content = dumps_jsonl(records)
    _write_bytes_atomically(path, content)
    return content.count(b"\n"), hashlib.sha256(content).hexdigest()


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 digest using bounded binary reads."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path, cls: type[RecordT]) -> list[RecordT]:
    """Read JSON Lines and report malformed records with their line numbers."""
    records: list[RecordT] = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(cls(**json.loads(line)))
                except (json.JSONDecodeError, TypeError) as error:
                    raise ValueError(
                        f"Invalid record in {path} at line {line_number}: {error}"
                    ) from error
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{path} was not found; run: python build_chunks.py"
        ) from error
    return records


def load_chunks(path: Path = CHILDREN_FILE) -> list[Chunk]:
    """Load chunks from a JSON Lines file."""
    return read_jsonl(path, Chunk)


def load_parents(path: Path = PARENTS_FILE) -> list[Parent]:
    """Load parents from a JSON Lines file."""
    return read_jsonl(path, Parent)


def parents_by_id(parents: list[Parent]) -> dict[str, Parent]:
    """Index parents by ID, rejecting duplicate identifiers."""
    result: dict[str, Parent] = {}
    for parent in parents:
        if parent.parent_id in result:
            raise ValueError(f"Duplicate parent_id: {parent.parent_id}")
        result[parent.parent_id] = parent
    return result
