import json
from dataclasses import asdict, replace

import pytest

from app.ingestion.storage import (
    dumps_jsonl,
    file_sha256,
    load_chunks,
    load_parents,
    parents_by_id,
    read_jsonl,
    write_jsonl,
)
from app.schemas import Chunk, Parent


def make_chunk() -> Chunk:
    return Chunk(
        chunk_id="1.37/concepts/example.md::c0",
        parent_id="1.37/concepts/example.md::p0",
        doc_id="1.37/concepts/example.md",
        version="1.37",
        title="Example",
        content_type="concept",
        heading_path=["Example", "Details"],
        url="https://kubernetes.io/docs/concepts/example/#details",
        text="Kubernetes supports café, Ωmega, and مرحبا.",
        embed_text="Example > Details\n\nKubernetes supports café, Ωmega, and مرحبا.",
        has_code=False,
    )


def make_parent() -> Parent:
    return Parent(
        parent_id="1.37/concepts/example.md::p0",
        doc_id="1.37/concepts/example.md",
        version="1.37",
        title="Example",
        heading_path=["Example", "Details"],
        url="https://kubernetes.io/docs/concepts/example/#details",
        text="Kubernetes supports café, Ωmega, and مرحبا.",
    )


def test_jsonl_round_trips_chunks_and_parents(tmp_path) -> None:
    chunk_path = tmp_path / "children.jsonl"
    parent_path = tmp_path / "parents.jsonl"
    chunk = make_chunk()
    parent = make_parent()

    assert write_jsonl(chunk_path, [chunk])[0] == 1
    assert write_jsonl(parent_path, [parent])[0] == 1

    assert load_chunks(chunk_path) == [chunk]
    assert load_parents(parent_path) == [parent]


def test_jsonl_has_one_utf8_object_per_lf_terminated_line(tmp_path) -> None:
    path = tmp_path / "children.jsonl"
    records = [make_chunk(), replace(make_chunk(), chunk_id="chunk-2")]

    write_jsonl(path, records)
    content = path.read_bytes()

    assert content.endswith(b"\n")
    assert b"\r\n" not in content
    assert content.count(b"\n") == len(records)
    assert "café".encode("utf-8") in content
    assert "Ωmega".encode("utf-8") in content
    assert "مرحبا".encode("utf-8") in content
    assert b"\\u00e9" not in content
    assert [Chunk(**json.loads(line)) for line in content.decode("utf-8").splitlines()] == records


def test_jsonl_write_is_deterministic_and_returns_file_digest(tmp_path) -> None:
    path = tmp_path / "children.jsonl"
    records = [make_chunk()]

    first_count, first_digest = write_jsonl(path, records)
    first_content = path.read_bytes()
    second_count, second_digest = write_jsonl(path, records)

    assert first_count == second_count == 1
    assert first_content == path.read_bytes()
    assert first_digest == second_digest == file_sha256(path)


def test_failed_iterable_keeps_existing_file_and_cleans_temp(tmp_path) -> None:
    path = tmp_path / "children.jsonl"
    path.write_bytes(b"previous contents\n")

    def broken_records():
        yield make_chunk()
        raise RuntimeError("iteration failed")

    with pytest.raises(RuntimeError, match="iteration failed"):
        write_jsonl(path, broken_records())

    assert path.read_bytes() == b"previous contents\n"
    assert not path.with_name(path.name + ".tmp").exists()


@pytest.mark.parametrize(
    ("content", "line_number"),
    [
        (dumps_jsonl([make_chunk()]) + b"{invalid json}\n", "line 2"),
        (
            json.dumps({**asdict(make_chunk()), "extra": "value"}).encode("utf-8"),
            "line 1",
        ),
        (
            json.dumps(
                {
                    key: value
                    for key, value in asdict(make_chunk()).items()
                    if key != "text"
                }
            ).encode("utf-8"),
            "line 1",
        ),
    ],
)
def test_read_jsonl_reports_path_and_line_for_bad_records(
    tmp_path,
    content: bytes,
    line_number: str,
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_bytes(content)

    with pytest.raises(ValueError) as error:
        read_jsonl(path, Chunk)

    assert str(path) in str(error.value)
    assert line_number in str(error.value)


def test_missing_jsonl_message_includes_build_command(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="run: python build_chunks.py"):
        load_chunks(tmp_path / "missing.jsonl")


def test_read_jsonl_ignores_empty_lines(tmp_path) -> None:
    path = tmp_path / "children.jsonl"
    path.write_bytes(b"\n" + dumps_jsonl([make_chunk()]) + b"\n\n")

    assert read_jsonl(path, Chunk) == [make_chunk()]


def test_parents_by_id_indexes_and_rejects_duplicates() -> None:
    parent = make_parent()

    assert parents_by_id([parent]) == {parent.parent_id: parent}
    with pytest.raises(ValueError, match=parent.parent_id):
        parents_by_id([parent, parent])


def test_empty_jsonl_write_and_read(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"

    count, digest = write_jsonl(path, [])

    assert count == 0
    assert digest == file_sha256(path)
    assert path.read_bytes() == b""
    assert read_jsonl(path, Chunk) == []
