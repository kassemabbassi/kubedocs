from dataclasses import dataclass


@dataclass
class Document:
    doc_id: str          # "1.35/concepts/workloads/pods/_index.md"
    version: str         # "1.35"
    title: str
    content_type: str    # concept | task | tutorial ...
    path: str            # path inside the docs folder
    url: str             # link used for citations
    text: str            # cleaned Markdown


@dataclass
class Parent:
    parent_id: str
    doc_id: str
    version: str
    title: str
    heading_path: list[str]
    url: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    version: str
    title: str
    content_type: str
    heading_path: list[str]
    url: str
    text: str
    embed_text: str
    has_code: bool