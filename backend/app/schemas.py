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