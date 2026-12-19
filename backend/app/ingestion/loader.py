"""Reads every selected page of every version."""
from app.config import RAW_DOCS_DIR, SECTIONS, VERSIONS
from app.ingestion.parser import parse_file
from app.schemas import Document


def load_documents(versions=VERSIONS, sections=SECTIONS) -> list[Document]:
    documents = []
    for version in versions:
        base = RAW_DOCS_DIR / version / "content" / "en"
        docs_root, examples_root = base / "docs", base / "examples"
        for section in sections:
            for path in sorted((docs_root / section).rglob("*.md")):
                try:
                    doc = parse_file(path, docs_root, examples_root, version)
                except Exception as error:     # one bad file must not stop the run
                    print(f"[skip] {path}: {error}")
                    continue
                if doc:
                    documents.append(doc)
    return documents