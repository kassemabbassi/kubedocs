"""Print statistics about heading-based documentation sections."""
import random
from statistics import median

from app.ingestion.chunker import FENCE_CLOSE_RE, FENCE_OPEN_RE, split_into_sections
from app.ingestion.loader import load_documents


def has_unclosed_fence(text: str) -> bool:
    """Return whether the final Markdown code fence remains open."""
    fence_char = ""
    fence_length = 0
    for line in text.splitlines():
        if fence_char:
            close_match = FENCE_CLOSE_RE.match(line)
            if (
                close_match
                and close_match.group(1)[0] == fence_char
                and len(close_match.group(1)) >= fence_length
            ):
                fence_char = ""
                fence_length = 0
            continue
        opening_match = FENCE_OPEN_RE.match(line)
        if opening_match:
            fence_char = opening_match.group(1)[0]
            fence_length = len(opening_match.group(1))
    return bool(fence_char)


def main() -> None:
    """Load documents and print section statistics and examples."""
    documents = load_documents()
    document_sections = [
        (doc, split_into_sections(doc))
        for doc in documents
    ]
    all_sections = [
        (doc, section)
        for doc, sections in document_sections
        for section in sections
    ]
    sections_per_page = [len(sections) for _, sections in document_sections]
    body_lengths = [len(section.body) for _, section in all_sections]

    print(f"Documents: {len(documents)}")
    print(f"Total sections: {len(all_sections)}")
    print(
        "Sections per page: "
        f"median {median(sections_per_page) if sections_per_page else 0}, "
        f"maximum {max(sections_per_page, default=0)}"
    )
    print(
        "Section body length (characters): "
        f"median {median(body_lengths) if body_lengths else 0}, "
        f"maximum {max(body_lengths, default=0)}"
    )

    pages_without_headings = [
        doc.path
        for doc, sections in document_sections
        if not any(section.level > 0 for section in sections)
    ]
    print(
        f"\nPages with zero headings: {len(pages_without_headings)}; "
        f"examples: {pages_without_headings[:5]}"
    )

    unclosed_fence_paths = [
        doc.path for doc in documents if has_unclosed_fence(doc.text)
    ]
    print(f"Pages with an unclosed fence: {len(unclosed_fence_paths)}")
    for path in unclosed_fence_paths:
        print(f"  {path}")

    longest_sections = sorted(
        all_sections,
        key=lambda item: (-len(item[1].body), item[0].doc_id, item[1].order),
    )[:5]
    print("\nFive longest sections:")
    for doc, section in longest_sections:
        print(
            f"  {doc.doc_id} | {section.heading_path} | "
            f"{len(section.body)} characters"
        )

    print("\nThree random sections:")
    for doc, section in random.sample(all_sections, min(3, len(all_sections))):
        print(f"  heading_path: {section.heading_path}")
        print(f"  anchor: {section.anchor}")
        print(f"  URL: {doc.url}#{section.anchor}")


if __name__ == "__main__":
    main()
