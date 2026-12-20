"""Print statistics about heading-based documentation sections."""
import random
from statistics import median

from app.config import CHILD_MAX_CHARS, CODE_BLOCK_MAX_CHARS
from app.ingestion.chunker import (
    Block,
    Section,
    detect_matching_closing_fence,
    detect_opening_fence,
    split_into_blocks,
    split_into_sections,
)
from app.ingestion.loader import load_documents
from app.schemas import Document


def has_unclosed_fence(text: str) -> bool:
    """Return whether the final Markdown code fence remains open."""
    fence_char = ""
    fence_length = 0
    for line in text.splitlines():
        if fence_char:
            if detect_matching_closing_fence(line, fence_char, fence_length):
                fence_char = ""
                fence_length = 0
            continue
        opening_fence = detect_opening_fence(line)
        if opening_fence:
            fence_char, fence_length = opening_fence
    return bool(fence_char)


def normalized_lines(text: str) -> list[str]:
    """Return nonblank lines with trailing whitespace removed."""
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def looks_attached(block: Block) -> bool:
    """Identify a block whose text contains a short colon-ending introduction."""
    lines = block.text.splitlines()
    for boundary, line in enumerate(lines):
        if not line.strip():
            prefix = "\n".join(lines[:boundary])
            last_line = next(
                (part for part in reversed(prefix.splitlines()) if part.strip()),
                "",
            )
            if len(prefix) <= 500 and last_line.rstrip().endswith(":"):
                return True
    return False


def print_block_example(
    label: str,
    candidates: list[tuple[Document, Section, Block]],
) -> None:
    """Print one random block example with its document and section."""
    print(f"\nRandom {label} example:")
    if not candidates:
        print("  (none found)")
        return
    doc, section, block = random.choice(candidates)
    print(f"  doc_id: {doc.doc_id}")
    print(f"  heading_path: {section.heading_path}")
    print(f"  text:\n{block.text}")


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

    document_blocks = [
        (doc, section, split_into_blocks(section.body))
        for doc, sections in document_sections
        for section in sections
    ]
    all_blocks = [
        (doc, section, block)
        for doc, section, blocks in document_blocks
        for block in blocks
    ]
    print(f"\nTotal blocks: {len(all_blocks)}")
    for kind in ("paragraph", "list", "table", "code"):
        kind_lengths = [
            len(block.text) for _, _, block in all_blocks if block.kind == kind
        ]
        print(
            f"{kind}: {len(kind_lengths)} blocks, "
            f"median {median(kind_lengths) if kind_lengths else 0}, "
            f"maximum {max(kind_lengths, default=0)} characters"
        )

    failed_round_trips = [
        (doc.doc_id, section.heading_path)
        for doc, section, blocks in document_blocks
        if normalized_lines(section.body)
        != normalized_lines("\n\n".join(block.text for block in blocks))
    ]
    print(f"\nLossless check failures: {len(failed_round_trips)}")
    for doc_id, heading_path in failed_round_trips[:3]:
        print(f"  {doc_id} | {heading_path}")

    oversized_code = [
        entry
        for entry in all_blocks
        if entry[2].kind == "code" and len(entry[2].text) > CODE_BLOCK_MAX_CHARS
    ]
    oversized_other = [
        entry
        for entry in all_blocks
        if entry[2].kind != "code" and len(entry[2].text) > CHILD_MAX_CHARS
    ]
    print(
        "\nOversize blocks: "
        f"code > {CODE_BLOCK_MAX_CHARS}: {len(oversized_code)}; "
        f"paragraph/list/table > {CHILD_MAX_CHARS}: {len(oversized_other)}"
    )

    largest_blocks = sorted(
        all_blocks,
        key=lambda item: (-len(item[2].text), item[0].doc_id, item[1].order),
    )[:5]
    print("\nFive largest blocks:")
    for doc, section, block in largest_blocks:
        print(
            f"  {block.kind} | {len(block.text)} characters | "
            f"{doc.doc_id} | {section.heading_path}"
        )

    for kind in ("code", "table", "list"):
        print_block_example(
            kind,
            [entry for entry in all_blocks if entry[2].kind == kind],
        )
    print_block_example(
        "attachment-merged",
        [entry for entry in all_blocks if looks_attached(entry[2])],
    )


if __name__ == "__main__":
    main()
