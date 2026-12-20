"""Print statistics about heading-based documentation sections."""
import random
import re
from statistics import median

from app.config import (
    CHILD_MAX_CHARS,
    CODE_BLOCK_MAX_CHARS,
    HARD_MAX_CHARS,
    MIN_CHILD_CHARS,
)
from app.ingestion.chunker import (
    Block,
    ChunkDraft,
    Section,
    detect_matching_closing_fence,
    detect_opening_fence,
    draft_chunks_for_section,
    pack_units,
    split_into_blocks,
    split_oversized,
    split_into_sections,
)
from app.ingestion.loader import load_documents
from app.schemas import Document

LIST_MARKER_RE = re.compile(r"^(?: {0,3}(?:[-*+]|\d+[.)])|[ \t]+(?:[-*+]|\d+[.)])) ")
ANY_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)]) ")
HTML_ROW_RE = re.compile(r"<tr\b", re.IGNORECASE)
HTML_TABLE_RE = re.compile(r"^\s*<table\b", re.IGNORECASE)
MARKDOWN_TABLE_ROW_RE = re.compile(r"^\s*\|")
MARKDOWN_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")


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


def percentile(values: list[int], fraction: float) -> float:
    """Return a linearly interpolated percentile of integer values."""
    if not values:
        return 0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def print_draft_example(
    label: str,
    candidates: list[tuple[Document, Section, ChunkDraft]],
) -> None:
    """Print a random chunk draft and its source section."""
    print(f"\n{label}:")
    if not candidates:
        print("  (none found)")
        return
    doc, section, draft = random.choice(candidates)
    print(f"  doc_id: {doc.doc_id}")
    print(f"  heading_path: {section.heading_path}")
    print(f"  text:\n{draft.text}")


def without_intro(text: str) -> str:
    """Remove a short colon-ending introduction before classifying a chunk."""
    lines = text.splitlines()
    for boundary, line in enumerate(lines):
        if not line.strip():
            prefix = "\n".join(lines[:boundary])
            last_line = next(
                (part for part in reversed(prefix.splitlines()) if part.strip()),
                "",
            )
            if len(prefix) <= 500 and last_line.rstrip().endswith(":"):
                return "\n".join(lines[boundary + 1:]).lstrip("\n")
    return text


def guess_chunk_nature(text: str) -> str:
    """Guess whether chunk content starts with a table, list, or other text."""
    content = without_intro(text).lstrip()
    first_line = content.splitlines()[0] if content else ""
    if first_line.startswith("|") or HTML_TABLE_RE.match(first_line):
        return "table"
    if LIST_MARKER_RE.match(first_line):
        return "list"
    return "other"


def count_table_rows(text: str) -> int:
    """Count HTML or Markdown table rows in chunk text."""
    content = without_intro(text)
    if HTML_TABLE_RE.match(content.lstrip()):
        return len(HTML_ROW_RE.findall(content))
    return sum(
        1
        for line in content.splitlines()
        if MARKDOWN_TABLE_ROW_RE.match(line)
        and not MARKDOWN_SEPARATOR_RE.match(line)
    )


def count_top_level_items(text: str) -> int:
    """Count list items at the least indentation in chunk text."""
    content = without_intro(text)
    item_indents = [
        len(line) - len(line.lstrip(" \t"))
        for line in content.splitlines()
        if ANY_LIST_MARKER_RE.match(line)
    ]
    if not item_indents:
        return 0
    minimum_indent = min(item_indents)
    return sum(indent == minimum_indent for indent in item_indents)


def print_chunk_outlier(
    doc: Document,
    section: Section,
    draft: ChunkDraft,
    include_preview: bool,
) -> None:
    """Print identifying and structural details for an oversized chunk."""
    nature = guess_chunk_nature(draft.text)
    print(f"  doc_id: {doc.doc_id}")
    print(f"  heading_path: {section.heading_path}")
    print(f"  length: {len(draft.text)} characters")
    print(f"  nature: {nature}")
    if nature == "table":
        print(f"  rows: {count_table_rows(draft.text)}")
    elif nature == "list":
        print(f"  top-level items: {count_top_level_items(draft.text)}")
    print(f"  longest line: {max(map(len, draft.text.splitlines()), default=0)} characters")
    if include_preview:
        print(f"  first 200 characters: {draft.text[:200]!r}")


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
        f"median {median(sections_per_page) if sections_per_page else 0:.1f}, "
        f"maximum {max(sections_per_page, default=0)}"
    )
    print(
        "Section body length (characters): "
        f"median {median(body_lengths) if body_lengths else 0:.1f}, "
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
            f"median {median(kind_lengths) if kind_lengths else 0:.1f}, "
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

    chunk_entries: list[tuple[Document, Section, ChunkDraft]] = []
    empty_sections = 0
    split_counts = {kind: 0 for kind in ("paragraph", "list", "table", "code")}
    split_table_examples: list[tuple[Document, Section, Block]] = []
    split_code_examples: list[tuple[Document, Section, Block]] = []
    packed_examples: list[tuple[Document, Section, ChunkDraft]] = []
    coverage_failures: list[tuple[str, list[str], str]] = []

    for doc, sections in document_sections:
        for section in sections:
            source_blocks = split_into_blocks(section.body)
            if not source_blocks:
                empty_sections += 1
            units: list[Block] = []
            for block in source_blocks:
                pieces = split_oversized(block)
                if len(pieces) > 1:
                    split_counts[block.kind] = split_counts.get(block.kind, 0) + 1
                    if block.kind == "table":
                        split_table_examples.extend(
                            (doc, section, piece) for piece in pieces
                        )
                    if block.kind == "code":
                        split_code_examples.extend(
                            (doc, section, piece) for piece in pieces
                        )
                units.extend(pieces)

            packed = pack_units(units)
            for packed_chunk in packed:
                packed_units = [
                    unit for unit in units
                    if unit.text and unit.text in packed_chunk.text
                ]
                if len(packed_units) > 1:
                    packed_examples.append(
                        (
                            doc,
                            section,
                            ChunkDraft(section.order, packed_chunk.text, packed_chunk.has_code),
                        )
                    )

            drafts = draft_chunks_for_section(section)
            chunk_entries.extend((doc, section, draft) for draft in drafts)

            present_lines = {
                line.strip()
                for draft in drafts
                for line in draft.text.splitlines()
                if line.strip()
            }
            missing = next(
                (
                    line.strip()
                    for line in section.body.splitlines()
                    if line.strip() and line.strip() not in present_lines
                ),
                None,
            )
            if missing is not None:
                coverage_failures.append((doc.doc_id, section.heading_path, missing))

    chunk_lengths = [len(draft.text) for _, _, draft in chunk_entries]
    tiny_chunks = [
        entry for entry in chunk_entries if len(entry[2].text) < MIN_CHILD_CHARS
    ]
    code_chunks = [entry for entry in chunk_entries if entry[2].has_code]
    text_only_chunks = [entry for entry in chunk_entries if not entry[2].has_code]
    oversized_text = [
        entry for entry in text_only_chunks if len(entry[2].text) > CHILD_MAX_CHARS
    ]
    oversized_code = [
        entry for entry in code_chunks if len(entry[2].text) > CODE_BLOCK_MAX_CHARS
    ]
    oversized_code_hard = [
        entry for entry in code_chunks if len(entry[2].text) > HARD_MAX_CHARS
    ]
    oversized_hard = [
        entry for entry in chunk_entries if len(entry[2].text) > HARD_MAX_CHARS
    ]
    unbalanced_chunks = [
        entry for entry in chunk_entries if has_unclosed_fence(entry[2].text)
    ]

    print(f"\nTotal chunk drafts: {len(chunk_entries)}")
    print(f"Empty sections dropped: {empty_sections}")
    print(
        "Chunk lengths: "
        f"median {median(chunk_lengths) if chunk_lengths else 0:.1f}, "
        f"10th percentile {percentile(chunk_lengths, 0.1):.1f}, "
        f"90th percentile {percentile(chunk_lengths, 0.9):.1f}, "
        f"maximum {max(chunk_lengths, default=0)} characters"
    )
    print(f"Text-only chunks above {CHILD_MAX_CHARS}: {len(oversized_text)}")
    print(
        f"Chunks with code above {CODE_BLOCK_MAX_CHARS} "
        f"(informational: allowed by the tail rule, up to {HARD_MAX_CHARS}): "
        f"{len(oversized_code)}"
    )
    print(f"Chunks with code above {HARD_MAX_CHARS}: {len(oversized_code_hard)}")
    print(f"Chunks above {HARD_MAX_CHARS}: {len(oversized_hard)}")
    print(f"Chunks with unbalanced code fences: {len(unbalanced_chunks)}")
    print(f"Sections with missing nonblank lines: {len(coverage_failures)}")
    for doc_id, heading_path, line in coverage_failures[:3]:
        print(f"  {doc_id} | {heading_path} | {line}")

    tiny_percentage = (len(tiny_chunks) / len(chunk_entries) * 100) if chunk_entries else 0
    print(
        f"Tiny chunks (< {MIN_CHILD_CHARS}): {len(tiny_chunks)} "
        f"({tiny_percentage:.1f}%)"
    )
    for doc, section, draft in tiny_chunks[:5]:
        print(f"  {section.heading_path}: {draft.text}")

    print("Blocks split by kind:")
    for kind, count in split_counts.items():
        print(f"  {kind}: {count}")
    print(f"Chunks with code: {len(code_chunks)}")
    print(f"Chunks without code: {len(text_only_chunks)}")

    print("\nChunk outliers:")
    print(f"Text-only chunks above {CHILD_MAX_CHARS}: {len(oversized_text)}")
    for doc, section, draft in oversized_text:
        print_chunk_outlier(doc, section, draft, include_preview=True)
    print(f"Chunks with code above {CODE_BLOCK_MAX_CHARS}: {len(oversized_code)}")
    for doc, section, draft in oversized_code:
        print_chunk_outlier(doc, section, draft, include_preview=False)

    for example in random.sample(chunk_entries, min(3, len(chunk_entries))):
        print_draft_example("Random chunk", [example])
    print_block_example("Piece of a split table", split_table_examples)
    print_block_example("Piece of a split code block", split_code_examples)
    print_draft_example("Chunk made of several packed blocks", packed_examples)


if __name__ == "__main__":
    main()
