"""Print statistics about heading-based documentation sections."""
import json
import random
import re
from dataclasses import asdict
from statistics import median

from app.config import (
    CHILD_MAX_CHARS,
    CODE_BLOCK_MAX_CHARS,
    HARD_MAX_CHARS,
    MIN_CHILD_CHARS,
    PARENT_MAX_CHARS,
)
from app.ingestion.chunker import (
    Block,
    ChunkDraft,
    Section,
    absorb_label_chunks,
    chunk_document,
    detect_matching_closing_fence,
    detect_opening_fence,
    draft_chunks,
    is_artifact,
    is_label_only,
    group_by_top_level,
    pack_units,
    render_sections,
    section_url,
    split_into_blocks,
    split_oversized,
    split_into_sections,
    split_group,
)
from app.ingestion.loader import load_documents
from app.schemas import Chunk, Document, Parent

LIST_MARKER_RE = re.compile(r"^(?: {0,3}(?:[-*+]|\d+[.)])|[ \t]+(?:[-*+]|\d+[.)])) ")
ANY_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)]) ")
HTML_ROW_RE = re.compile(r"<tr\b", re.IGNORECASE)
HTML_TABLE_RE = re.compile(r"^\s*<table\b", re.IGNORECASE)
MARKDOWN_TABLE_ROW_RE = re.compile(r"^\s*\|")
MARKDOWN_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
FinalDocumentRecord = tuple[
    Document,
    list[Section],
    list[Chunk],
    list[Parent],
    list[ChunkDraft],
]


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
    draft: Chunk,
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


def stripped_nonblank_lines(text: str) -> list[str]:
    """Return nonblank lines stripped at both ends."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def contains_letter_or_digit(text: str) -> bool:
    """Return whether text contains a letter or digit."""
    return any(character.isalnum() for character in text)


def print_parent_report(records: list[FinalDocumentRecord]) -> None:
    """Report parent statistics and invariants from final pipeline records."""
    page_parent_counts: list[int] = []
    parent_child_counts: list[int] = []
    parent_lengths: list[int] = []
    parent_entries: list[tuple[Document, Parent, list[Chunk]]] = []
    oversized_sections: list[tuple[Document, Section, list[Parent]]] = []
    parents_from_split_groups: set[str] = set()
    chunks_without_parent = 0
    children_missing_lines: list[tuple[str, list[str], str]] = []
    section_missing_lines: list[tuple[str, list[str], str]] = []
    section_lines_missing_due_to_drops = 0
    no_context_children = 0
    total_children = 0
    parent_limit_failures = 0
    parents_without_children = 0

    for doc, sections, chunks, parents, dropped in records:
        page_parent_counts.append(len(parents))
        parent_by_id = {parent.parent_id: parent for parent in parents}
        children_by_parent = {parent.parent_id: [] for parent in parents}
        for chunk in chunks:
            parent = parent_by_id.get(chunk.parent_id)
            if (
                parent is None
                or parent.doc_id != chunk.doc_id
                or parent.version != chunk.version
            ):
                chunks_without_parent += 1
                continue
            children_by_parent[parent.parent_id].append(chunk)
            total_children += 1
            if len(parent.text) <= 1.1 * len(chunk.text):
                no_context_children += 1
            parent_lines = set(stripped_nonblank_lines(parent.text))
            missing_child_line = next(
                (
                    line
                    for line in stripped_nonblank_lines(chunk.text)
                    if line not in parent_lines
                ),
                None,
            )
            if missing_child_line is not None:
                section = next(
                    (
                        item
                        for item in sections
                        if item.heading_path == chunk.heading_path
                        and section_url(doc, item.anchor) == chunk.url
                    ),
                    None,
                )
                children_missing_lines.append(
                    (
                        doc.doc_id,
                        section.heading_path if section else chunk.heading_path,
                        missing_child_line,
                    )
                )

        parent_child_counts.extend(
            len(children_by_parent[parent.parent_id]) for parent in parents
        )
        parent_lengths.extend(len(parent.text) for parent in parents)
        parent_limit_failures += sum(
            len(parent.text) > PARENT_MAX_CHARS for parent in parents
        )
        parents_without_children += sum(
            not children_by_parent[parent.parent_id] for parent in parents
        )
        parent_entries.extend(
            (doc, parent, children_by_parent[parent.parent_id])
            for parent in parents
        )

        all_parent_lines = {
            line
            for parent in parents
            for line in stripped_nonblank_lines(parent.text)
        }
        dropped_lines_by_section: dict[int, set[str]] = {}
        for draft in dropped:
            dropped_lines_by_section.setdefault(draft.section_order, set()).update(
                stripped_nonblank_lines(draft.text)
            )
        for section in sections:
            for line in stripped_nonblank_lines(section.body):
                if not contains_letter_or_digit(line):
                    continue
                if line in all_parent_lines:
                    continue
                if line in dropped_lines_by_section.get(section.order, set()):
                    section_lines_missing_due_to_drops += 1
                section_missing_lines.append(
                    (doc.doc_id, section.heading_path, line)
                )

        for top_level_group in group_by_top_level(sections):
            parts = split_group(top_level_group)
            group_was_split = len(parts) > 1
            for part in parts:
                section = part[0]
                section_parents = [
                    parent
                    for parent in parents
                    if parent.heading_path == section.heading_path
                    and parent.url == section_url(doc, section.anchor)
                ]
                if group_was_split:
                    parents_from_split_groups.update(
                        parent.parent_id for parent in section_parents
                    )
                if (
                    len(part) == 1
                    and len(render_sections(part)) > PARENT_MAX_CHARS
                    and section_parents
                ):
                    oversized_sections.append((doc, section, section_parents))

    parent_count = len(parent_entries)
    print("\nParent report:")
    print(f"Total parents: {parent_count}")
    print(
        "Parents per page: "
        f"median {median(page_parent_counts) if page_parent_counts else 0:.1f}, "
        f"maximum {max(page_parent_counts, default=0)}"
    )
    print(
        "Children per parent: "
        f"median {median(parent_child_counts) if parent_child_counts else 0:.1f}, "
        f"maximum {max(parent_child_counts, default=0)}"
    )
    print(
        "Parent length (characters): "
        f"median {median(parent_lengths) if parent_lengths else 0:.1f}, "
        f"10th percentile {percentile(parent_lengths, 0.1):.1f}, "
        f"90th percentile {percentile(parent_lengths, 0.9):.1f}, "
        f"maximum {max(parent_lengths, default=0):.1f}"
    )
    print(f"Parents above {PARENT_MAX_CHARS}: {parent_limit_failures}")
    print(f"Chunks without a valid parent: {chunks_without_parent}")
    print(f"Parents without children: {parents_without_children}")
    print(
        "Children missing nonblank lines from their parent: "
        f"{len(children_missing_lines)}"
    )
    for doc_id, heading_path, line in children_missing_lines[:3]:
        print(f"  {doc_id} | {heading_path} | {line}")
    print(
        "Section body lines missing from parents: "
        f"{len(section_missing_lines)}"
    )
    for doc_id, heading_path, line in section_missing_lines[:3]:
        print(f"  {doc_id} | {heading_path} | {line}")
    print(
        "Section lines absent because artifact drafts were dropped: "
        f"{section_lines_missing_due_to_drops}"
    )
    print(
        "Parents from split groups: "
        f"{len(parents_from_split_groups)}"
    )
    print(
        "Parents from oversized single sections: "
        f"{sum(len(section_parents) for _, _, section_parents in oversized_sections)}"
    )
    for doc, section, section_parents in oversized_sections:
        print(
            f"  {doc.doc_id} | {section.heading_path} | "
            f"{len(section_parents)} parents"
        )
    context_percentage = (
        no_context_children / total_children * 100 if total_children else 0
    )
    print(
        "Children whose parent is not longer than 1.1x the child: "
        f"{context_percentage:.1f}%"
    )
    if parent_entries:
        doc, parent, children = parent_entries[0]
        print("\nParent and child summary:")
        print(f"  {doc.doc_id} | {parent.parent_id} | {parent.heading_path}")
        for chunk in children:
            print(f"  {chunk.chunk_id}: {len(chunk.text)} characters")

    page_parents: dict[str, tuple[Document, list[Parent]]] = {}
    for doc, parent, _ in parent_entries:
        if doc.doc_id not in page_parents:
            page_parents[doc.doc_id] = (doc, [])
        page_parents[doc.doc_id][1].append(parent)
    if page_parents:
        doc, page_records = max(
            page_parents.values(),
            key=lambda item: len(item[1]),
        )
        print(f"\nParent paths for {doc.doc_id}:")
        for parent in page_records:
            print(f"  {parent.parent_id} | {parent.heading_path}")

    if oversized_sections:
        doc, section, section_parents = oversized_sections[0]
        print(f"\nOversized section example: {doc.doc_id} | {section.heading_path}")
        for parent in section_parents:
            print(f"  {parent.parent_id}: {len(parent.text)} characters")


def print_final_chunk_report(
    records: list[FinalDocumentRecord],
    absorbed_labels: list[tuple[Document, ChunkDraft, list[str]]],
    dropped_labels: list[tuple[Document, ChunkDraft, list[str]]],
) -> None:
    """Report final chunk distributions, invariants, and examples."""
    all_chunks = [
        (doc, chunk)
        for doc, _, chunks, _, _ in records
        for chunk in chunks
    ]
    all_parents = [
        parent for _, _, _, parents, _ in records for parent in parents
    ]
    chunk_ids = [chunk.chunk_id for _, chunk in all_chunks]
    parent_ids = [parent.parent_id for parent in all_parents]
    parent_by_id = {parent.parent_id: parent for parent in all_parents}
    chunk_counts_by_parent = {parent.parent_id: 0 for parent in all_parents}
    duplicate_chunk_ids = len(chunk_ids) - len(set(chunk_ids))
    duplicate_parent_ids = len(parent_ids) - len(set(parent_ids))
    invalid_parent_links = 0
    child_containment_failures: list[tuple[str, list[str], str]] = []
    for doc, chunk in all_chunks:
        parent = parent_by_id.get(chunk.parent_id)
        if (
            parent is None
            or parent.doc_id != chunk.doc_id
            or parent.version != chunk.version
        ):
            invalid_parent_links += 1
            continue
        chunk_counts_by_parent[parent.parent_id] += 1
        parent_lines = set(stripped_nonblank_lines(parent.text))
        missing_line = next(
            (
                line
                for line in stripped_nonblank_lines(chunk.text)
                if line not in parent_lines
            ),
            None,
        )
        if missing_line is not None:
            child_containment_failures.append(
                (doc.doc_id, chunk.heading_path, missing_line)
            )

    empty_text_chunks = sum(not chunk.text.strip() for _, chunk in all_chunks)
    empty_paths = sum(not chunk.heading_path for _, chunk in all_chunks)
    empty_embed_text = sum(not chunk.embed_text.strip() for _, chunk in all_chunks)
    trailing_hash_urls = sum(chunk.url.endswith("#") for _, chunk in all_chunks)
    label_only_chunks = sum(
        is_label_only(chunk.text, chunk.has_code) for _, chunk in all_chunks
    )
    chunks_without_code = [
        entry for entry in all_chunks if not entry[1].has_code
    ]
    chunks_with_code = [
        entry for entry in all_chunks if entry[1].has_code
    ]
    oversized_text_chunks = [
        entry
        for entry in chunks_without_code
        if len(entry[1].text) > CHILD_MAX_CHARS
    ]
    oversized_code_chunks = [
        entry
        for entry in chunks_with_code
        if len(entry[1].text) > CODE_BLOCK_MAX_CHARS
    ]
    oversized_hard_chunks = [
        entry for entry in all_chunks if len(entry[1].text) > HARD_MAX_CHARS
    ]
    unbalanced_chunks = [
        entry for entry in all_chunks if has_unclosed_fence(entry[1].text)
    ]
    oversized_parents = [
        parent for parent in all_parents if len(parent.text) > PARENT_MAX_CHARS
    ]
    parents_without_children = [
        parent
        for parent in all_parents
        if chunk_counts_by_parent.get(parent.parent_id, 0) == 0
    ]

    section_line_failures: list[tuple[str, list[str], str]] = []
    missing_dropped_lines = 0
    version_137_dropped = [
        (doc, draft, heading_path)
        for doc, draft, heading_path in dropped_labels
        if doc.version == "1.37"
    ]
    invalid_dropped_artifacts = [
        (doc, draft, heading_path)
        for doc, draft, heading_path in version_137_dropped
        if not is_artifact(draft.text)
    ]
    for doc, sections, _, parents, dropped in records:
        parent_lines = {
            line
            for parent in parents
            for line in stripped_nonblank_lines(parent.text)
        }
        dropped_lines_by_section: dict[int, set[str]] = {}
        for draft in dropped:
            dropped_lines_by_section.setdefault(draft.section_order, set()).update(
                stripped_nonblank_lines(draft.text)
            )
        for section in sections:
            for line in stripped_nonblank_lines(section.body):
                if not contains_letter_or_digit(line):
                    continue
                if line in parent_lines:
                    continue
                if line in dropped_lines_by_section.get(section.order, set()):
                    missing_dropped_lines += 1
                section_line_failures.append(
                    (doc.doc_id, section.heading_path, line)
                )

    content_types = ("concept", "task", "tutorial", "index", "unknown")
    known_content_types = set(content_types[:-1])
    content_type_counts = {
        content_type: sum(
            (
                chunk.content_type == content_type
                if content_type != "unknown"
                else chunk.content_type not in known_content_types
            )
            for _, chunk in all_chunks
        )
        for content_type in content_types
    }
    embed_lengths = [len(chunk.embed_text) for _, chunk in all_chunks]
    anchored_chunks = sum(
        "#" in chunk.url and not chunk.url.endswith("#")
        for _, chunk in all_chunks
    )
    anchor_percentage = (
        anchored_chunks / len(all_chunks) * 100 if all_chunks else 0
    )

    print("\nFinal chunk report:")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Total parents: {len(all_parents)}")
    print(f"Label-only drafts absorbed: {len(absorbed_labels)}")
    for doc, draft, heading_path in absorbed_labels[:5]:
        print(f"  {doc.doc_id} | {heading_path} | {draft.text!r}")
    print(f"Dropped drafts that are not artifacts (version 1.37): {len(invalid_dropped_artifacts)}")
    print(f"Dropped artifact drafts (version 1.37): {len(version_137_dropped)}")
    for doc, draft, heading_path in version_137_dropped:
        print(f"{doc.doc_id} | {heading_path} | {draft.text!r}")
    print(f"Duplicate chunk_id values: {duplicate_chunk_ids}")
    print(f"Duplicate parent_id values: {duplicate_parent_ids}")
    print(f"Chunks with an invalid or mismatched parent: {invalid_parent_links}")
    print(f"Chunks with empty text: {empty_text_chunks}")
    print(f"Chunks with empty heading_path: {empty_paths}")
    print(f"Chunks with empty embed_text: {empty_embed_text}")
    print(f"Chunk URLs ending in #: {trailing_hash_urls}")
    print(f"Chunks still label-only: {label_only_chunks}")
    print(f"Chunks with code above {CODE_BLOCK_MAX_CHARS}: {len(oversized_code_chunks)}")
    print(f"Text-only chunks above {CHILD_MAX_CHARS}: {len(oversized_text_chunks)}")
    print(f"Chunks above {HARD_MAX_CHARS}: {len(oversized_hard_chunks)}")
    print(f"Unbalanced code fences in chunks: {len(unbalanced_chunks)}")
    print(f"Parents above {PARENT_MAX_CHARS}: {len(oversized_parents)}")
    print(f"Parents without children: {len(parents_without_children)}")
    print(f"Children missing nonblank lines from their parent: {len(child_containment_failures)}")
    for doc_id, heading_path, line in child_containment_failures[:3]:
        print(f"  {doc_id} | {heading_path} | {line}")
    print(f"Section body lines missing from parents: {len(section_line_failures)}")
    for doc_id, heading_path, line in section_line_failures[:3]:
        print(f"  {doc_id} | {heading_path} | {line}")
    print(f"Missing section lines belonging to dropped artifacts: {missing_dropped_lines}")
    print("Content type distribution:")
    for content_type, count in content_type_counts.items():
        print(f"  {content_type}: {count}")
    print(
        "Chunks with an anchor: "
        f"{anchor_percentage:.1f}% ({anchored_chunks}/{len(all_chunks)})"
    )
    print(f"Chunks with code: {len(chunks_with_code)}")
    print(f"Chunks without code: {len(chunks_without_code)}")
    print(
        "embed_text length (characters): "
        f"median {median(embed_lengths) if embed_lengths else 0:.1f}, "
        f"90th percentile {percentile(embed_lengths, 0.9):.1f}, "
        f"maximum {max(embed_lengths, default=0):.1f}"
    )
    print(f"Chunks with embed_text above 4500 characters: {sum(length > 4500 for length in embed_lengths)}")

    samples = random.sample(all_chunks, min(3, len(all_chunks)))
    print("\nRandom final chunks (formatted JSON):")
    for sample_index, (doc, chunk) in enumerate(samples):
        print(f"\nRandom final chunk {sample_index + 1} ({doc.doc_id}):")
        print(json.dumps(asdict(chunk), indent=2, ensure_ascii=False))
    if samples:
        print("\nFull embed_text of first random final chunk:")
        print(samples[0][1].embed_text)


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

    final_records: list[FinalDocumentRecord] = []
    absorbed_labels: list[tuple[Document, ChunkDraft, list[str]]] = []
    dropped_labels: list[tuple[Document, ChunkDraft, list[str]]] = []
    for doc, sections in document_sections:
        dropped: list[ChunkDraft] = []
        chunks, parents = chunk_document(doc, dropped_out=dropped)
        original_drafts = draft_chunks(sections)
        absorbed_kept, absorbed_dropped = absorb_label_chunks(original_drafts)
        kept_ids = {id(draft) for draft in absorbed_kept}
        dropped_ids = {id(draft) for draft in absorbed_dropped}
        section_by_order = {section.order: section for section in sections}
        for draft in original_drafts:
            if not is_label_only(draft.text, draft.has_code):
                continue
            section = section_by_order[draft.section_order]
            if id(draft) in dropped_ids:
                continue
            if id(draft) not in kept_ids:
                absorbed_labels.append((doc, draft, section.heading_path))
        for draft in dropped:
            section = section_by_order[draft.section_order]
            dropped_labels.append((doc, draft, section.heading_path))
        final_records.append((doc, sections, chunks, parents, dropped))

    suspicious_headings = [
        (doc, section)
        for doc, section in all_sections
        if section.title.endswith(".") or len(section.title.split()) > 12
    ]
    print(f"\nSuspicious headings: {len(suspicious_headings)}")
    for doc, section in suspicious_headings[:10]:
        print(f"  {doc.doc_id} | {section.title}")

    sections_by_doc_id = {
        doc.doc_id: sections for doc, sections in document_sections
    }
    for doc_id in (
        "1.37/concepts/storage/volumes.md",
        "1.37/tasks/administer-cluster/encrypt-data.md",
    ):
        print(f"\nHeading paths for {doc_id}:")
        for section in sections_by_doc_id.get(doc_id, []):
            print(f"  {section.heading_path}")

    documents_by_id = {doc.doc_id: doc for doc in documents}
    for doc_id in (
        "1.37/tasks/administer-cluster/configure-upgrade-etcd.md",
        "1.37/tasks/administer-cluster/controller-manager-leader-migration.md",
    ):
        print(f"\nFirst 400 characters of {doc_id}:")
        doc = documents_by_id.get(doc_id)
        print(doc.text[:400] if doc else "(document not found)")

    chunk_entries: list[tuple[Document, Section, Chunk]] = []
    empty_sections = 0
    split_counts = {kind: 0 for kind in ("paragraph", "list", "table", "code")}
    split_table_examples: list[tuple[Document, Section, Block]] = []
    split_code_examples: list[tuple[Document, Section, Block]] = []
    packed_examples: list[tuple[Document, Section, ChunkDraft]] = []
    coverage_failures: list[tuple[str, list[str], str]] = []
    missing_dropped_lines = 0

    for doc, sections, chunks, _, dropped in final_records:
        sections_by_key = {
            (tuple(section.heading_path), section_url(doc, section.anchor)): section
            for section in sections
        }
        chunk_texts_by_key: dict[tuple[tuple[str, ...], str], list[str]] = {}
        for chunk in chunks:
            key = (tuple(chunk.heading_path), chunk.url)
            chunk_texts_by_key.setdefault(key, []).append(chunk.text)
            chunk_entries.append((doc, sections_by_key[key], chunk))
        dropped_lines_by_section: dict[int, set[str]] = {}
        for draft in dropped:
            dropped_lines_by_section.setdefault(draft.section_order, set()).update(
                stripped_nonblank_lines(draft.text)
            )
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

            present_lines = {
                line.strip()
                for text in chunk_texts_by_key.get(
                    (tuple(section.heading_path), section_url(doc, section.anchor)),
                    [],
                )
                for line in text.splitlines()
                if line.strip()
            }
            section_missing_line = None
            for line in stripped_nonblank_lines(section.body):
                if line in present_lines:
                    continue
                if line in dropped_lines_by_section.get(section.order, set()):
                    missing_dropped_lines += 1
                elif section_missing_line is None:
                    section_missing_line = line
            if section_missing_line is not None:
                coverage_failures.append(
                    (doc.doc_id, section.heading_path, section_missing_line)
                )

    chunk_lengths = [len(chunk.text) for _, _, chunk in chunk_entries]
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

    print(f"\nTotal final chunks: {len(chunk_entries)}")
    print(f"Empty sections dropped: {empty_sections}")
    print(
        "Final chunk lengths: "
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
    print(f"Section lines missing because an artifact draft was dropped: {missing_dropped_lines}")

    tiny_percentage = (len(tiny_chunks) / len(chunk_entries) * 100) if chunk_entries else 0
    print(
        f"Tiny chunks (< {MIN_CHILD_CHARS}): {len(tiny_chunks)} "
        f"({tiny_percentage:.1f}%)"
    )
    for doc, section, chunk in tiny_chunks[:5]:
        print(f"  {section.heading_path}: {chunk.text}")

    print("Blocks split by kind:")
    for kind, count in split_counts.items():
        print(f"  {kind}: {count}")
    print(f"Chunks with code: {len(code_chunks)}")
    print(f"Chunks without code: {len(text_only_chunks)}")

    print("\nChunk outliers:")
    print(f"Text-only chunks above {CHILD_MAX_CHARS}: {len(oversized_text)}")
    for doc, section, chunk in oversized_text:
        print_chunk_outlier(doc, section, chunk, include_preview=True)
    print(f"Chunks with code above {CODE_BLOCK_MAX_CHARS}: {len(oversized_code)}")
    for doc, section, chunk in oversized_code:
        print_chunk_outlier(doc, section, chunk, include_preview=False)

    print_block_example("Piece of a split table", split_table_examples)
    print_block_example("Piece of a split code block", split_code_examples)
    print_draft_example("Chunk made of several packed blocks", packed_examples)
    print_parent_report(final_records)
    print_final_chunk_report(final_records, absorbed_labels, dropped_labels)


if __name__ == "__main__":
    main()
