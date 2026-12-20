"""Split documents into heading-based sections."""
import re
from dataclasses import dataclass

from app.schemas import Document

FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
FENCE_CLOSE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*$")
HEADING_RE = re.compile(r"^ {0,3}(#{1,6}) (.+)$")
EXPLICIT_ID_RE = re.compile(r"\s*\{#([^{}]+)\}\s*$")
CLOSING_HASHES_RE = re.compile(r"\s+#+\s*$")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
MARKDOWN_MARKERS_RE = re.compile(r"[`*]")
LIST_ITEM_RE = re.compile(r"^ {0,3}(?:[-*+]|\d+[.)]) ")
ANY_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)]) ")
TABLE_ROW_RE = re.compile(r"^[ \t]*\|")
TABLE_SEPARATOR_RE = re.compile(r"^[ \t]*\|?(.*)\|?[ \t]*$")
TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-+:?$")
HTML_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
HTML_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)


@dataclass
class Block:
    """A paragraph, list, table, or code block from a section."""

    kind: str
    text: str
    has_code: bool


def detect_opening_fence(line: str) -> tuple[str, int] | None:
    """Return the fence character and length when a line opens a fence."""
    match = FENCE_OPEN_RE.match(line)
    if not match:
        return None
    return match.group(1)[0], len(match.group(1))


def detect_matching_closing_fence(line: str, fence_char: str, fence_length: int) -> bool:
    """Return whether a line closes the active fence."""
    match = FENCE_CLOSE_RE.match(line)
    return bool(
        match
        and match.group(1)[0] == fence_char
        and len(match.group(1)) >= fence_length
    )


def has_fence(text: str) -> bool:
    """Return whether text contains a line that opens a fenced code block."""
    return any(detect_opening_fence(line) for line in text.splitlines())


def _strip_block_edges(lines: list[str]) -> str:
    """Remove only blank lines at the edges of a block."""
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _leading_spaces(line: str) -> int:
    """Count the leading space characters on a line."""
    return len(line) - len(line.lstrip(" "))


def _is_table_start(lines: list[str], index: int) -> bool:
    """Return whether the current line starts a Markdown or HTML table."""
    line = lines[index]
    if HTML_TABLE_OPEN_RE.search(line):
        return True
    if not TABLE_ROW_RE.match(line) or index + 1 >= len(lines):
        return False
    separator_match = TABLE_SEPARATOR_RE.match(lines[index + 1])
    if not separator_match:
        return False
    cells = [cell.strip() for cell in separator_match.group(1).split("|")]
    if cells and not cells[0]:
        cells.pop(0)
    if cells and not cells[-1]:
        cells.pop()
    return bool(cells) and all(TABLE_SEPARATOR_CELL_RE.fullmatch(cell) for cell in cells)


def _make_block(kind: str, lines: list[str]) -> Block:
    """Create a block while preserving its nonblank source lines."""
    text = _strip_block_edges(lines)
    return Block(kind=kind, text=text, has_code=has_fence(text))


def _consume_fence(lines: list[str], index: int) -> tuple[list[str], int]:
    """Consume a fenced code block, including its opener and optional closer."""
    opener = detect_opening_fence(lines[index])
    if opener is None:
        return [lines[index]], index + 1
    fence_char, fence_length = opener
    block_lines = [lines[index]]
    index += 1
    while index < len(lines):
        block_lines.append(lines[index])
        if detect_matching_closing_fence(lines[index], fence_char, fence_length):
            return block_lines, index + 1
        index += 1
    return block_lines, index


def _consume_table(lines: list[str], index: int) -> tuple[list[str], int]:
    """Consume an HTML or Markdown table starting at the current line."""
    block_lines = [lines[index]]
    if HTML_TABLE_OPEN_RE.search(lines[index]):
        index += 1
        while index < len(lines):
            block_lines.append(lines[index])
            index += 1
            if HTML_TABLE_CLOSE_RE.search(lines[index - 1]):
                break
        return block_lines, index

    index += 1
    while index < len(lines) and TABLE_ROW_RE.match(lines[index]):
        block_lines.append(lines[index])
        index += 1
    return block_lines, index


def _consume_list(lines: list[str], index: int) -> tuple[list[str], int]:
    """Consume list items and their supported continuation lines."""
    block_lines: list[str] = []
    fence_char = ""
    fence_length = 0
    previous_was_item = False

    while index < len(lines):
        line = lines[index]
        if fence_char:
            block_lines.append(line)
            if detect_matching_closing_fence(line, fence_char, fence_length):
                fence_char = ""
                fence_length = 0
            index += 1
            continue

        if not line.strip():
            next_index = index
            while next_index < len(lines) and not lines[next_index].strip():
                next_index += 1
            if next_index >= len(lines):
                return block_lines, next_index
            next_line = lines[next_index]
            if ANY_LIST_ITEM_RE.match(next_line) or _leading_spaces(next_line) >= 2:
                block_lines.extend(lines[index:next_index])
                index = next_index
                previous_was_item = False
                continue
            return block_lines, index

        opener = detect_opening_fence(line)
        if opener:
            if _leading_spaces(line) < 2:
                return block_lines, index
            fence_char, fence_length = opener
            block_lines.append(line)
            index += 1
            continue

        if _is_table_start(lines, index):
            return block_lines, index
        if ANY_LIST_ITEM_RE.match(line):
            block_lines.append(line)
            previous_was_item = True
            index += 1
            continue
        if _leading_spaces(line) >= 2:
            block_lines.append(line)
            previous_was_item = False
            index += 1
            continue
        if previous_was_item and _leading_spaces(line) == 0:
            block_lines.append(line)
            previous_was_item = False
            index += 1
            continue
        return block_lines, index

    return block_lines, index


def _is_attachment_prefix(block: Block) -> bool:
    """Return whether a short paragraph or list ends in an introducing colon."""
    if block.kind not in {"paragraph", "list"} or len(block.text) > 500:
        return False
    last_line = next(
        (line for line in reversed(block.text.splitlines()) if line.strip()),
        "",
    )
    return last_line.rstrip().endswith(":")


def _apply_attachments(blocks: list[Block]) -> list[Block]:
    """Merge short introducing blocks with their following block."""
    attached: list[Block] = []
    index = 0
    while index < len(blocks):
        current = blocks[index]
        if _is_attachment_prefix(current) and index + 1 < len(blocks):
            following = blocks[index + 1]
            attached.append(
                Block(
                    kind=following.kind,
                    text=f"{current.text}\n\n{following.text}",
                    has_code=current.has_code or following.has_code,
                )
            )
            index += 2
        else:
            attached.append(current)
            index += 1
    return attached


@dataclass
class Section:
    """A heading and its own body within a document."""

    order: int
    level: int
    heading: str
    title: str
    heading_path: list[str]
    anchor: str
    body: str


def clean_heading(raw: str) -> tuple[str, str | None]:
    """Clean Markdown from a heading and return its optional explicit ID."""
    heading = raw.strip()
    explicit_match = EXPLICIT_ID_RE.search(heading)
    explicit_id = explicit_match.group(1) if explicit_match else None
    if explicit_match:
        heading = heading[:explicit_match.start()].rstrip()
    heading = CLOSING_HASHES_RE.sub("", heading).rstrip()
    heading = LINK_RE.sub(r"\1", heading)
    heading = MARKDOWN_MARKERS_RE.sub("", heading)
    return heading.strip(), explicit_id


def slugify(title: str) -> str:
    """Create a Hugo-style heading anchor from a cleaned title."""
    lowered = title.lower()
    kept = "".join(char for char in lowered if char.isalnum() or char in " _-")
    return kept.replace(" ", "-")


def _trim_blank_lines(lines: list[str]) -> str:
    """Join lines after removing blank lines from both ends."""
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def split_into_blocks(body: str) -> list[Block]:
    """Split section text into paragraphs, lists, tables, and code blocks."""
    if not body.strip():
        return []

    lines = body.splitlines()
    blocks: list[Block] = []
    index = 0

    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue

        if detect_opening_fence(lines[index]):
            block_lines, index = _consume_fence(lines, index)
            blocks.append(_make_block("code", block_lines))
            continue

        if _is_table_start(lines, index):
            block_lines, index = _consume_table(lines, index)
            blocks.append(_make_block("table", block_lines))
            continue

        if LIST_ITEM_RE.match(lines[index]):
            block_lines, index = _consume_list(lines, index)
            blocks.append(_make_block("list", block_lines))
            continue

        paragraph_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            if (
                detect_opening_fence(lines[index])
                or _is_table_start(lines, index)
                or LIST_ITEM_RE.match(lines[index])
            ):
                break
            paragraph_lines.append(lines[index])
            index += 1
        if paragraph_lines:
            blocks.append(_make_block("paragraph", paragraph_lines))

    return _apply_attachments(blocks)


def split_into_sections(doc: Document) -> list[Section]:
    """Split a document into introduction and Markdown heading sections."""
    sections: list[Section] = []
    body_lines: list[str] = []
    current_heading: str | None = None
    current_level = 0
    current_title = doc.title
    current_path = [doc.title]
    current_anchor = ""
    heading_stack: list[tuple[int, str]] = []
    anchor_counts: dict[str, int] = {}
    used_anchors: set[str] = set()
    fence_char = ""
    fence_length = 0

    def finish_section() -> None:
        """Append the active introduction or heading section."""
        nonlocal body_lines
        body = _trim_blank_lines(body_lines)
        if current_heading is not None or body:
            sections.append(
                Section(
                    order=len(sections),
                    level=current_level,
                    heading=current_heading or "",
                    title=current_title,
                    heading_path=list(current_path),
                    anchor=current_anchor,
                    body=body,
                )
            )
        body_lines = []

    for line in doc.text.splitlines():
        if fence_char:
            body_lines.append(line)
            if detect_matching_closing_fence(line, fence_char, fence_length):
                fence_char = ""
                fence_length = 0
            continue

        opening_fence = detect_opening_fence(line)
        if opening_fence:
            fence_char, fence_length = opening_fence
            body_lines.append(line)
            continue

        heading_match = HEADING_RE.match(line)
        if not heading_match or not heading_match.group(2).strip():
            body_lines.append(line)
            continue

        finish_section()
        current_level = len(heading_match.group(1))
        current_heading = heading_match.group(2)
        current_title, explicit_id = clean_heading(current_heading)
        while heading_stack and heading_stack[-1][0] >= current_level:
            heading_stack.pop()
        heading_stack.append((current_level, current_title))
        current_path = [doc.title, *(title for _, title in heading_stack)]

        base_anchor = explicit_id if explicit_id is not None else slugify(current_title)
        occurrence = anchor_counts.get(base_anchor, 0)
        current_anchor = base_anchor if occurrence == 0 else f"{base_anchor}-{occurrence}"
        while current_anchor in used_anchors:
            occurrence += 1
            current_anchor = f"{base_anchor}-{occurrence}"
        anchor_counts[base_anchor] = occurrence + 1
        used_anchors.add(current_anchor)

    finish_section()
    return sections
