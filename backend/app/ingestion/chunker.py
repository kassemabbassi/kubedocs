"""Split documents into heading-based sections."""
import re
from dataclasses import dataclass

from app.config import (
    CHILD_MAX_CHARS,
    CHILD_TARGET_CHARS,
    CODE_BLOCK_MAX_CHARS,
    HARD_MAX_CHARS,
    MIN_CONTENT_WORDS,
    MIN_CHILD_CHARS,
    OVERLAP_CHARS,
    PARENT_MAX_CHARS,
)
from app.schemas import Chunk, Document, Parent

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
HTML_THEAD_CLOSE_RE = re.compile(r"</thead\s*>", re.IGNORECASE)
HTML_TBODY_OPEN_RE = re.compile(r"<tbody\b", re.IGNORECASE)
HTML_TBODY_CLOSE_RE = re.compile(r"</tbody\s*>", re.IGNORECASE)
HTML_ROW_OPEN_RE = re.compile(r"<tr\b", re.IGNORECASE)
HTML_ROW_CLOSE_RE = re.compile(r"</tr\s*>", re.IGNORECASE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?= [A-Z]|\n)")
WHITESPACE_RE = re.compile(r"\s+")
NUMBERED_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\d+\.[ \t]*")
ARTIFACT_CHARS_RE = re.compile(r"[\s*+\-#_>|`]+")


@dataclass
class Block:
    """A paragraph, list, table, or code block from a section."""

    kind: str
    text: str
    has_code: bool
    intro: str = ""


@dataclass
class ChunkDraft:
    """Draft chunk text associated with its source section."""

    section_order: int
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
                    intro=current.text,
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


def _separate_intro(block: Block) -> tuple[str, str]:
    """Return a merged block's intro and its remaining body."""
    if not block.intro:
        return "", block.text
    prefix = f"{block.intro}\n\n"
    if block.text.startswith(prefix):
        return block.intro, block.text[len(prefix):]
    return block.intro, block.text


def _join_intro(intro: str, text: str) -> str:
    """Prefix a body with its optional introduction."""
    return f"{intro}\n\n{text}" if intro else text


def _new_block(kind: str, text: str, intro: str = "") -> Block:
    """Build a block with code presence derived from its text."""
    return Block(kind=kind, text=text, has_code=has_fence(text), intro=intro)


def _pack_text_units(
    units: list[str],
    kind: str,
    budget: int,
    intro: str = "",
    prefix: str = "",
    suffix: str = "",
    joiner: str = "\n",
    tail_limit: int = CHILD_MAX_CHARS,
) -> list[Block]:
    """Pack indivisible text units into budgeted blocks with optional wrappers."""
    groups: list[list[str]] = []
    current: list[str] = []

    def render(group: list[str], first: bool) -> str:
        """Render a unit group with its intro and repeated wrappers."""
        middle = joiner.join(group)
        wrapped = f"{prefix}{middle}{suffix}"
        return _join_intro(intro if first else "", wrapped)

    for unit in units:
        first = not groups
        candidate = render(current + [unit], first)
        if current and len(candidate) > budget:
            groups.append(current)
            current = [unit]
        else:
            current.append(unit)
    if current:
        groups.append(current)

    if len(groups) > 1:
        last_text = render(groups[-1], False)
        merged_text = render(groups[-2] + groups[-1], len(groups) == 2)
        if len(last_text) < MIN_CHILD_CHARS and len(merged_text) <= tail_limit:
            groups[-2].extend(groups[-1])
            groups.pop()

    return [
        _new_block(
            kind,
            render(group, index == 0),
            intro if index == 0 and intro else "",
        )
        for index, group in enumerate(groups)
    ]


def _top_level_list_units(body: str) -> list[str]:
    """Split list text at its least-indented item lines."""
    lines = body.splitlines()
    item_starts = [
        (index, len(line) - len(line.lstrip(" \t")))
        for index, line in enumerate(lines)
        if ANY_LIST_ITEM_RE.match(line)
    ]
    if not item_starts:
        return [body]
    top_level_indent = min(indent for _, indent in item_starts)
    starts = [index for index, indent in item_starts if indent == top_level_indent]
    if starts[0] > 0:
        starts.insert(0, 0)
    return [
        "\n".join(lines[start:end])
        for start, end in zip(starts, starts[1:] + [len(lines)])
    ]


def split_list(block: Block) -> list[Block]:
    """Split an oversized list into groups of top-level items."""
    intro, body = _separate_intro(block)
    units = _top_level_list_units(body)
    budget = CODE_BLOCK_MAX_CHARS if block.has_code else CHILD_TARGET_CHARS
    tail_limit = HARD_MAX_CHARS if block.has_code else CHILD_MAX_CHARS
    return _pack_text_units(
        units,
        "list",
        budget,
        intro=intro,
        joiner="\n",
        tail_limit=tail_limit,
    )


def _markdown_table_units(lines: list[str]) -> tuple[str, list[str]]:
    """Separate a Markdown table's repeated header from its data rows."""
    header = "\n".join(lines[:2])
    return header, lines[2:]


def _html_table_parts(lines: list[str]) -> tuple[str, list[str], str] | None:
    """Separate an HTML table into repeated header, rows, and closing lines."""
    thead_close_index = next(
        (index for index, line in enumerate(lines) if HTML_THEAD_CLOSE_RE.search(line)),
        -1,
    )
    row_search_start = thead_close_index + 1 if thead_close_index >= 0 else 0
    first_row = next(
        (
            index
            for index in range(row_search_start, len(lines))
            if HTML_ROW_OPEN_RE.search(lines[index])
        ),
        -1,
    )
    if first_row < 0:
        return None

    rows: list[str] = []
    row_lines: list[str] = []
    last_row_end = -1
    for index in range(first_row, len(lines)):
        row_lines.append(lines[index])
        if HTML_ROW_CLOSE_RE.search(lines[index]):
            rows.append("\n".join(row_lines))
            row_lines = []
            last_row_end = index
            if not any(
                HTML_ROW_OPEN_RE.search(line)
                for line in lines[index + 1:]
            ):
                break
    if row_lines or not rows:
        return None

    prefix = "\n".join(lines[:first_row])
    suffix_lines = lines[last_row_end + 1:]
    has_tbody = any(HTML_TBODY_OPEN_RE.search(line) for line in lines[:last_row_end + 1])
    has_tbody_close = any(HTML_TBODY_CLOSE_RE.search(line) for line in suffix_lines)
    has_table_close = any(HTML_TABLE_CLOSE_RE.search(line) for line in suffix_lines)
    if has_tbody and not has_tbody_close:
        suffix_lines.append("</tbody>")
    if not has_table_close:
        suffix_lines.append("</table>")
    return prefix, rows, "\n".join(suffix_lines)


def split_table(block: Block) -> list[Block]:
    """Split an oversized Markdown or HTML table without cutting rows."""
    intro, body = _separate_intro(block)
    lines = body.splitlines()
    if lines and HTML_TABLE_OPEN_RE.search(lines[0]):
        html_parts = _html_table_parts(lines)
        if html_parts is None:
            pieces = hard_split(body, HARD_MAX_CHARS)
            return [
                _new_block("table", _join_intro(intro if index == 0 else "", piece),
                           intro if index == 0 else "")
                for index, piece in enumerate(pieces)
            ]
        prefix, rows, suffix = html_parts
        prefix = f"{prefix}\n" if prefix else ""
        suffix = f"\n{suffix}" if suffix else ""
        return _pack_text_units(
            rows,
            "table",
            CHILD_TARGET_CHARS,
            intro=intro,
            prefix=prefix,
            suffix=suffix,
            joiner="\n",
            tail_limit=CHILD_MAX_CHARS,
        )

    if len(lines) < 2:
        return [block]
    header, rows = _markdown_table_units(lines)
    if not rows:
        return [block]
    return _pack_text_units(
        rows,
        "table",
        CHILD_TARGET_CHARS,
        intro=intro,
        prefix=f"{header}\n",
        joiner="\n",
        tail_limit=CHILD_MAX_CHARS,
    )


def _sentence_spans(text: str, budget: int) -> list[tuple[int, int]]:
    """Split text at sentence boundaries and add configured sentence overlap."""
    if not text:
        return []
    boundaries = [match.start() for match in SENTENCE_BOUNDARY_RE.finditer(text)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        max_end = min(start + budget, len(text))
        if max_end == len(text):
            spans.append((start, len(text)))
            break
        sentence_ends = [point for point in boundaries if start < point <= max_end]
        if sentence_ends:
            end = sentence_ends[-1]
        else:
            whitespace_ends = [
                match.end()
                for match in WHITESPACE_RE.finditer(text, start, max_end)
                if match.end() > start
            ]
            end = whitespace_ends[-1] if whitespace_ends else max_end
        if end <= start:
            end = max_end
        spans.append((start, end))
        if end >= len(text):
            break
        overlap_starts = [
            point
            for point in boundaries
            if max(start + 1, end - OVERLAP_CHARS) <= point < end
        ]
        start = overlap_starts[0] if overlap_starts else end
    return spans


def split_paragraph(block: Block) -> list[Block]:
    """Split an oversized paragraph at sentence boundaries with overlap."""
    intro, body = _separate_intro(block)
    budget = max(1, CHILD_TARGET_CHARS - (len(intro) + 2 if intro else 0))
    spans = _sentence_spans(body, budget)
    if len(spans) > 1:
        last_start, last_end = spans[-1]
        last_text = body[last_start:last_end]
        if len(last_text) < MIN_CHILD_CHARS:
            previous_start, _ = spans[-2]
            merged_text = body[previous_start:last_end]
            if len(merged_text) + (len(intro) + 2 if intro else 0) <= CHILD_MAX_CHARS:
                spans[-2:] = [(previous_start, last_end)]
    return [
        _new_block(
            "paragraph",
            _join_intro(intro if index == 0 else "", body[start:end]),
            intro if index == 0 else "",
        )
        for index, (start, end) in enumerate(spans)
    ]


def _split_long_line(line: str, limit: int) -> list[str]:
    """Split an overlong line at whitespace or at the character limit."""
    if limit < 1:
        raise ValueError("limit must be at least one character")
    pieces: list[str] = []
    start = 0
    while start < len(line):
        end = min(start + limit, len(line))
        if end < len(line):
            whitespace = [
                match.end()
                for match in WHITESPACE_RE.finditer(line, start, end)
                if match.end() > start
            ]
            if whitespace:
                end = whitespace[-1]
        if end <= start:
            end = min(start + limit, len(line))
        pieces.append(line[start:end])
        start = end
    return pieces


def _fence_states(
    lines: list[str],
) -> list[tuple[str, int, str] | None]:
    """Return the active fence state before every line boundary."""
    states: list[tuple[str, int, str] | None] = []
    active: tuple[str, int, str] | None = None
    for line in lines:
        states.append(active)
        if active:
            if detect_matching_closing_fence(line, active[0], active[1]):
                active = None
            continue
        opening = detect_opening_fence(line)
        if opening:
            active = (opening[0], opening[1], line)
    states.append(active)
    return states


def _render_hard_piece(
    lines: list[str],
    start: int,
    end: int,
    states: list[tuple[str, int, str] | None],
) -> str:
    """Render a line range with balancing fences at its edges."""
    piece_lines: list[str] = []
    start_state = states[start]
    end_state = states[end]
    if start_state:
        piece_lines.append(start_state[2])
    piece_lines.extend(lines[start:end])
    if end_state:
        opening = FENCE_OPEN_RE.match(end_state[2])
        indentation = opening.group(1) if opening else ""
        piece_lines.append(indentation + end_state[0] * end_state[1])
    return "\n".join(piece_lines)


def hard_split(text: str, limit: int) -> list[str]:
    """Split text at line boundaries and balance any fences across pieces."""
    if limit < 1:
        raise ValueError("limit must be at least one character")
    original_lines = text.splitlines()
    if not original_lines:
        return [text] if text else []

    max_fence_line = max(
        (
            len(line)
            for line in original_lines
            if detect_opening_fence(line)
        ),
        default=0,
    )
    line_limit = max(1, limit - (2 * max_fence_line) - 2)
    lines: list[str] = []
    active_fence: tuple[str, int] | None = None
    for line in original_lines:
        if active_fence:
            lines.extend(
                [line]
                if detect_matching_closing_fence(
                    line,
                    active_fence[0],
                    active_fence[1],
                )
                else _split_long_line(line, line_limit)
            )
            if detect_matching_closing_fence(line, active_fence[0], active_fence[1]):
                active_fence = None
            continue
        opening = detect_opening_fence(line)
        if opening:
            lines.append(line)
            active_fence = opening
        else:
            lines.extend(_split_long_line(line, line_limit))

    states = _fence_states(lines)
    pieces: list[str] = []
    start = 0
    while start < len(lines):
        best_end = 0
        raw_length = 0
        start_state = states[start]
        prefix_length = len(start_state[2]) + 1 if start_state else 0
        for end in range(start + 1, len(lines) + 1):
            raw_length += len(lines[end - 1]) + (1 if end - start > 1 else 0)
            end_state = states[end]
            suffix_length = (
                len(end_state[0]) * end_state[1] + 1
                if end_state
                else 0
            )
            if raw_length + prefix_length + suffix_length <= limit:
                best_end = end
            if raw_length > limit + (2 * max_fence_line) + 2:
                break
        if best_end == 0:
            raise ValueError("limit is too small to preserve a code fence")
        pieces.append(_render_hard_piece(lines, start, best_end, states))
        start = best_end
    return pieces


def _code_cut(lines: list[str], budget: int) -> int:
    """Choose a code split line using the configured priority order."""
    nonblank_indents = [_leading_spaces(line) for line in lines if line.strip()]
    minimum_indent = min(nonblank_indents, default=0)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)

    candidates: list[tuple[int, int, int]] = []
    for index, line in enumerate(lines):
        if index > 0:
            candidates.append((4, index, offsets[index] - 1))
        if line == "---" and index > 0:
            candidates.append((0, index, offsets[index] - 1))
        if not line.strip():
            if index + 1 < len(lines) and lines[index + 1].strip() and (
                _leading_spaces(lines[index + 1]) == minimum_indent
            ):
                candidates.append((1, index + 1, offsets[index + 1] - 1))
            if index + 1 < len(lines):
                candidates.append((2, index + 1, offsets[index + 1] - 1))
        if line.strip() and _leading_spaces(line) == minimum_indent and index > 0:
            candidates.append((3, index, offsets[index] - 1))

    window = [
        candidate
        for candidate in candidates
        if budget * 0.6 <= candidate[2] <= budget
    ]
    eligible = window or [candidate for candidate in candidates if candidate[2] <= budget]
    if eligible:
        priority = min(candidate[0] for candidate in eligible)
        return max(
            (candidate for candidate in eligible if candidate[0] == priority),
            key=lambda candidate: candidate[2],
        )[1]
    boundaries = [index for index in range(1, len(lines)) if offsets[index] - 1 <= budget]
    if boundaries:
        return boundaries[-1]
    return 0


def split_code(block: Block) -> list[Block]:
    """Split an oversized fenced code block and preserve its fence lines."""
    intro, body = _separate_intro(block)
    lines = body.splitlines()
    opening = detect_opening_fence(lines[0]) if lines else None
    if opening is None:
        return [
            _new_block(
                "code",
                _join_intro(intro if index == 0 else "", piece),
                intro if index == 0 else "",
            )
            for index, piece in enumerate(hard_split(body, CODE_BLOCK_MAX_CHARS))
        ]

    opening_line = lines[0]
    fence_char, fence_length = opening
    closing_line = (
        lines[-1]
        if len(lines) > 1
        and detect_matching_closing_fence(lines[-1], fence_char, fence_length)
        else opening_line[:len(opening_line) - len(opening_line.lstrip(" \t"))]
        + fence_char * fence_length
    )
    inner_lines = lines[1:-1] if closing_line == lines[-1] and len(lines) > 1 else lines[1:]
    if not inner_lines:
        return [block]

    wrapper_length = len(opening_line) + len(closing_line) + 2
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(inner_lines):
        piece_intro_length = len(intro) + 2 if intro and not spans else 0
        budget = max(1, CODE_BLOCK_MAX_CHARS - wrapper_length - piece_intro_length)
        remaining_length = len("\n".join(inner_lines[start:]))
        if remaining_length <= budget:
            spans.append((start, len(inner_lines)))
            break
        cut = _code_cut(inner_lines[start:], budget)
        if cut <= 0:
            long_line = inner_lines[start]
            available = max(1, budget)
            parts = _split_long_line(long_line, available)
            if len(parts) == 1:
                spans.append((start, start + 1))
                start += 1
            else:
                inner_lines[start:start + 1] = parts
            continue
        spans.append((start, start + cut))
        start += cut

    def render(span: tuple[int, int], include_intro: bool) -> str:
        """Wrap code lines with their original opening and matching closing fence."""
        contents = "\n".join(inner_lines[span[0]:span[1]])
        fenced = f"{opening_line}\n{contents}\n{closing_line}"
        return _join_intro(intro if include_intro else "", fenced)

    if len(spans) > 1 and len(render(spans[-1], False)) < MIN_CHILD_CHARS:
        merged_span = (spans[-2][0], spans[-1][1])
        if len(render(merged_span, len(spans) == 2)) <= HARD_MAX_CHARS:
            spans[-2:] = [merged_span]
    return [
        _new_block(
            "code",
            render(span, index == 0),
            intro if index == 0 and intro else "",
        )
        for index, span in enumerate(spans)
    ]


def split_oversized(block: Block) -> list[Block]:
    """Split a block only when it exceeds its kind-specific size limit."""
    maximum = CODE_BLOCK_MAX_CHARS if block.has_code else CHILD_MAX_CHARS
    if len(block.text) <= maximum:
        return [block]
    splitters = {
        "paragraph": split_paragraph,
        "list": split_list,
        "table": split_table,
        "code": split_code,
    }
    splitter = splitters.get(block.kind, split_paragraph)
    pieces: list[Block] = []
    for piece in splitter(block):
        if len(piece.text) <= HARD_MAX_CHARS:
            pieces.append(piece)
            continue
        hard_pieces = hard_split(piece.text, HARD_MAX_CHARS)
        pieces.extend(
            _new_block(
                piece.kind,
                text,
                piece.intro if index == 0 else "",
            )
            for index, text in enumerate(hard_pieces)
        )
    return pieces


def pack_units(units: list[Block]) -> list[Block]:
    """Pack ordered block units into child-sized blocks."""
    chunks: list[Block] = []
    current: list[Block] = []
    current_has_large_unit = False
    for unit in units:
        candidate_text = "\n\n".join([part.text for part in current] + [unit.text])
        current_text = "\n\n".join(part.text for part in current)
        fits_target = len(candidate_text) <= CHILD_TARGET_CHARS
        fits_small_exception = (
            current
            and len(current_text) < MIN_CHILD_CHARS
            and len(candidate_text) <= CHILD_MAX_CHARS
        )
        fits_large_unit = (
            current
            and current_has_large_unit
            and len(candidate_text) <= CHILD_MAX_CHARS
        )
        if current and (fits_target or fits_small_exception or fits_large_unit):
            current.append(unit)
            current_has_large_unit = (
                current_has_large_unit or len(unit.text) > CHILD_TARGET_CHARS
            )
        else:
            if current:
                text = "\n\n".join(part.text for part in current)
                chunks.append(_new_block("paragraph", text))
            current = [unit]
            current_has_large_unit = len(unit.text) > CHILD_TARGET_CHARS
    if current:
        chunks.append(_new_block("paragraph", "\n\n".join(part.text for part in current)))
    return chunks


def merge_tiny(chunks: list[Block]) -> list[Block]:
    """Merge tiny chunks with a same-section neighbor when they fit."""
    pending = list(chunks)
    merged: list[Block] = []
    index = 0
    while index < len(pending):
        current = pending[index]
        if len(current.text) < MIN_CHILD_CHARS and len(pending) > 1:
            if merged:
                previous = merged[-1]
                combined = f"{previous.text}\n\n{current.text}"
                if len(combined) <= CHILD_MAX_CHARS:
                    merged[-1] = _new_block("paragraph", combined)
                    index += 1
                    continue
            if index + 1 < len(pending):
                following = pending[index + 1]
                combined = f"{current.text}\n\n{following.text}"
                if len(combined) <= CHILD_MAX_CHARS:
                    pending[index + 1] = _new_block("paragraph", combined)
                    index += 1
                    continue
        merged.append(current)
        index += 1
    return merged


def draft_chunks_for_section(section: Section) -> list[ChunkDraft]:
    """Split, size, and pack blocks from one section into draft chunks."""
    source_blocks = split_into_blocks(section.body)
    if not source_blocks:
        return []
    units = [
        piece
        for block in source_blocks
        for piece in split_oversized(block)
    ]
    chunks = merge_tiny(pack_units(units))
    return [
        ChunkDraft(section.order, block.text, has_fence(block.text))
        for block in chunks
    ]


def draft_chunks(sections: list[Section]) -> list[ChunkDraft]:
    """Create ordered chunk drafts for all sections."""
    return [
        draft
        for section in sections
        for draft in draft_chunks_for_section(section)
    ]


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


def section_url(doc: Document, anchor: str) -> str:
    """Return a page URL with its section anchor when one is present."""
    return f"{doc.url}#{anchor}" if anchor else doc.url


def render_sections(sections: list[Section]) -> str:
    """Render consecutive sections as Markdown with heading context."""
    rendered: list[str] = []
    for section in sections:
        heading = "#" * section.level + " " + section.heading if section.level else ""
        if heading and section.body:
            rendered.append(f"{heading}\n{section.body}")
        elif heading:
            rendered.append(heading)
        else:
            rendered.append(section.body)
    return "\n\n".join(rendered)


def group_by_top_level(sections: list[Section]) -> list[list[Section]]:
    """Group sections by their smallest non-introduction heading level."""
    top_level = min(
        (section.level for section in sections if section.level > 0),
        default=None,
    )
    if top_level is None:
        return [[section] for section in sections]

    groups: list[list[Section]] = []
    current: list[Section] = []
    for section in sections:
        if section.level == 0:
            if current:
                groups.append(current)
                current = []
            groups.append([section])
        elif not current or section.level == top_level:
            if current:
                groups.append(current)
            current = [section]
        else:
            current.append(section)
    if current:
        groups.append(current)
    return groups


def split_group(sections: list[Section]) -> list[list[Section]]:
    """Split and greedily repack a heading group within the parent limit."""
    if not sections:
        return []
    if len(sections) == 1 or len(render_sections(sections)) <= PARENT_MAX_CHARS:
        return [sections]

    split_level = min(section.level for section in sections[1:])
    segments: list[list[Section]] = []
    start = 0
    for index in range(1, len(sections)):
        if sections[index].level == split_level:
            segments.append(sections[start:index])
            start = index
    segments.append(sections[start:])

    split_parts = [
        part
        for segment in segments
        for part in split_group(segment)
    ]
    packed: list[list[Section]] = []
    for part in split_parts:
        if (
            packed
            and len(render_sections([*packed[-1], *part])) <= PARENT_MAX_CHARS
        ):
            packed[-1].extend(part)
        else:
            packed.append(list(part))
    return packed


def group_children_into_parents(
    chunk_texts: list[str],
    heading_line: str,
) -> list[list[int]]:
    """Group consecutive child indexes within the rendered parent limit."""
    groups: list[list[int]] = []
    current: list[int] = []
    for index, chunk_text in enumerate(chunk_texts):
        candidate = [*current, index]
        rendered = "\n\n".join(chunk_texts[child_index] for child_index in candidate)
        if not groups and heading_line:
            rendered = f"{heading_line}\n\n{rendered}"
        if current and len(rendered) > PARENT_MAX_CHARS:
            groups.append(current)
            current = [index]
        else:
            current = candidate
    if current:
        groups.append(current)
    return groups


def _include_child_only_lines(
    parent_text: str,
    drafts: list[ChunkDraft],
    draft_indexes: list[int],
) -> str:
    """Retain child-only lines introduced by splitting in the parent text."""
    present_lines = {line.strip() for line in parent_text.splitlines() if line.strip()}
    missing_lines: list[str] = []
    for draft_index in draft_indexes:
        for line in drafts[draft_index].text.splitlines():
            stripped_line = line.strip()
            if stripped_line and stripped_line not in present_lines:
                present_lines.add(stripped_line)
                missing_lines.append(line)
    if not missing_lines:
        return parent_text
    addition = "\n".join(missing_lines)
    return f"{parent_text}\n{addition}" if parent_text else addition


def build_parents(
    doc: Document,
    sections: list[Section],
    drafts: list[ChunkDraft],
) -> tuple[list[Parent], list[int]]:
    """Build ordered parent records and map every draft to its parent index."""
    drafts_by_section: dict[int, list[int]] = {}
    for draft_index, draft in enumerate(drafts):
        drafts_by_section.setdefault(draft.section_order, []).append(draft_index)

    parents: list[Parent] = []
    draft_parent_indexes = [-1] * len(drafts)
    for top_level_group in group_by_top_level(sections):
        for part in split_group(top_level_group):
            part_draft_indexes = [
                draft_index
                for section in part
                for draft_index in drafts_by_section.get(section.order, [])
            ]
            if not part_draft_indexes:
                continue

            section = part[0]
            rendered_part = render_sections(part)
            parent_text = _include_child_only_lines(
                rendered_part,
                drafts,
                part_draft_indexes,
            )
            if len(part) > 1 or len(parent_text) <= PARENT_MAX_CHARS:
                parent = Parent(
                    parent_id=f"{doc.doc_id}::p{len(parents)}",
                    doc_id=doc.doc_id,
                    version=doc.version,
                    title=doc.title,
                    heading_path=list(section.heading_path),
                    url=section_url(doc, section.anchor),
                    text=parent_text,
                )
                parent_index = len(parents)
                parents.append(parent)
                for draft_index in part_draft_indexes:
                    draft_parent_indexes[draft_index] = parent_index
                continue

            heading_line = (
                "#" * section.level + " " + section.heading
                if section.level
                else ""
            )
            section_drafts = [
                drafts[draft_index].text for draft_index in part_draft_indexes
            ]
            for child_indexes in group_children_into_parents(
                section_drafts,
                heading_line,
            ):
                parent_text = "\n\n".join(
                    section_drafts[child_index] for child_index in child_indexes
                )
                if child_indexes and child_indexes[0] == 0 and heading_line:
                    parent_text = f"{heading_line}\n\n{parent_text}"
                parent = Parent(
                    parent_id=f"{doc.doc_id}::p{len(parents)}",
                    doc_id=doc.doc_id,
                    version=doc.version,
                    title=doc.title,
                    heading_path=list(section.heading_path),
                    url=section_url(doc, section.anchor),
                    text=parent_text,
                )
                parent_index = len(parents)
                parents.append(parent)
                for child_index in child_indexes:
                    draft_parent_indexes[part_draft_indexes[child_index]] = parent_index

    if any(parent_index < 0 for parent_index in draft_parent_indexes):
        raise ValueError("Every draft must belong to a section that has a parent")
    return parents, draft_parent_indexes


def is_label_only(text: str, has_code: bool) -> bool:
    """Return whether text is a short label without code content."""
    if has_code:
        return False
    visible_text = LINK_RE.sub(r"\1", text)
    content_tokens = [
        token
        for token in visible_text.split()
        if any(character.isalnum() for character in token)
    ]
    return len(content_tokens) < MIN_CONTENT_WORDS


def is_artifact(text: str) -> bool:
    """Return whether text contains only Markdown markers and punctuation."""
    without_numbered_markers = NUMBERED_LIST_MARKER_RE.sub("", text)
    remaining = ARTIFACT_CHARS_RE.sub("", without_numbered_markers)
    return not any(character.isalnum() for character in remaining)


def absorb_label_chunks(
    drafts: list[ChunkDraft],
) -> tuple[list[ChunkDraft], list[ChunkDraft]]:
    """Drop artifacts, then merge short labels into same-section neighbors."""
    dropped: list[ChunkDraft] = []
    pending: list[tuple[ChunkDraft, list[ChunkDraft]]] = []
    for draft in drafts:
        if is_artifact(draft.text):
            dropped.append(draft)
        else:
            pending.append((draft, [draft]))
    kept: list[tuple[ChunkDraft, list[ChunkDraft]]] = []
    index = 0

    while index < len(pending):
        draft, origins = pending[index]
        if not is_label_only(draft.text, draft.has_code):
            kept.append((draft, origins))
            index += 1
            continue

        next_index = index + 1
        if (
            next_index < len(pending)
            and pending[next_index][0].section_order == draft.section_order
        ):
            next_draft, next_origins = pending[next_index]
            merged_text = f"{draft.text}\n\n{next_draft.text}"
            if len(merged_text) <= HARD_MAX_CHARS:
                pending[next_index] = (
                    ChunkDraft(
                        draft.section_order,
                        merged_text,
                        has_fence(merged_text),
                    ),
                    [*origins, *next_origins],
                )
                del pending[index]
                continue

        previous_index = next(
            (
                previous_index
                for previous_index in range(len(kept) - 1, -1, -1)
                if kept[previous_index][0].section_order == draft.section_order
            ),
            None,
        )
        if previous_index is not None:
            previous_draft, previous_origins = kept[previous_index]
            merged_text = f"{previous_draft.text}\n\n{draft.text}"
            if len(merged_text) <= HARD_MAX_CHARS:
                merged_draft = ChunkDraft(
                    draft.section_order,
                    merged_text,
                    has_fence(merged_text),
                )
                merged_origins = [*previous_origins, *origins]
                del pending[index]
                if is_label_only(merged_draft.text, merged_draft.has_code):
                    del kept[previous_index]
                    pending.insert(index, (merged_draft, merged_origins))
                else:
                    kept[previous_index] = (merged_draft, merged_origins)
                continue

        kept.append((draft, origins))
        index += 1

    return [draft for draft, _ in kept], dropped


def make_embed_text(heading_path: list[str], text: str) -> str:
    """Prefix chunk text with its page title and heading path."""
    return " > ".join(heading_path) + "\n\n" + text


def make_chunks(
    doc: Document,
    sections: list[Section],
    drafts: list[ChunkDraft],
    parents: list[Parent],
    parent_index: list[int],
) -> list[Chunk]:
    """Build final chunks with deterministic IDs and parent links."""
    if len(parent_index) != len(drafts):
        raise ValueError("Each draft must have exactly one parent index")
    sections_by_order = {section.order: section for section in sections}
    chunks: list[Chunk] = []
    for chunk_index, draft in enumerate(drafts):
        section = sections_by_order[draft.section_order]
        parent = parents[parent_index[chunk_index]]
        heading_path = list(section.heading_path)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::c{chunk_index}",
                parent_id=parent.parent_id,
                doc_id=doc.doc_id,
                version=doc.version,
                title=doc.title,
                content_type=doc.content_type or "unknown",
                heading_path=heading_path,
                url=section_url(doc, section.anchor),
                text=draft.text,
                embed_text=make_embed_text(heading_path, draft.text),
                has_code=draft.has_code,
            )
        )
    return chunks


def chunk_document(
    doc: Document,
    dropped_out: list[ChunkDraft] | None = None,
) -> tuple[list[Chunk], list[Parent]]:
    """Run sectioning, drafting, label absorption, and final record creation."""
    sections = split_into_sections(doc)
    drafts = draft_chunks(sections)
    drafts, dropped = absorb_label_chunks(drafts)
    if dropped_out is not None:
        dropped_out.extend(dropped)
    parents, parent_indexes = build_parents(doc, sections, drafts)
    chunks = make_chunks(doc, sections, drafts, parents, parent_indexes)
    return chunks, parents
