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
