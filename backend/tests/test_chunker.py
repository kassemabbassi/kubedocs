import json
from dataclasses import asdict

import pytest
import app.ingestion.chunker as chunker
from app.ingestion.chunker import (
    Block,
    ChunkDraft,
    Section,
    absorb_label_chunks,
    build_parents,
    chunk_document,
    clean_heading,
    detect_matching_closing_fence,
    detect_opening_fence,
    draft_chunks,
    draft_chunks_for_section,
    group_by_top_level,
    group_children_into_parents,
    hard_split,
    has_fence,
    is_artifact,
    is_label_only,
    make_chunks,
    make_embed_text,
    merge_tiny,
    pack_units,
    render_sections,
    section_url,
    slugify,
    split_group,
    split_into_blocks,
    split_into_sections,
    split_list,
    split_oversized,
    split_paragraph,
    split_table,
)
from app.ingestion.parser import clean_markdown
from app.schemas import Chunk, Document, Parent


def make_document(text: str, title: str = "Page title") -> Document:
    """Create a small document fixture for section tests."""
    return Document(
        doc_id="1.37/concepts/example.md",
        version="1.37",
        title=title,
        content_type="concept",
        path="concepts/example.md",
        url="https://kubernetes.io/docs/concepts/example/",
        text=text,
    )


def test_splits_headings_with_levels_titles_and_bodies() -> None:
    """Split headings at different levels into their own sections."""
    doc = make_document("# First\nOne.\n\n## Second\nTwo.\n\n### Third\nThree.")

    sections = split_into_sections(doc)

    assert [(s.level, s.title, s.body) for s in sections] == [
        (1, "First", "One."),
        (2, "Second", "Two."),
        (3, "Third", "Three."),
    ]


def test_hash_comment_inside_backtick_fence_is_not_heading() -> None:
    """Keep hash comments inside backtick fences in the section body."""
    doc = make_document("```bash\n# comment\n```\n\n# Real heading\nText.")

    sections = split_into_sections(doc)

    assert [section.level for section in sections] == [0, 1]
    assert sections[1].title == "Real heading"
    assert "# comment" in sections[0].body


def test_tilde_and_long_backtick_fences_are_respected() -> None:
    """Respect tilde fences and longer backtick fence delimiters."""
    doc = make_document(
        "~~~bash\n# tilde comment\n~~~\n\n"
        "````text\n```\n# still code\n````\n\n# Real heading\nText."
    )

    sections = split_into_sections(doc)

    assert [section.title for section in sections] == ["Page title", "Real heading"]
    assert "# tilde comment" in sections[0].body
    assert "# still code" in sections[0].body


def test_indented_fence_inside_list_is_respected() -> None:
    """Recognize indented code fences inside list items."""
    doc = make_document("- item\n  ```bash\n  # comment\n  ```\n\n# Heading\nText.")

    sections = split_into_sections(doc)

    assert [section.level for section in sections] == [0, 1]
    assert sections[1].title == "Heading"
    assert "# comment" in sections[0].body


def test_yaml_comment_inside_cleaned_tab_fence_is_not_a_section(tmp_path) -> None:
    """Keep heading-like YAML comments inside code tabs in the introduction."""
    raw = (
        '{{< tab name="Linux" codelang="yaml" >}}\n'
        "kind: Pod\n"
        "# comment, not a heading\n"
        "{{< /tab >}}\n\n"
        "# Actual heading\n"
        "Node components run on every node."
    )
    cleaned = clean_markdown(raw, tmp_path)

    sections = split_into_sections(make_document(cleaned))

    assert [section.title for section in sections] == ["Page title", "Actual heading"]
    assert "# comment, not a heading" in sections[0].body


def test_introduction_is_kept_only_when_nonblank() -> None:
    """Keep nonblank introduction text and omit an empty introduction."""
    with_intro = split_into_sections(make_document("Intro text.\n\n# Heading\nBody."))
    without_intro = split_into_sections(make_document("# Heading\nBody."))

    assert (with_intro[0].level, with_intro[0].title, with_intro[0].body) == (
        0,
        "Page title",
        "Intro text.",
    )
    assert [section.level for section in without_intro] == [1]


def test_heading_path_handles_skipped_levels_and_returning_up() -> None:
    """Build heading paths correctly when levels are skipped or reduced."""
    doc = make_document("# One\n## Two\n#### Four\n### Three\nText.")

    sections = split_into_sections(doc)

    assert [section.heading_path for section in sections] == [
        ["Page title", "One"],
        ["Page title", "One", "Two"],
        ["Page title", "One", "Two", "Four"],
        ["Page title", "One", "Two", "Three"],
    ]


def test_duplicate_headings_get_unique_anchors() -> None:
    """Assign unique suffixes to duplicate heading anchors."""
    doc = make_document("## What is\nA.\n\n## What is\nB.")

    sections = split_into_sections(doc)

    assert [section.anchor for section in sections] == ["what-is", "what-is-1"]


def test_heading_cleaning_and_slug_examples() -> None:
    """Clean heading markup and generate expected slugs and IDs."""
    assert slugify("What's next") == "whats-next"
    assert slugify("Using kubectl with Pods") == "using-kubectl-with-pods"
    assert clean_heading("Using `kubectl` with [Pods](https://example.test)") == (
        "Using kubectl with Pods",
        None,
    )
    assert clean_heading("The `pod_name` *field* ###") == ("The pod_name field", None)
    assert clean_heading("My [heading](url) {#my-id}") == ("My heading", "my-id")

    section = split_into_sections(make_document("## My [heading](url) {#my-id}\nBody."))[0]
    assert section.anchor == "my-id"


def test_empty_heading_section_is_kept() -> None:
    """Retain a heading section even when it has no body."""
    doc = make_document("# Empty\n\n## Has body\nText.")

    sections = split_into_sections(doc)

    assert [(section.title, section.body) for section in sections] == [
        ("Empty", ""),
        ("Has body", "Text."),
    ]


def test_sections_rebuild_all_nonblank_source_lines() -> None:
    """Preserve all nonblank source lines when rebuilding sections."""
    text = (
        "Introduction.\n\n"
        "# Heading one\n\n"
        "Paragraph one.\n"
        "```bash\n# code comment\n```\n\n"
        "## Heading two ###\n"
        "Last line."
    )
    sections = split_into_sections(make_document(text))
    rebuilt = []
    for section in sections:
        if section.level:
            rebuilt.append("#" * section.level + " " + section.heading)
        if section.body:
            rebuilt.append(section.body)

    nonblank_source = [line for line in text.splitlines() if line.strip()]
    nonblank_rebuilt = [
        line for part in rebuilt for line in part.splitlines() if line.strip()
    ]
    assert nonblank_rebuilt == nonblank_source


def test_unclosed_fence_keeps_rest_of_page_as_body() -> None:
    """Treat the rest of the document as code when a fence is unclosed."""
    doc = make_document("# Heading\n```bash\n# still code")

    sections = split_into_sections(doc)

    assert len(sections) == 1
    assert sections[0].title == "Heading"
    assert "# still code" in sections[0].body


def test_splits_paragraphs_at_blank_lines_only() -> None:
    """Split paragraphs at blank lines while keeping adjacent lines together."""
    blocks = split_into_blocks("First line.\nSecond line.\n\nNext paragraph.")

    assert [(block.kind, block.text) for block in blocks] == [
        ("paragraph", "First line.\nSecond line."),
        ("paragraph", "Next paragraph."),
    ]


def test_bullet_list_includes_nested_and_lazy_lines() -> None:
    """Keep nested items and a wrapped lazy line in one list block."""
    blocks = split_into_blocks("- first\n  - nested\nwrapped continuation\n\nAfter list.")

    assert blocks[0].kind == "list"
    assert blocks[0].text == "- first\n  - nested\nwrapped continuation"
    assert blocks[1].text == "After list."


def test_loose_numbered_list_stays_together() -> None:
    """Keep numbered list items together across blank lines."""
    blocks = split_into_blocks("1. first\n\n2. second")

    assert len(blocks) == 1
    assert blocks[0].kind == "list"
    assert blocks[0].text == "1. first\n\n2. second"


def test_list_keeps_indented_fence_and_its_blank_lines() -> None:
    """Keep an indented fenced code block inside its list item."""
    blocks = split_into_blocks("- item\n  ```yaml\n\n    nested: value\n  ```\n\nAfter.")

    assert [block.kind for block in blocks] == ["list", "paragraph"]
    assert blocks[0].has_code
    assert "  ```yaml\n\n    nested: value\n  ```" in blocks[0].text


def test_code_fences_of_different_styles_are_single_code_blocks() -> None:
    """Recognize hash text, blank lines, tildes, and longer backtick fences as code."""
    bodies = [
        "```bash\n# comment\n\nprint('ok')\n```",
        "~~~bash\n# comment\n~~~",
        "````text\n```\n# still code\n````",
    ]

    for body in bodies:
        blocks = split_into_blocks(body)
        assert len(blocks) == 1
        assert blocks[0].kind == "code"
        assert blocks[0].has_code


def test_fence_after_paragraph_starts_another_block_without_blank_line() -> None:
    """Start code as a new block when a fence follows a paragraph directly."""
    blocks = split_into_blocks("Run this:\n```bash\nrun\n```")

    assert [block.kind for block in blocks] == ["code"]
    assert blocks[0].text.startswith("Run this:\n\n```bash")


def test_markdown_table_and_plain_pipe_line_are_classified() -> None:
    """Classify a Markdown table but keep an unconfirmed pipe line in a paragraph."""
    table_blocks = split_into_blocks("| Name | Value |\n|---|:--:|\n| A | B |")
    plain_blocks = split_into_blocks("| this is not a table\ncontinued text")

    assert len(table_blocks) == 1
    assert table_blocks[0].kind == "table"
    assert len(plain_blocks) == 1
    assert plain_blocks[0].kind == "paragraph"


def test_html_table_keeps_blank_lines_until_closing_tag() -> None:
    """Keep an HTML table together across blank lines."""
    blocks = split_into_blocks("<table>\n<tr><td>A</td></tr>\n\n</table>\nAfter.")

    assert [block.kind for block in blocks] == ["table", "paragraph"]
    assert blocks[0].text == "<table>\n<tr><td>A</td></tr>\n\n</table>"


def test_attachment_merges_introduction_with_code_list_and_table() -> None:
    """Attach colon introductions to a following code block, list, or table."""
    examples = [
        ("Run the command:\n\n```bash\nrun\n```", "code", True),
        ("Choose one:\n\n- first\n- second", "list", False),
        ("The values are:\n\n| A | B |\n|---|---|\n| 1 | 2 |", "table", False),
    ]

    for body, kind, has_code in examples:
        blocks = split_into_blocks(body)
        assert len(blocks) == 1
        assert blocks[0].kind == kind
        assert blocks[0].has_code is has_code
        assert "\n\n" in blocks[0].text
    assert split_into_blocks(examples[0][0])[0].intro == "Run the command:"


def test_long_colon_ending_intro_is_not_attached() -> None:
    """Leave introductions longer than 500 characters as paragraphs."""
    intro = ("a" * 501) + ":"

    blocks = split_into_blocks(intro + "\n\n```bash\nrun\n```")

    assert [block.kind for block in blocks] == ["paragraph", "code"]


def test_separate_run_introductions_attach_to_separate_code_blocks() -> None:
    """Attach each short introduction to its own following code block."""
    blocks = split_into_blocks(
        "Run:\n\n```bash\nfirst\n```\n\nThen run:\n\n```bash\nsecond\n```"
    )

    assert len(blocks) == 2
    assert all(block.kind == "code" and block.has_code for block in blocks)
    assert ["Run:" in block.text for block in blocks] == [True, False]
    assert "Then run:" in blocks[1].text


def test_list_colon_intro_attaches_to_nonindented_fence() -> None:
    """Attach a colon-ending list item to the following top-level code fence."""
    blocks = split_into_blocks("- Run this:\n\n```bash\nrun\n```")

    assert len(blocks) == 1
    assert blocks[0].kind == "code"
    assert blocks[0].has_code
    assert blocks[0].text.startswith("- Run this:")


def test_code_indentation_is_preserved() -> None:
    """Preserve nested YAML indentation inside a code block exactly."""
    body = "```yaml\nroot:\n  child:\n    value: yes\n```"

    blocks = split_into_blocks(body)

    assert blocks[0].text == body


def test_unclosed_fence_consumes_rest_of_body() -> None:
    """Keep all remaining lines in a code block when its fence is unclosed."""
    blocks = split_into_blocks("Before.\n\n```yaml\n# still code\n\n  value: yes")

    assert [block.kind for block in blocks] == ["paragraph", "code"]
    assert blocks[1].text.endswith("  value: yes")
    assert blocks[1].has_code


def test_empty_and_blank_bodies_return_no_blocks() -> None:
    """Return no blocks for empty or whitespace-only input."""
    assert split_into_blocks("") == []
    assert split_into_blocks(" \n\t\n") == []


def test_block_splitting_preserves_all_nonblank_lines() -> None:
    """Preserve every nonblank source line and its trailing-whitespace-trimmed text."""
    samples = [
        "First paragraph.\ncontinued.\n\nSecond paragraph.",
        "Intro:\n\n- first\n\n- second\n\nAfter.",
        "Text before.\n<table>\n\n<tr>\n<td>x</td>\n</tr>\n</table>\nAfter.",
        "```yaml\nroot:\n  child: value\n\n  last: true\n```\n\nDone.",
    ]

    for body in samples:
        blocks = split_into_blocks(body)
        source_lines = [
            line.rstrip() for line in body.splitlines() if line.strip()
        ]
        rebuilt_lines = [
            line.rstrip()
            for block in blocks
            for line in block.text.splitlines()
            if line.strip()
        ]
        assert rebuilt_lines == source_lines


def test_has_fence_detects_only_fence_openers() -> None:
    """Detect a backtick or tilde fence opener in text."""
    assert has_fence("text\n  ```yaml\nvalue: yes")
    assert has_fence("~~~\ncode")
    assert not has_fence("plain text with ``` inline")


def make_section(body: str, order: int = 0) -> Section:
    """Create a small section fixture for draft tests."""
    return Section(
        order=order,
        level=1,
        heading="Heading",
        title="Heading",
        heading_path=["Page title", "Heading"],
        anchor="heading",
        body=body,
    )


def is_balanced_fences(text: str) -> bool:
    """Return whether each opening fence in text has a matching closer."""
    active = None
    for line in text.splitlines():
        if active:
            if detect_matching_closing_fence(line, active[0], active[1]):
                active = None
        else:
            active = detect_opening_fence(line)
    return active is None


def test_empty_section_produces_no_chunk_draft() -> None:
    """Drop sections whose bodies contain no blocks."""
    assert draft_chunks_for_section(make_section(" \n\n")) == []


def test_small_blocks_pack_in_order_with_blank_line() -> None:
    """Pack small blocks from one section in order."""
    section = make_section("First paragraph.\n\nSecond paragraph.")

    drafts = draft_chunks_for_section(section)

    assert drafts == [
        ChunkDraft(0, "First paragraph.\n\nSecond paragraph.", False)
    ]


def test_large_text_blocks_start_new_chunks_within_text_maximum() -> None:
    """Start a new chunk for target-sized text while respecting child maximum."""
    section = make_section(
        ("A" * 1000) + ".\n\n" + ("B" * 1000) + "."
    )

    drafts = draft_chunks_for_section(section)

    assert len(drafts) >= 2
    assert all(len(draft.text) <= 1800 for draft in drafts)


def test_drafts_do_not_span_sections() -> None:
    """Keep drafts from separate sections separate and preserve their order."""
    drafts = draft_chunks(
        [make_section("First section.", 2), make_section("Second section.", 3)]
    )

    assert [draft.section_order for draft in drafts] == [2, 3]


def test_large_code_unit_is_not_combined_past_child_max() -> None:
    """Keep a large code unit whole when neighbors would exceed child maximum."""
    code = "```yaml\n" + ("a" * 1900) + "\n```"
    units = [
        Block("paragraph", "before" * 50, False),
        Block("code", code, True),
        Block("paragraph", "after" * 50, False),
    ]

    chunks = pack_units(units)

    assert any(chunk.text == code for chunk in chunks)
    assert all(
        len(chunk.text) <= 1800 or chunk.text == code
        for chunk in chunks
    )


def test_oversized_code_is_split_with_balanced_fences_and_yaml_priority() -> None:
    """Split long fenced code and prefer YAML document separators."""
    first_doc = "top: " + ("a" * 2100)
    second_doc = "next: " + ("b" * 1200)
    block = Block(
        "code",
        f"```yaml\n{first_doc}\n---\n{second_doc}\n```",
        True,
    )

    pieces = split_oversized(block)

    assert len(pieces) >= 2
    assert all(piece.text.startswith("```yaml\n") for piece in pieces)
    assert all(piece.text.endswith("\n```") for piece in pieces)
    assert all(is_balanced_fences(piece.text) for piece in pieces)
    inner_lines = [
        line
        for piece in pieces
        for line in piece.text.splitlines()[1:-1]
    ]
    assert inner_lines == [first_doc, "---", second_doc]
    assert pieces[0].text.splitlines()[-2] == first_doc
    assert pieces[1].text.splitlines()[1] == "---"


def test_code_split_prefers_blank_line_before_top_level_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer a blank line before a top-level line when no YAML separator exists."""
    monkeypatch.setattr(chunker, "CODE_BLOCK_MAX_CHARS", 100)
    monkeypatch.setattr(chunker, "MIN_CHILD_CHARS", 0)
    lines = ["top: " + ("a" * 50), "", "next: " + ("b" * 60), "last: " + ("c" * 50)]
    block = Block("code", "```yaml\n" + "\n".join(lines) + "\n```", True)

    pieces = chunker.split_code(block)

    assert len(pieces) > 1
    assert pieces[0].text.splitlines()[-2] == ""
    assert pieces[1].text.splitlines()[1] == lines[2]


def test_code_tail_shorter_than_minimum_merges_with_previous_piece() -> None:
    """Apply the code tail rule when the final wrapped piece is tiny."""
    first = "root: " + ("a" * 2900)
    tail = "next: " + ("b" * 100)
    block = Block("code", f"```yaml\n{first}\n{tail}\n```", True)

    pieces = split_oversized(block)

    assert len(pieces) == 1
    assert first in pieces[0].text
    assert tail in pieces[0].text


def test_split_code_keeps_merged_intro_only_in_first_piece() -> None:
    """Keep a merged intro only on the first piece of split code."""
    intro = "Apply this configuration:"
    code = "```yaml\n" + "\n".join(f"key{i}: {i}" for i in range(500)) + "\n```"
    block = Block("code", f"{intro}\n\n{code}", True, intro)

    pieces = split_oversized(block)

    assert len(pieces) > 1
    assert pieces[0].text.startswith(intro + "\n\n")
    assert all(intro not in piece.text for piece in pieces[1:])


def test_oversized_markdown_table_repeats_header_and_keeps_rows_whole() -> None:
    """Split Markdown tables by rows while repeating the header."""
    header = "| Name | Description |\n|---|:--:|"
    rows = [f"| row-{index} | {'x' * 430} |" for index in range(8)]
    block = Block("table", header + "\n" + "\n".join(rows), False)

    pieces = split_table(block)

    assert len(pieces) > 1
    assert all(piece.text.startswith(header) for piece in pieces)
    actual_rows = [
        line
        for piece in pieces
        for line in piece.text.splitlines()[2:]
    ]
    assert actual_rows == rows
    assert all(len(piece.text) <= 1800 for piece in pieces)


def test_oversized_html_table_repeats_head_and_is_well_formed() -> None:
    """Split HTML tables at row ends and balance repeated table tags."""
    rows = [
        f"<tr><td>{index}</td><td>{'x' * 480}</td></tr>"
        for index in range(6)
    ]
    text = (
        '<table class="wide">\n<thead>\n<tr><th>id</th></tr>\n</thead>\n'
        "<tbody>\n" + "\n".join(rows) + "\n</tbody>\n</table>"
    )
    pieces = split_table(Block("table", text, False))

    assert len(pieces) > 1
    assert all("<thead>\n<tr><th>id</th></tr>\n</thead>" in p.text for p in pieces)
    assert all(p.text.count("<table") == p.text.count("</table>") == 1 for p in pieces)
    assert all(p.text.count("<thead>") == p.text.count("</thead>") for p in pieces)
    assert all(p.text.count("<tbody>") == p.text.count("</tbody>") for p in pieces)
    assert [row for piece in pieces for row in rows if row in piece.text] == rows


def test_oversized_list_splits_by_top_level_items() -> None:
    """Keep nested lines with their parent and preserve item numbering."""
    items = [
        f"{index}. {'x' * 420}\n   - nested {index}"
        for index in range(1, 7)
    ]
    block = Block("list", "\n".join(items), False)

    pieces = split_list(block)

    assert len(pieces) > 1
    combined = "\n".join(piece.text for piece in pieces)
    for item in items:
        assert item in combined
    assert [f"{index}. " in combined for index in range(1, 7)] == [True] * 6


def test_list_with_code_under_code_limit_stays_whole() -> None:
    """Keep a list with an indented fence whole below its code limit."""
    text = "- item\n  ```yaml\n  value: " + ("x" * 100) + "\n  ```"
    block = Block("list", text, True)

    assert split_oversized(block) == [block]


def test_paragraph_splitting_uses_sentence_overlap_and_handles_long_words() -> None:
    """Split long paragraphs at sentence boundaries or whitespace."""
    sentence = "This is a sentence with useful details. "
    block = Block("paragraph", sentence * 75, False)
    pieces = split_paragraph(block)
    long_word_pieces = split_paragraph(Block("paragraph", "x" * 3000, False))

    assert len(pieces) > 1
    assert all(len(piece.text) <= 1800 for piece in pieces)
    assert any(
        previous.text[-100:] in following.text
        for previous, following in zip(pieces, pieces[1:])
    )
    assert len(long_word_pieces) > 1
    assert all(len(piece.text) <= 1200 for piece in long_word_pieces)


def test_hard_split_balances_fences_and_caps_huge_blocks() -> None:
    """Hard-split a huge block and balance fenced code in every piece."""
    block = Block(
        "code",
        "```bash\n" + "\n".join(f"echo {index} " + ("x" * 80) for index in range(80)) + "\n```",
        True,
    )

    pieces = split_oversized(block)

    assert len(pieces) > 1
    assert all(len(piece.text) <= 4000 for piece in pieces)
    assert all(is_balanced_fences(piece.text) for piece in pieces)
    hard_pieces = hard_split("```bash\n" + ("x" * 9000) + "\n```", 4000)
    assert all(len(piece) <= 4000 for piece in hard_pieces)
    assert all(is_balanced_fences(piece) for piece in hard_pieces)


def test_merge_tiny_merges_neighbors_but_preserves_single_tiny_chunk() -> None:
    """Merge a tiny chunk into its previous neighbor when it fits."""
    chunks = [
        Block("paragraph", "a" * 500, False),
        Block("paragraph", "tiny", False),
    ]

    assert len(merge_tiny(chunks)) == 1
    assert merge_tiny([Block("paragraph", "tiny", False)]) == [
        Block("paragraph", "tiny", False)
    ]


def test_drafts_obey_hard_limit_and_set_code_flags() -> None:
    """Keep draft sizes within the hard limit and set code flags accurately."""
    section = make_section(
        "Text paragraph.\n\n```bash\n"
        + "\n".join(f"echo {index}" for index in range(1000))
        + "\n```"
    )

    drafts = draft_chunks_for_section(section)

    assert drafts
    assert all(len(draft.text) <= 4000 for draft in drafts)
    assert all(draft.has_code == has_fence(draft.text) for draft in drafts)


def test_chunk_drafts_are_deterministic() -> None:
    """Produce identical chunk drafts for repeated calls with the same sections."""
    sections = [make_section("First paragraph.\n\nSecond paragraph.", 4)]

    assert draft_chunks(sections) == draft_chunks(sections)


def test_draft_line_coverage_includes_each_nonblank_source_line() -> None:
    """Keep every source line in at least one draft for its section."""
    section = make_section(
        "Run these commands:\n\n"
        + "\n".join(f"- item {index} {'x' * 200}" for index in range(10))
        + "\n\n```yaml\nroot:\n  child: value\n```"
    )

    drafts = draft_chunks_for_section(section)
    combined_lines = [
        line.strip()
        for draft in drafts
        for line in draft.text.splitlines()
        if line.strip()
    ]

    assert all(
        line.strip() in combined_lines
        for line in section.body.splitlines()
        if line.strip()
    )


def make_parent_section(
    order: int,
    level: int,
    heading: str,
    body: str,
    heading_path: list[str] | None = None,
    anchor: str = "",
) -> Section:
    """Create a section fixture for parent grouping tests."""
    title = heading
    return Section(
        order=order,
        level=level,
        heading=heading,
        title=title,
        heading_path=heading_path or ["Page title", title],
        anchor=anchor,
        body=body,
    )


def test_parent_renders_top_level_section_and_subsections(monkeypatch) -> None:
    """Render a heading group into one parent and link all its drafts."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 1, "Root", "root text", anchor="root"),
        make_parent_section(1, 2, "Child", "child text"),
        make_parent_section(2, 3, "Grandchild", "grandchild text"),
    ]
    drafts = [
        ChunkDraft(section.order, section.body, False)
        for section in sections
        if section.body
    ]

    parents, links = build_parents(make_document(""), sections, drafts)

    assert len(parents) == 1
    assert parents[0].text == (
        "# Root\nroot text\n\n## Child\nchild text\n\n### Grandchild\ngrandchild text"
    )
    assert parents[0].doc_id == make_document("").doc_id
    assert parents[0].version == "1.37"
    assert parents[0].title == "Page title"
    assert parents[0].heading_path == sections[0].heading_path
    assert links == [0, 0, 0]


def test_top_level_sections_are_separate_parents(monkeypatch) -> None:
    """Keep distinct top-level groups separate even when both are small."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 2, "First", "one"),
        make_parent_section(1, 2, "Second", "two"),
    ]
    drafts = [ChunkDraft(0, "one", False), ChunkDraft(1, "two", False)]

    parents, links = build_parents(make_document(""), sections, drafts)

    assert [parent.text for parent in parents] == ["## First\none", "## Second\ntwo"]
    assert links == [0, 1]


def test_introduction_gets_own_parent_without_trailing_anchor() -> None:
    """Give an introduction its own parent and leave its URL unmodified."""
    intro = make_parent_section(0, 0, "", "Introduction")
    headed = make_parent_section(1, 1, "Details", "Body", anchor="details")
    drafts = [ChunkDraft(0, "Introduction", False), ChunkDraft(1, "Body", False)]
    doc = make_document("")

    parents, links = build_parents(doc, [intro, headed], drafts)

    assert parents[0].url == doc.url
    assert parents[0].text == "Introduction"
    assert parents[1].url == f"{doc.url}#details"
    assert links == [0, 1]


def test_skipped_levels_stay_in_the_same_top_level_group() -> None:
    """Keep skipped heading levels and their return within one group."""
    sections = [
        make_parent_section(0, 2, "Top", ""),
        make_parent_section(1, 4, "Deep", ""),
        make_parent_section(2, 3, "Return", ""),
    ]

    groups = group_by_top_level(sections)

    assert groups == [sections]
    assert render_sections(groups[0]) == "## Top\n\n#### Deep\n\n### Return"


def test_split_group_keeps_parts_within_limit_and_packs_small_siblings(
    monkeypatch,
) -> None:
    """Pack adjacent small sibling sections after recursively splitting a group."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 40)
    sections = [
        make_parent_section(0, 1, "Root", "r"),
        make_parent_section(1, 2, "A", "a" * 20),
        make_parent_section(2, 2, "B", "b" * 9),
        make_parent_section(3, 2, "C", "c" * 9),
        make_parent_section(4, 2, "D", "d" * 9),
    ]

    parts = split_group(sections)

    assert [[section.title for section in part] for part in parts] == [
        ["Root", "A"],
        ["B", "C"],
        ["D"],
    ]
    assert all(len(render_sections(part)) <= 40 for part in parts)


def test_split_group_recurses_into_subsections(monkeypatch) -> None:
    """Recursively split a subsection when its own child sections do not fit."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 33)
    sections = [
        make_parent_section(0, 1, "Root", ""),
        make_parent_section(1, 2, "Sub", "s"),
        make_parent_section(2, 3, "Deep one", "x" * 14),
        make_parent_section(3, 3, "Deep two", "y" * 14),
        make_parent_section(4, 2, "Other", "o"),
    ]

    parts = split_group(sections)

    assert [[section.title for section in part] for part in parts] == [
        ["Root", "Sub"],
        ["Deep one"],
        ["Deep two"],
        ["Other"],
    ]
    assert all(len(render_sections(part)) <= 33 for part in parts)


def test_oversized_single_section_parents_group_consecutive_drafts(
    monkeypatch,
) -> None:
    """Group oversized-section drafts in order and put its heading first."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 20)
    section = make_parent_section(
        0,
        2,
        "Huge",
        "alpha!\nbeta!\ngamma!",
        anchor="huge",
    )
    drafts = [
        ChunkDraft(0, "alpha!", False),
        ChunkDraft(0, "beta!", False),
        ChunkDraft(0, "gamma!", False),
    ]

    parents, links = build_parents(make_document(""), [section], drafts)

    assert [parent.text for parent in parents] == [
        "## Huge\n\nalpha!",
        "beta!\n\ngamma!",
    ]
    assert links == [0, 1, 1]
    assert all(len(parent.text) <= 20 for parent in parents)


def test_empty_subsection_heading_is_kept_with_parent_group(monkeypatch) -> None:
    """Keep an empty subsection heading as context without making its own parent."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 1, "Root", "root body"),
        make_parent_section(1, 2, "Empty child", ""),
    ]
    drafts = [ChunkDraft(0, "root body", False)]

    parents, links = build_parents(make_document(""), sections, drafts)

    assert len(parents) == 1
    assert "## Empty child" in parents[0].text
    assert links == [0]


def test_parent_parts_without_drafts_are_dropped(monkeypatch) -> None:
    """Drop a heading group that owns no drafts."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 1, "Has child", "body"),
        make_parent_section(1, 1, "No child", "unused"),
    ]
    drafts = [ChunkDraft(0, "body", False)]

    parents, links = build_parents(make_document(""), sections, drafts)

    assert [parent.heading_path[-1] for parent in parents] == ["Has child"]
    assert links == [0]


def test_parent_links_are_valid_and_every_parent_has_children(monkeypatch) -> None:
    """Link every draft exactly once and ensure each parent is used."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 30)
    sections = [
        make_parent_section(0, 1, "First", "a"),
        make_parent_section(1, 1, "Second", "b"),
    ]
    drafts = [
        ChunkDraft(0, "a", False),
        ChunkDraft(1, "b", False),
    ]

    parents, links = build_parents(make_document(""), sections, drafts)

    assert len(links) == len(drafts)
    assert all(0 <= parent_index < len(parents) for parent_index in links)
    assert all(links.count(parent_index) > 0 for parent_index in range(len(parents)))


def test_parent_ids_are_sequential_and_deterministic(monkeypatch) -> None:
    """Assign stable sequential parent IDs on repeated runs."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 16)
    section = make_parent_section(0, 1, "Large", "first\nsecond")
    drafts = [ChunkDraft(0, "first", False), ChunkDraft(0, "second", False)]
    doc = make_document("")

    first_parents, first_links = build_parents(doc, [section], drafts)
    second_parents, second_links = build_parents(doc, [section], drafts)

    assert [parent.parent_id for parent in first_parents] == [
        f"{doc.doc_id}::p{index}" for index in range(len(first_parents))
    ]
    assert first_parents == second_parents
    assert first_links == second_links


def test_section_url_uses_anchor_only_when_present() -> None:
    """Append a fragment only when a section anchor is nonempty."""
    doc = make_document("")

    assert section_url(doc, "") == doc.url
    assert section_url(doc, "heading") == f"{doc.url}#heading"


def test_parent_coverage_and_child_containment(monkeypatch) -> None:
    """Preserve each section body line and every child line in parent text."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 1, "Root", "first line\nsecond line"),
        make_parent_section(1, 2, "Child", "third line"),
    ]
    drafts = [
        ChunkDraft(0, "first line\nsecond line", False),
        ChunkDraft(1, "third line", False),
    ]

    parents, links = build_parents(make_document(""), sections, drafts)
    parent_lines = [set(parent.text.splitlines()) for parent in parents]

    for section, draft in zip(sections, drafts):
        matching_parent_lines = parent_lines[links[drafts.index(draft)]]
        assert all(
            line.strip() in {item.strip() for item in matching_parent_lines}
            for line in section.body.splitlines()
            if line.strip()
        )
    for draft, parent_index in zip(drafts, links):
        parent_content = {
            line.strip() for line in parents[parent_index].text.splitlines()
        }
        assert all(
            line.strip() in parent_content
            for line in draft.text.splitlines()
            if line.strip()
        )


def test_parent_text_stays_within_limit_when_sections_can_be_split(
    monkeypatch,
) -> None:
    """Keep generated parent text within the configured maximum."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 30)
    sections = [
        make_parent_section(0, 1, "Root", ""),
        make_parent_section(1, 2, "Child one", "a" * 10),
        make_parent_section(2, 2, "Child two", "b" * 10),
    ]
    drafts = [
        ChunkDraft(0, "root", False),
        ChunkDraft(1, "a" * 10, False),
        ChunkDraft(2, "b" * 10, False),
    ]

    parents, _ = build_parents(make_document(""), sections, drafts)

    assert all(len(parent.text) <= 30 for parent in parents)


def test_parent_coverage_includes_all_nonblank_section_lines(monkeypatch) -> None:
    """Retain nonblank source lines in parents built from draft text."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 100)
    sections = [
        make_parent_section(0, 1, "Root", "first line\nsecond line"),
        make_parent_section(1, 2, "Child", "third line"),
    ]
    drafts = [
        ChunkDraft(0, "first line\nsecond line", False),
        ChunkDraft(1, "third line", False),
    ]

    parents, _ = build_parents(make_document(""), sections, drafts)
    all_parent_lines = {
        line.strip()
        for parent in parents
        for line in parent.text.splitlines()
        if line.strip()
    }

    assert all(
        line.strip() in all_parent_lines
        for section in sections
        for line in section.body.splitlines()
        if line.strip()
    )


def test_group_children_uses_heading_only_in_first_budget(monkeypatch) -> None:
    """Count the heading against the first group without repeating it."""
    monkeypatch.setattr(chunker, "PARENT_MAX_CHARS", 20)

    groups = group_children_into_parents(
        ["alpha!", "beta!", "gamma!"],
        "## Huge",
    )

    assert groups == [[0], [1, 2]]


def test_is_label_only_counts_visible_words_and_exempts_code() -> None:
    """Classify short labels while counting the visible text of links."""
    assert is_label_only("**apiextensions.k8s.io/v1beta1**", False)
    assert not is_label_only("Node components run on every node.", False)
    assert is_label_only("[Pods](/docs/pods/)", False)
    assert not is_label_only(
        "[Node components run on every node](/docs/nodes/)",
        False,
    )
    assert not is_label_only("**apiextensions.k8s.io/v1beta1**", True)


def test_absorb_label_before_content_and_recompute_code_flag() -> None:
    """Prepend a label to same-section content and recompute its code flag."""
    drafts = [
        ChunkDraft(0, "Pods", False),
        ChunkDraft(0, "```yaml\nkind: Pod\n```", True),
    ]

    kept, dropped = absorb_label_chunks(drafts)

    assert [draft.text for draft in kept] == [
        "Pods\n\n```yaml\nkind: Pod\n```"
    ]
    assert kept[0].has_code
    assert dropped == []


def test_absorb_label_at_section_end_into_previous_draft() -> None:
    """Append a trailing label to the previous kept draft in its section."""
    drafts = [
        ChunkDraft(0, "Node components run on every node.", False),
        ChunkDraft(0, "Pods", False),
    ]

    kept, dropped = absorb_label_chunks(drafts)

    assert [draft.text for draft in kept] == [
        "Node components run on every node.\n\nPods"
    ]
    assert dropped == []


def test_absorb_label_never_crosses_sections() -> None:
    """Keep a standalone label rather than merging it across sections."""
    drafts = [
        ChunkDraft(0, "Pods", False),
        ChunkDraft(1, "Node components run on every node.", False),
    ]

    kept, dropped = absorb_label_chunks(drafts)

    assert kept == drafts
    assert dropped == []


def test_absorb_lone_label_is_kept() -> None:
    """Keep a standalone label because it is real content."""
    label = ChunkDraft(3, "[Pods](/docs/pods/)", False)

    kept, dropped = absorb_label_chunks([label])

    assert kept == [label]
    assert dropped == []


@pytest.mark.parametrize("text", ["*  ", "#", "---\n#", "-  \n\n- ", "1."])
def test_artifact_drafts_are_dropped_even_when_neighbors_exist(text: str) -> None:
    """Drop drafts containing only Markdown artifacts regardless of neighbors."""
    artifact = ChunkDraft(0, text, False)
    before = ChunkDraft(0, "Node components run on every node.", False)
    after = ChunkDraft(0, "Kubernetes schedules workloads across nodes.", False)

    kept, dropped = absorb_label_chunks([before, artifact, after])

    assert is_artifact(text)
    assert kept == [before, after]
    assert dropped == [artifact]


def test_absorb_consecutive_labels_cascades_in_order() -> None:
    """Prepend consecutive labels in order to their following content."""
    drafts = [
        ChunkDraft(0, "Pods", False),
        ChunkDraft(0, "Lifecycle", False),
        ChunkDraft(0, "Node components run on every node.", False),
    ]

    kept, dropped = absorb_label_chunks(drafts)

    assert [draft.text for draft in kept] == [
        "Pods\n\nLifecycle\n\nNode components run on every node."
    ]
    assert dropped == []


def test_absorb_tries_previous_when_next_is_too_large_and_keeps_when_neither_fits(
    monkeypatch,
) -> None:
    """Try the previous neighbor after an oversized next merge, else keep."""
    monkeypatch.setattr(chunker, "HARD_MAX_CHARS", 20)
    previous = ChunkDraft(0, "a b c d e", False)
    label = ChunkDraft(0, "ZZZZ", False)
    following = ChunkDraft(0, "next content with many words", False)

    kept, dropped = absorb_label_chunks([previous, label, following])

    assert [draft.text for draft in kept] == [
        "a b c d e\n\nZZZZ",
        "next content with many words",
    ]
    assert dropped == []

    monkeypatch.setattr(chunker, "HARD_MAX_CHARS", 12)
    kept, dropped = absorb_label_chunks([previous, label, following])

    assert [draft.text for draft in kept] == [previous.text, label.text, following.text]
    assert dropped == []


def test_make_embed_text_uses_heading_path_without_version_or_prefix() -> None:
    """Format embed text from the path and body without extra metadata."""
    embed_text = make_embed_text(
        ["Page title", "Pods", "Lifecycle"],
        "Node components run on every node.",
    )

    assert embed_text == (
        "Page title > Pods > Lifecycle\n\nNode components run on every node."
    )
    assert "1.37" not in embed_text
    assert "search_document:" not in embed_text


def test_make_chunks_sets_ids_metadata_urls_and_parent_links() -> None:
    """Create ordered chunk IDs and copy section and parent metadata."""
    doc = make_document(
        "Introduction has useful details about the whole page.\n\n"
        "# Pods\nNode components run on every node and schedule workloads.",
    )
    doc.content_type = ""
    sections = split_into_sections(doc)
    drafts = [
        ChunkDraft(section.order, section.body, False)
        for section in sections
        if section.body
    ]
    parents, links = build_parents(doc, sections, drafts)

    chunks = make_chunks(doc, sections, drafts, parents, links)

    assert [chunk.chunk_id for chunk in chunks] == [
        f"{doc.doc_id}::c{index}" for index in range(len(chunks))
    ]
    assert chunks[0].url == doc.url
    assert chunks[1].url == f"{doc.url}#pods"
    assert all(chunk.content_type == "unknown" for chunk in chunks)
    assert all(
        chunk.parent_id in {parent.parent_id for parent in parents}
        and chunk.doc_id == doc.doc_id
        for chunk in chunks
    )
    chunks[1].heading_path.append("mutated")
    assert "mutated" not in sections[1].heading_path


def test_chunk_document_is_deterministic_and_absorbs_labels() -> None:
    """Build identical final records on repeated runs and absorb labels."""
    label = "Pods" + "x" * 600
    content = "Node components run on every node and host workloads. " * 50
    doc = make_document(f"# Setup\n{label}\n\n{content}")
    raw_drafts = draft_chunks(split_into_sections(doc))
    assert any(draft.text == label and is_label_only(draft.text, False) for draft in raw_drafts)

    first_chunks, first_parents = chunker.chunk_document(doc)
    second_chunks, second_parents = chunker.chunk_document(doc)

    assert first_chunks == second_chunks
    assert first_parents == second_parents
    assert first_chunks[0].text.startswith(f"{label}\n\nNode components run")


def test_chunk_document_keeps_parent_child_links_after_absorption() -> None:
    """Keep every returned parent used and every final chunk linked."""
    label = "Pods" + "x" * 600
    content = "Node components run on every node and host workloads. " * 50
    doc = make_document(f"# Setup\n{label}\n\n{content}")
    dropped: list[ChunkDraft] = []

    chunks, parents = chunker.chunk_document(doc, dropped_out=dropped)
    child_counts = {
        parent.parent_id: sum(chunk.parent_id == parent.parent_id for chunk in chunks)
        for parent in parents
    }

    assert all(child_counts.values())
    assert all(chunk.parent_id in child_counts for chunk in chunks)
    assert dropped == []


def test_chunk_document_keeps_standalone_label() -> None:
    """Retain standalone label content instead of returning it as dropped."""
    doc = make_document("# Pods\nKubelet")
    dropped: list[ChunkDraft] = []

    chunks, parents = chunker.chunk_document(doc, dropped_out=dropped)

    assert [chunk.text for chunk in chunks] == ["Kubelet"]
    assert parents
    assert dropped == []


def test_final_chunks_have_text_and_heading_paths() -> None:
    """Ensure final chunks contain content and their section path."""
    doc = make_document("# Pods\nNode components run on every node.")

    chunks, _ = chunker.chunk_document(doc)

    assert chunks
    assert all(chunk.text.strip() and chunk.heading_path for chunk in chunks)


def test_chunk_survives_dataclass_json_round_trip() -> None:
    """Reconstruct final chunk and parent records from serialized fields."""
    doc = make_document("# Pods\nNode components run on every node.")
    chunks, parents = chunker.chunk_document(doc)

    data = json.loads(json.dumps(asdict(chunks[0])))
    parent_data = json.loads(json.dumps(asdict(parents[0])))

    assert Chunk(**data) == chunks[0]
    assert Parent(**parent_data) == parents[0]
