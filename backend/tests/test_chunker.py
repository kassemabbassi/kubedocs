from app.ingestion.chunker import (
    clean_heading,
    has_fence,
    slugify,
    split_into_blocks,
    split_into_sections,
)
from app.schemas import Document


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
